"""Line codes: bits <-> bits, one step of the code transform, by name

    bits * rp.code.Line("nrzi")              # AX.25: a 0 is a transition, a 1 no change
    bits * rp.code.Line("nrzm")              # differential bits: a 1 is a transition
    bits * rp.code.Line("manchester")        # 0 -> 10, 1 -> 01 (IEEE 802.3); "thomas": 0 -> 01, 1 -> 10
    bits * rp.code.Line("invert")            # every bit inverted (data inversion)
    bits * rp.code.Line("biphase_m")         # IRIG-106 Bi-phi-M: a transition at every bit start, and mid-bit for a 1
    bits * rp.code.Line("biphase_s")         # Bi-phi-S: the same, mid-bit for a 0
    bits * rp.code.Line("miller")            # delay modulation (DM-M): mid-bit for a 1, at the boundary between two 0s

    bits * rp.code.Line("prefix", ["10", "1000"])   # pulse distance: a 0 sends "10", a 1 "1000"

    bits * rp.code.Line("prefix", ["10", "100"], marks={"every": 46, "at": 42, "chips": "111"})   # a marker pulse in each frame

"prefix" is a code of unequal words (`words`: the channel bits of a 0 and of a 1), for pulse-distance and pulse-width
keying (infrared remotes, many 433 MHz sensors, RFID's pulse-interval encoding). Decoding reads the longest word that
matches, so where one word begins the other the bit after it must start with what the shorter one does not continue
with (a stop pulse ends the last: without one, trailing silence reads as the longer word). A bit that follows a stray
1 no word explains is marked failed; stray 0s (idle) are dropped. `marks` are chips a transmitter puts before the word of
bit `at` in every `every` bits (a sensor's long pulse inside its message); receiving they are stray 1s, so such a code
is given `check=False`, which leaves stray 1s unmarked. An LLR out has the weakest of its word's chips'
magnitudes.

Bi-phase-M/S and Miller are 2 channel bits a data bit and decode from the two halves alone (a mid-bit transition or not),
so they need no reference level and ignore an inverted signal.

Decoding keeps soft values soft: an inversion negates LLRs, a differential code takes the box-plus of neighbours
(sign times the smaller magnitude), Manchester the difference of the two halves. A pair of two equal halves, both
clear, marks its bit failed (silence or a collision); `check=False` leaves that to the frame's check, where noise on
one half is ordinary (pulse position keying). In a profile: {"code": "line", "name": "nrzi"}.
Manchester as a pulse (first half +1, second -1, at the sample level) is `rp.signal.filters.ShapingBiphase` instead
(rpps.base, Grey areas): this is the bit-level form, 2 channel bits per data bit.
"""
import numpy as np

from ..base import Mod, Digital, dtype
from ..base.rpps import Pipe, align, frame_pieces, FLUSH
from ..base.types import Category, Rep
from ..base.control import anchor

NAMES = ("invert", "nrzi", "nrzm", "manchester", "thomas", "biphase_m", "biphase_s", "miller")
MID = {"biphase_m": True, "biphase_s": False, "miller": True} # the bit a mid-bit transition sends

class Line(Pipe):
    CATEGORY = Category.CODE
    CONTROLS = {"frame": "live"} # A frame starts here: Manchester pairs align to it, a differential code starts from a 0
    _restart = False

    def __init__(self, name="nrzi", words=None, check=True, marks=None):
        if marks is not None:
            every, at, chips = (marks.get(k) for k in ("every", "at", "chips"))
            if name != "prefix" or set(marks) != {"every", "at", "chips"} or not 0 <= int(at) < int(every) \
                    or not chips or set(str(chips)) - {"0", "1"}:
                raise ValueError(f"line: marks are {{\"every\": bits, \"at\": a bit of them, \"chips\": 0s and 1s}} of the prefix code, not {marks}")
            marks = (int(every), int(at), np.array([c == "1" for c in str(chips)]))
        self.marks = marks
        if name not in NAMES and name != "prefix":
            raise ValueError(f"line code is one of {NAMES + ('prefix',)}, not {name!r}")
        if (name == "prefix") != (words is not None):
            raise ValueError("line: words go with the prefix code, and only with it")
        if words is not None:
            words = tuple(str(w) for w in words)
            if len(words) != 2 or words[0] == words[1] or any(not w or set(w) - {"0", "1"} for w in words):
                raise ValueError(f"line: words are the channel bits of a 0 and of a 1, two strings that differ, not {words}")
            words = tuple(np.array([c == "1" for c in w]) for w in words)
        self.name, self.words, self.check = name, words, bool(check)
        self.pairs = name in ("manchester", "thomas") or name in MID

    def control(self, frame=None):
        self._restart = True

    def _frame_start(self, data, ctx, key, out_index=0):
        """At a frame start (a profile's control) forget what the last frame left, and say where this one's output begins"""
        if self._restart:
            self._restart = False
            ctx.pop(key, None)
            anchor(data.meta, self, data.meta.pos, out_index)

    def __str__(self):
        return f"Line({self.name})"

    def takes(self, encode):
        return {Rep.DATA, Rep.CHANNEL}

    def pos_rate(self, decode):
        if self.words is not None:
            mean = (len(self.words[0]) + len(self.words[1]))/2
            return 1/mean if decode else mean
        if not self.pairs:
            return 1.0
        return 0.5 if decode else 2.0

    CONFIDENT = 0.5 # Soft halves both this far (times the block's mean magnitude) from 0 and of one sign: an invalid pair

    # ---- encode

    def encode(self, data):
        ctx = dict(data.ctx)
        x = np.asarray(data.bits()).astype(bool)
        key = (self, "tx")
        self._frame_start(data, ctx, key)
        if self.words is not None:
            parts = [self.words[int(b)] for b in x]
            if self.marks is not None:
                every, at, chips = self.marks
                done = ctx.get(key, 0) # bits of the frame sent so far
                for i in range((at - done) % every, len(parts), every):
                    parts[i] = np.concatenate((chips, parts[i]))
                ctx[key] = (done + len(x)) % every
            y = np.concatenate(parts) if len(x) else x
        elif self.name == "invert":
            y = ~x
        elif self.name in ("nrzi", "nrzm"):
            # y[n] = y[n-1] ^ x[n] (nrzm), y[n] = y[n-1] ^ ~x[n] (nrzi): the running parity of the transitions
            t = x if self.name == "nrzm" else ~x
            last = ctx.get(key, False)
            y = (np.cumsum(t.astype(np.int64)) + int(last)) % 2 == 1
            if len(y):
                ctx[key] = bool(y[-1])
        elif self.name in MID:
            level, prev = ctx.get(key, (False, True)) # the line level, the bit before (Miller: a 1, so no boundary transition)
            # Each half bit's level is the level before XOR the parity of the transitions up to it: one at the start of a
            # bit (Bi-phase always; Miller between two 0s), one mid-bit where the bit is the one MID sends
            flips = np.empty(2*len(x), dtype=bool)
            if self.name == "miller":
                before = np.concatenate(([prev], x[:-1])) if len(x) else x
                flips[0::2] = ~x & ~before
            else:
                flips[0::2] = True
            flips[1::2] = x == MID[self.name]
            y = (np.cumsum(flips, dtype=np.int64) % 2 == 1) ^ bool(level)
            if len(x):
                level, prev = bool(y[-1]), bool(x[-1])
            ctx[key] = (level, prev)
        else:
            y = np.empty(2*len(x), dtype=bool)
            first = ~x if self.name == "manchester" else x # IEEE: 0 -> 10; Thomas: 0 -> 01
            y[0::2], y[1::2] = first, ~first
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.CHANNEL)

    # ---- decode

    def decode(self, data):
        ctx = dict(data.ctx)
        soft = isinstance(data, Mod) and data.is_soft
        x = np.asarray(data.data, dtype=np.float64) if soft else np.asarray(data.bits()).astype(bool)
        key = (self, "rx")
        if self.words is not None:
            return self._decode_prefix(data, ctx, key, x, soft)
        self._frame_start(data, ctx, key)
        y, bad = self._read(ctx, key, x, soft)
        return self._out(data, ctx, y, bad, soft)

    def decode_frames(self, data, starts):
        """`decode` with a frame starting at each of `starts` (items)"""
        if self.words is not None:
            return None
        ctx = dict(data.ctx)
        soft = isinstance(data, Mod) and data.is_soft
        x = np.asarray(data.data, dtype=np.float64) if soft else np.asarray(data.bits()).astype(bool)
        key, flush = (self, "rx"), ctx.get(FLUSH, False)
        self._frame_start(data, ctx, key)
        ys, bads, n_out = [], [], 0
        for a, b, new in frame_pieces(len(x), starts):
            if new:
                ctx.pop(key, None)
                anchor(data.meta, self, data.meta.pos + a, n_out)
            ctx[FLUSH] = flush and b == len(x) # (what a frame left over goes with the next start, not as dropped)
            y, bad = self._read(ctx, key, x[a:b], soft)
            ys.append(y)
            bads.append(bad)
            n_out += len(y)
        ctx[FLUSH] = flush
        if not ys:
            y, bad = self._read(ctx, key, x, soft)
            return self._out(data, ctx, y, bad, soft)
        bad = np.concatenate(bads) if self.pairs else None
        return self._out(data, ctx, np.concatenate(ys), bad, soft)

    def _out(self, data, ctx, y, bad, soft):
        if soft:
            out = data.derive(y.astype(dtype.LLR.dtype), self.CATEGORY, dtype.LLR, Mod, ctx, rep=Rep.DATA)
        else:
            out = data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.DATA)
        if self.pairs:
            out.failed = bad if self.check and bad.any() else None
        return out

    def _read(self, ctx, key, x, soft):
        """(bits or LLRs, which pairs failed) of x, going on from what `ctx` holds"""
        bad = None
        if self.name == "invert":
            y = -x if soft else ~x
        elif self.name in ("nrzi", "nrzm"):
            prev = ctx.get(key)
            if prev is None:
                prev = 50.0 if soft else False # Before the stream: a 0, held sure (the first bit decodes against it)
            p = np.concatenate(([prev], x[:-1])) if len(x) else x
            if len(x):
                ctx[key] = x[-1]
            if soft:
                y = np.sign(x)*np.sign(p)*np.minimum(np.abs(x), np.abs(p)) # box-plus of neighbours: the LLR of their XOR
                if self.name == "nrzi":
                    y = -y
            else:
                y = x ^ p
                if self.name == "nrzi":
                    y = ~y
        elif self.name in MID: # the bit is whether the halves differ (MID) or agree
            x = align(ctx, key, x, 2, pad=False)
            a, b = x[0::2], x[1::2]
            if soft: # box-plus: the LLR that the halves are equal
                y = np.sign(a)*np.sign(b)*np.minimum(np.abs(a), np.abs(b))
                y = y if MID[self.name] else -y # (equal halves: a 0 where a mid-bit transition sends a 1)
            else:
                y = (a != b) if MID[self.name] else (a == b)
            bad = np.zeros(len(y), bool) # (any pair of halves is a valid bit)
        else:
            x = align(ctx, key, x, 2, pad=False)
            a, b = x[0::2], x[1::2]
            if soft: # LLR of the bit from its two halves: positive (a 0) when the halves are as a 0 sends them
                y = 0.5*(b - a) if self.name == "manchester" else 0.5*(a - b)
                sure = self.CONFIDENT*np.mean(np.abs(x)) if len(x) else 0.0
                bad = (np.sign(a) == np.sign(b)) & (np.minimum(np.abs(a), np.abs(b)) > sure)
            else:
                y = b if self.name == "manchester" else a
                bad = a == b # Manchester: an invalid pair (00, 11) is marked `failed` (a link header drops its frame)
        return y, bad

    def _decode_prefix(self, data, ctx, key, x, soft):
        held, bad = ctx.get(key, (x[:0], False))
        y, failed = [], []
        if self._restart: # The frame before ends here: what it left is read as its end
            self._parse(held, soft, True, bad, y, failed)
            held, bad = x[:0], False
        self._frame_start(data, ctx, key, len(y))
        held, bad = self._parse(np.concatenate((held, x)), soft, data.meta.flush, bad, y, failed)
        ctx[key] = (held, bad)
        if soft:
            out = data.derive(np.array(y, dtype=dtype.LLR.dtype), self.CATEGORY, dtype.LLR, Mod, ctx, rep=Rep.DATA)
        else:
            out = data.derive(np.array(y, dtype=bool), self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.DATA)
        out.failed = np.array(failed) if any(failed) else None
        return out

    def _parse(self, x, soft, end, bad, y, failed):
        """The words of x appended to y (and whether each failed to `failed`): (the chips left for the next block,
        whether a stray 1 is waiting to be told)"""
        chips = (x < 0) if soft else x
        longest = sorted((0, 1), key=lambda b: -len(self.words[b]))
        i, n = 0, len(chips)
        while i < n:
            if not end and any(len(w) > n - i and np.array_equal(chips[i:], w[:n - i]) for w in self.words):
                break # (a longer word may still come)
            for b in longest:
                w = self.words[b]
                if np.array_equal(chips[i:i + len(w)], w):
                    if soft:
                        weakest = np.min(np.abs(x[i:i + len(w)]))
                        y.append(-weakest if b else weakest)
                    else:
                        y.append(bool(b))
                    failed.append(bad and self.check)
                    bad = False
                    i += len(w)
                    break
            else:
                bad = bad or bool(chips[i])
                i += 1
        return x[i:], bad
