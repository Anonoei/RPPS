"""Scramblers: how a sequence is applied to bits (the `scramble` resource; the sequences are rpps.sequence)"""
from abc import abstractmethod
import numpy as np

from ...logger import Logger

from . import base
from . import _config
from .. import settings
from ...base import Digital, Mod, dtype
from ...base.data import Data
from ...base.device import bits_of, BITS
from ...base.types import Category, Rep
from ...base.data import expect
from ...base.rpps import FRAME, FLUSH
from ...errors import ConfigError
from ...sequence import lfsr
from ...math import gf2
from ...base.device import gpu_only


SURE = 50.0 # LLR of a bit that is known (a frame marker): certain, short of overflowing anything
_KEEP = object() # control(): the frame length stays

class Scram(base.rpps.Pipe):
    """Scrambler parent class"""
    STREAM_FLAGS = ("_restart",)

    def __init__(self):
        self.log = Logger().Child("Scram", _config.LOG_SCRAM).Child(type(self).__name__, _config.LOG_SCRAM)

    def __str__(self):
        return f"{type(self).__name__}"

    SOFT = False # Descrambles LLRs as they are (an additive scrambler); otherwise soft input is decided first

    def _run(self, data, enc):
        """Scramble or descramble. The generator state lives in the stream (data.ctx): new data starts at the seed.
        LLRs stay LLRs through a scrambler that can (SOFT), so a decoder after it still gets the soft values"""
        self.log.debug("%s %s", "Scrambling" if enc else "Descrambling", data) # (the block's text only when something logs it)
        ctx = dict(data.ctx)
        soft = self.SOFT and not enc and data.DT == dtype.LLR
        y = self._stream(ctx, (self, enc), np.asarray(data.data, dtype=np.float64) if soft else data.bits(), enc)
        rep = Rep.CHANNEL if enc else Rep.DATA
        if soft:
            return data.derive(y.astype(dtype.LLR.dtype), Category.CODE, dtype.LLR, Mod, ctx, rep=rep)
        return data.derive(y, Category.CODE, dtype.BITS, Digital, ctx, rep=rep)

    def _stream(self, ctx, key, bits, enc):
        """Scramble/descramble bits continuing from ctx[key] (the previous call), and put the new state back"""
        raise NotImplementedError()

    CATEGORY = Category.CODE

    def takes(self, encode):
        return {Rep.DATA, Rep.CHANNEL} # One step of the code transform, like Coding

    def pos_rate(self, decode):
        return 1.0

    # ---- header-driven control (rpps.profile.control)

    CONTROLS = {"length": "live", "frame": "live"}
    SCOPE, SCOPE_NEEDS = FRAME, ("length", "frame") # Restarts at a frame start only when a control gives one
    length = None # Bits per frame, when a profile controls it: the sequence restarts at every frame start
    _restart = False

    def control(self, length=None, frame=None):
        """A frame starts here: an additive sequence restarts from its seed. With `length` (DVB-S2: a BBFRAME of Kbch bits)
        also every `length` bits after; with `frame` (what a delimiter or frame sync publishes: Bluetooth whitening restarts
        after the access address) just here. A self-synchronizing scrambler has nothing to restart"""
        if length is not None or frame is None:
            self.length = None if length is None else int(length)
        self._restart = True

    def _frame_start(self, ctx, key):
        """Restart the sequence where a frame starts (control), and every `length` bits after it"""
        if self._restart:
            self._restart = False
            ctx[key] = 0

    def __rmul__(self, data):
        expect(self, data, self.takes(True), True)
        return self._run(data, True)

    def __rtruediv__(self, data):
        expect(self, data, self.takes(False), False)
        return self._run(data, False)

    @staticmethod
    @abstractmethod
    def load(name: str, obj: dict):
        """Load modulation from json"""



class Feedthrough(Scram):
    """Feedthrough (self-synchronizing) scrambler: the scrambled bits go through the register, so the keystream depends on the
    data. y[n] = d[n] ^ y[n-t] for each tap t; descrambling is d[n] = y[n] ^ y[n-t], which needs no seed once a register
    length of bits has passed (a bit slip or a mid-stream start is lost after that), and turns one bit error into one per tap

    Two more, as ITU-T V.35 has them:
        invert: every bit is also inverted (odd parity over the data bit and the taps)
        adverse: {"lag": 8, "run": 31, "every": 32}: the bit is inverted once more when the scrambled bits before it have
            been equal to the bits `lag` before them exactly `run` + `every`*r times in a row (r = 0, 1, ...). It reads the
            scrambled bits only, so a descrambler follows it once it has seen one pair that differs"""
    def __init__(self, scram_lfsr: lfsr.LFSR, descram_lfsr: lfsr.LFSR, invert=False, adverse=None):
        super().__init__()
        self.s_lfsr = scram_lfsr
        self.d_lfsr = descram_lfsr
        self.invert = bool(invert)
        self.adverse = None
        if adverse is not None:
            if set(adverse) != {"lag", "run", "every"}:
                raise ConfigError(f"scramble: adverse is {{\"lag\", \"run\", \"every\"}}, not {sorted(adverse)}")
            lag, run, every = (int(adverse[k]) for k in ("lag", "run", "every"))
            if lag < 1 or every < 1 or not 0 < run:
                raise ConfigError(f"scramble: adverse {adverse}: lag, run and every are positive")
            self.adverse = (lag, run, every)
        self.reset_adverse()

    def reset_adverse(self):
        """Nothing seen yet: no bits to compare, no run"""
        self._s_adverse = self._d_adverse = (np.zeros(0, bool), 0)
    def __str__(self):
        return f"{type(self).__name__}:{self.s_lfsr}"

    def reset(self):
        """Reset LFSR"""
        self.s_lfsr.reset()
        self.d_lfsr.reset()
        self.reset_adverse()

    @staticmethod
    def descramble(bits, taps):
        """d[n] = y[n] ^ y[n-t] for every tap t, on a whole array at once (the first max(taps) bits are not fully
        descrambled: the register before them is unknown). What a search over taps runs (rpps.analysis.sequence)"""
        return gf2.fir(bits, [int(t) for t in taps if 0 < int(t)])

    def delays(self):
        """The delays t whose bits through the register (what went in, scrambling; what came in, descrambling) the
        keystream XORs"""
        return self.s_lfsr.delays()

    def _watch(self, sent, seen):
        """Where the adverse state inverts, over scrambled bits `sent` after `seen` (the last `lag` scrambled bits, the run
        of equal pairs ending there): (a mask over `sent`, `seen` after them)"""
        lag, run, every = self.adverse
        tail, before = seen
        x = np.concatenate((tail, sent))
        equal = np.zeros(len(sent), bool)
        skip = min(max(lag - len(tail), 0), len(sent)) # (the stream's first bits have nothing `lag` before them)
        equal[skip:] = x[len(tail) + skip:] == x[len(tail) + skip - lag:len(x) - lag]
        at = np.arange(len(sent))
        last = np.maximum.accumulate(np.where(equal, -1 - before, at)) if len(sent) else at
        ending = at - last
        fire = np.concatenate(([before], ending[:-1]))[:len(sent)] % every == run
        return fire, (x[-lag:].copy(), int(ending[-1]) if len(sent) else before)

    def _run_bits(self, data, reg, descramble):
        """Scramble (or descramble) `data` through register `reg` alone: (the bits, the register after them)"""
        reg = reg.clone()
        return (reg.descramble(data) if descramble else reg.scramble(data)), reg

    def _apply(self, data, state, descramble):
        """Scramble (or descramble) `data` from `state` (the register, what the adverse state has seen): (the bits, the
        state after them)"""
        reg, seen = state
        reg = reg.clone()
        if not self.invert and self.adverse is None:
            return (reg.descramble(data) if descramble else reg.scramble(data)), (reg, seen)
        bits = np.asarray(data).astype(bool)
        if descramble:
            out = np.asarray(reg.descramble(bits)).astype(bool) ^ self.invert
            if self.adverse is not None:
                fire, seen = self._watch(bits, seen)
                out = out ^ fire
            return out, (reg, seen)
        bits = bits ^ self.invert
        if self.adverse is None:
            return reg.scramble(bits), (reg, seen)
        out, i, flip = [], 0, False
        while i < len(bits):
            x = bits[i:i + settings.scrambler.ADVERSE_CHUNK].copy()
            if flip:
                x[0] = not x[0]
            trial = reg.clone()
            sent = np.asarray(trial.scramble(x)).astype(bool)
            fire, after = self._watch(sent, seen)
            if flip:
                fire[0] = False # (this one is already in)
            hits = np.flatnonzero(fire)
            if len(hits): # The bits before the first inversion stand; the rest is made again with it
                k = int(hits[0])
                trial = reg.clone()
                sent = np.asarray(trial.scramble(x[:k])).astype(bool) if k else sent[:0]
                after = self._watch(sent, seen)[1] if k else seen
                flip = True
            else:
                k, flip = len(x), False
            out.append(sent)
            reg, seen, i = trial, after, i + k
        return (np.concatenate(out) if out else bits[:0]), (reg, seen)

    def encode(self, data):
        """Scramble, continuing from where the last call left this scrambler"""
        out, (self.s_lfsr, self._s_adverse) = self._apply(data, (self.s_lfsr, self._s_adverse), False)
        return out

    def decode(self, data):
        out, (self.d_lfsr, self._d_adverse) = self._apply(data, (self.d_lfsr, self._d_adverse), True)
        return out

    def _stream(self, ctx, key, bits, enc):
        state = ctx[key] if key in ctx else ((self.s_lfsr if enc else self.d_lfsr).fresh(), (np.zeros(0, bool), 0))
        out, ctx[key] = self._apply(bits, state, not enc)
        return out

    @staticmethod
    def load(name, obj):
        i_lfsr = getattr(lfsr, obj["register"])
        i_seed = np.array(obj["seed"], dtype=bool)
        i_poly = np.array(obj["poly"], dtype=int)
        i_s_lfsr = i_lfsr(np.copy(i_seed), np.copy(i_poly))
        i_d_lfsr = i_lfsr(np.copy(i_seed), np.copy(i_poly))
        impl = type(name, (Feedthrough,), dict())(i_s_lfsr, i_d_lfsr, obj.get("invert", False), obj.get("adverse"))
        return impl


class Additive(Scram):
    """Additive (synchronous) scrambler: data XOR a sequence that does not depend on the data (rpps.sequence)

    encode(bits, start) and decode (the same) XOR the sequence from position `start`; soft(llr, start) flips LLRs instead.
    As an operator (`bits * scr`, `bits / scr`) its position carries along the stream, and restarts:
        period: every `period` bits (an LTE PBCH over four radio frames, a P25 phase 2 superframe)
        pass: positions of the period the sequence leaves as they are and does not advance over (NR's PBCH payload: three
            of 32 bits), with `offset` (definition key too): where in the sequence the period starts
        frame: packet structure for byte streams, as in DVB energy dispersal:
            bytes: restart period; sync_period/sync_bytes: leading bytes of each packet the sequence skips over (it
            still advances, those bytes just aren't touched); skip_first: bytes before it starts (default sync_bytes);
            marker: the first byte of each frame as sent (DVB: the inverted sync byte, 0xB8), written on encode, and
            `sync` (default marker ^ 0xFF) written on decode. The stream must start on a frame boundary.
        length (a profile's control): every `length` bits from where a frame starts (a DVB-S2 BBFRAME)

    Two more a profile's control (or `control`) can set, for the operator forms:
        offset: where in the sequence a frame starts: after each restart (and each `length` bits) the sequence runs from
            this position instead of its first (P25 phase 2: slot k of a superframe from bit 360 k). Not for `frame`
        seed: the register's start (an integer in the component's bit order, or bits): which component is `seed_component`
            (the definition's key, or `seed_from`), needed when the sequence has several (an LTE Gold sequence: 1). Given
            alone to a scrambler with frames of its own (`length`, `period`, `frame`), it holds from the next frame start;
            else, or with a frame start (`frame`, `length`, `offset`), from here, where the sequence restarts

    clear (transmitting): bits set to 0 after scrambling, `clear_bits` of them from position `clear` of the frame (a
        control's: 802.11's tail, which returns the convolutional encoder to zero); receiving takes them as they come

    recover: the receiver is not told the seed: each frame (the stream, a frame start, every `length` bits) begins with
        this many bits that were zeros before scrambling (802.11's SERVICE field), which give the sequence from there on
        (a recurrence of one component, at least its register's bits; soft input is decided to read them). Those first bits
        wait until all of them are in. Transmitting is unchanged: the definition's seed
    """
    BATCH = "moves" # (rpps.profile.batch)
    SOFT = True
    offset = 0
    recover = None
    clear, clear_bits = None, 0

    def __init__(self, sequence, frame=None, period=None, seed_component=None, recover=None, passes=None, offset=None):
        super().__init__()
        self.seq = self._unseeded = sequence
        self.frame = frame
        self.period = None if period is None else int(period)
        self.passes = None
        if passes:
            if not self.period or frame is not None:
                raise ConfigError(f"scramble {sequence.name}: `pass` is positions of a `period`")
            self.passes = sorted({int(p) for p in passes})
            if self.passes[0] < 0 or self.passes[-1] >= self.period or len(self.passes) == self.period:
                raise ConfigError(f"scramble {sequence.name}: `pass` positions inside the period {self.period}, not all of them")
            self._rank = np.full(self.period, -1, np.int64)
            keep = np.setdiff1d(np.arange(self.period), self.passes)
            self._rank[keep] = np.arange(len(keep))
        if offset is not None:
            self.offset = int(offset)
        self.marker = None if frame is None else frame.get("marker")
        self._mask, self._mask_at = None, None
        self._seeded = None # A sequence with a new seed, waiting for a frame start
        self.seed_from(seed_component)
        if recover is not None:
            self.recover_from(recover)

    def recover_from(self, bits):
        """Read the sequence from the first `bits` bits of every frame, zeros before scrambling (see the class)"""
        if self.frame is not None or self.period is not None:
            raise ConfigError(f"scramble {self.seq.name}: recover is for a sequence restarted by frame starts, not `frame` or `period`")
        parts = getattr(self.seq, "components", ())
        if len(parts) != 1 or int(bits) < self.seq.register:
            raise ConfigError(f"scramble {self.seq.name}: recover reads a recurrence of one component from at least its "
                              f"register's bits, not {bits}")
        self.recover = int(bits)

    def _recovering(self, ctx, key, bits):
        """Descrambling with the sequence read from each frame's first bits"""
        st = ctx.get((key, "recover"))
        if self._restart:
            self._restart, st = False, None
        seq, held, pos = st if st is not None else (None, bits[:0], 0)
        out, i = [], 0
        while i < len(bits):
            n = len(bits) - i if not self.length else min(len(bits) - i, self.length - pos - len(held))
            x, i = bits[i:i + n], i + n
            if seq is None:
                x = np.concatenate((held, x))
                if len(x) < self.recover and not (self.length and len(x) >= self.length):
                    held = x
                    continue
                known = x[:self.recover]
                known = (known < 0) if x.dtype.kind == "f" else known.astype(bool)
                held = x[:0]
                if len(known) >= self.seq.register:
                    seq = self.seq.starting_with(known.astype(np.uint8))
            if seq is not None:
                mask = seq.bits(len(x), pos)
                x = x*(1.0 - 2.0*mask) if x.dtype.kind == "f" else x.astype(bool) ^ mask.astype(bool)
            out.append(x)
            pos += len(x)
            if self.length and pos >= self.length:
                seq, pos = None, 0
        if ctx.get(FLUSH) and len(held): # Too few bits to read a sequence from: as they came
            out.append(held)
            held, pos = held[:0], pos + len(held)
        ctx[(key, "recover")] = (seq, held, pos)
        empty = bits[:0] if bits.dtype.kind == "f" else bits[:0].astype(bool)
        return np.concatenate(out) if out else empty

    def seed_from(self, component=None):
        """Which component of the sequence `control(seed=...)` starts (None: its only one)"""
        parts = getattr(self._unseeded, "specs", None)
        if component is not None and (parts is None or not 0 <= int(component) < len(parts)):
            raise ConfigError(f"scramble {self.seq.name}: seed_component {component}: the sequence has "
                              f"{len(parts or [])} components")
        self.seed_component = None if component is None else int(component)
        takes = {"length": "live", "frame": "live"}
        if self.frame is None:
            takes["offset"] = "live"
            takes["clear"] = "live"
        if parts is not None and (self.seed_component is not None or len(parts) == 1):
            takes["seed"] = "live"
        self.CONTROLS = takes

    def _frames_of(self):
        """Bits in a frame the scrambler keeps by itself, None: frames start only where a control says"""
        return self.length or (len(self.mask()) if self.frame is not None or self.period is not None else None)

    def control(self, length=_KEEP, frame=None, offset=_KEEP, seed=_KEEP, clear=_KEEP):
        """As Scram.control (`length`, `frame`), and `offset`, `seed` and `clear` (see the class; None: they stay as they
        are; clear alone restarts nothing)"""
        if clear is not _KEEP:
            self.clear = None if clear is None else int(clear)
            if length is _KEEP and frame is None and offset is _KEEP and seed is _KEEP:
                return
        bare = length is _KEEP and frame is None and offset is _KEEP and seed is _KEEP
        offset = None if offset is _KEEP else offset
        seed = None if seed is _KEEP else seed
        seeded = None
        if offset is not None:
            if "offset" not in self.CONTROLS or int(offset) < 0:
                raise ConfigError(f"scramble {self.seq.name}: offset {offset}: not negative, and not with `frame`")
        if seed is not None:
            if "seed" not in self.CONTROLS:
                raise ConfigError(f"scramble {self.seq.name}: no seed to set (a recurrence; name `seed_component` when it "
                                  f"has several)")
            try:
                seeded = self._unseeded.seeded(seed, self.seed_component or 0)
            except ValueError as e:
                raise ConfigError(f"scramble {self.seq.name}: seed {seed!r}: {e}") from None
        if seeded is not None:
            self._seeded = seeded
            if length is _KEEP and frame is None and offset is None and self._frames_of():
                return # (from the next frame start)
        if offset is not None:
            self.offset = int(offset)
        if length is not _KEEP:
            super().control(length, frame)
        elif frame is not None or offset is not None or seed is not None:
            self._restart = True
        elif bare:
            super().control()

    def _reseed(self):
        """A frame starts: a new seed holds from here"""
        if self._seeded is not None:
            self.seq, self._seeded, self._mask = self._seeded, None, None

    def __str__(self):
        return f"{type(self).__name__}:{self.seq.name}"

    def mask(self):
        """Bits XOR'd onto one frame (frame bytes * 8), or onto one period"""
        if self._mask is None or (self.frame is None and self._mask_at != self.offset):
            self._mask = self._make_mask() if self.frame is not None else self.seq.bits(self.period, self.offset)
            self._mask_at = self.offset
        return self._mask

    def _make_mask(self):
        n = self.frame["bytes"]
        sp, sb = self.frame.get("sync_period", 0), self.frame.get("sync_bytes", 0)
        first = self.frame.get("skip_first", sb) # The sequence starts after the first sync byte
        seq = self.seq.bits((n - first)*8).reshape(-1, 8)
        mask = np.zeros((n, 8), dtype=np.uint8)
        mask[first:] = seq
        if sp:
            idx = np.arange(n)
            mask[(idx % sp) < sb] = 0
        return mask.reshape(-1)

    def _bits(self, n, start):
        if self.passes is not None: # (the sequence runs over the positions not passed, from `offset`, period after period)
            at = start + np.arange(n)
            rank = self._rank[at % self.period]
            scrambled = rank >= 0
            index = self.offset + rank # (each period starts the sequence again)
            out = np.zeros(n, np.uint8)
            if scrambled.any():
                out[scrambled] = np.asarray(self.seq.bits(int(index[scrambled].max()) + 1), np.uint8)[index[scrambled]]
            return out
        if self.frame is None and self.period is None:
            return self.seq.bits(n, start)
        m = self.mask()
        return m[(start + np.arange(n)) % len(m)]

    def encode(self, data, start=0):
        """data XOR the sequence from position `start` (0: a frame or period boundary)"""
        bits = np.asarray(data).astype(np.uint8)
        return (bits ^ self._bits(len(bits), start)).astype(bool)

    decode = encode

    def batch_key(self, n):
        """For descrambling words of `n` soft bits many at once (`decode_words`; see rpps.code.coding), each a frame of its
        own; None where a word does not start where every frame does"""
        if self.frame is not None or self.recover or self.passes or (self.length or n) < n or (self.period or n) < n:
            return None
        return ("xor", self._bits(n, self.offset).tobytes())

    def decode_words(self, words):
        return (words*(1.0 - 2.0*self._bits(words.shape[1], self.offset))).astype(np.float32)

    def soft(self, llr, start=0):
        """Descramble LLRs (positive = 0): the sign flips where the sequence is 1"""
        llr = np.asarray(llr, dtype=np.float64)
        return llr*(1.0 - 2.0*self._bits(len(llr), start))

    def _apply(self, x, start):
        """encode for bits, soft for LLRs"""
        return self.soft(x, start) if np.asarray(x).dtype.kind == "f" else self.encode(x, start)

    def kernel(self, params, how):
        """The batch scrambler of a frame restarted every `length` bits (what a profile's control gives); the periodic and
        packet-structured forms have none"""
        if how not in ("/", "*") or (self.recover and how == "/"):
            return None
        if params:
            self.control(**params)
        if not self.length or self.frame is not None or self.period is not None:
            return None
        self._reseed() # (a kernel's frame starts here)
        from ..kernels import XorMask
        return XorMask(self.seq.bits(self.length, self.offset), Category.CODE, Rep.CHANNEL if how == "*" else Rep.DATA,
                       self.seq.name)

    def _stream(self, ctx, key, bits, enc):
        if self.recover and not enc:
            return self._recovering(ctx, key, np.asarray(bits))
        self._frame_start(ctx, key)
        if self._seeded is not None: # A new seed, from the next frame start
            n, pos = self._frames_of(), ctx.get(key, 0)
            if not pos or (n and not pos % n):
                self._reseed()
            elif n and pos % n + len(bits) > n:
                k = n - pos % n
                a = self._stream(ctx, key, bits[:k], enc)
                return np.concatenate((a, self._stream(ctx, key, bits[k:], enc)))
        if self.length:
            return _framed(self, ctx, key, bits)
        start = ctx.get(key, 0)
        out = self._apply(bits, start if (self.passes is not None or self.period) else self.offset + start) # (a period's mask starts at the offset)
        if self.marker is not None and len(bits): # The first byte of each frame: the marker as sent, the sync byte as read
            pos = (start + np.arange(len(bits))) % len(self.mask())
            first = pos < 8
            if first.any():
                byte = self.marker if enc else self.frame.get("sync", self.marker ^ 0xFF)
                known = ((byte >> (7 - pos[first])) & 1).astype(bool)
                out[first] = (1.0 - 2.0*known)*SURE if out.dtype.kind == "f" else known # (known bits: sure LLRs)
        end = start + len(bits)
        if enc and self.clear is not None and self.clear_bits and self.frame is None and not self.period:
            a, b = max(self.clear - start, 0), min(self.clear + self.clear_bits - start, len(bits))
            if a < b:
                out[a:b] = False
        ctx[key] = end % len(self.mask()) if (self.frame is not None or self.period) else end
        return out

    @staticmethod
    def load(name, obj):
        from ... import sequence as _sequence
        ref = obj.get("sequence")
        if ref is None:
            raise ConfigError(f"scramble {name}: an additive scrambler names its 'sequence'")
        if isinstance(ref, str):
            seq = _sequence.load(ref)
        elif "name" in ref:
            seq = _sequence.load(ref["name"], **ref.get("args", {}))
        else: # The sequence's definition itself (a scrambler `solve` guessed)
            seq = _sequence.init(f"{name}/sequence", {"base": "sequence", **ref})
        return type(name, (Additive,), dict(name=name))(seq, obj.get("frame"), obj.get("period"), obj.get("seed_component"),
                                                        obj.get("recover"), obj.get("pass"), obj.get("offset"))

    @gpu_only
    def rows_form(self, i, rows, gpu):
        """rpps.base.rows, a GPU's: a sequence of a known period"""
        if i.kind != BITS or self.recover is not None:
            return None
        n = self.length or (8*self.frame["bytes"] if self.frame is not None else self.period)
        if not n:
            return None
        zero = np.asarray(Data(np.zeros(n, bool), flush=True)/self).astype(bool)
        one = np.asarray(Data(np.ones(n, bool), flush=True)/self).astype(bool)
        return bits_of(gpu.scramble_rows(rows, zero, zero ^ one, incap=i.cap), i)


def _framed(scr, ctx, key, bits):
    """An additive scrambler restarted every `scr.length` bits: ctx[key] is the position in the current frame"""
    bits = np.asarray(bits)
    pos = ctx.get(key, 0)
    out, i = [], 0
    while i < len(bits):
        n = min(len(bits) - i, scr.length - pos)
        if not pos:
            scr._reseed()
        out.append(scr._apply(bits[i:i + n], scr.offset + pos))
        i, pos = i + n, pos + n
        if pos >= scr.length:
            pos = 0
    ctx[key] = pos
    return np.concatenate(out) if out else np.zeros(0, dtype=bits.dtype if bits.dtype.kind == "f" else bool)
