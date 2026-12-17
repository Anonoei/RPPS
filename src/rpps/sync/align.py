from types import SimpleNamespace

import numpy as np

from .. import events
from ..base import BitStage, Digital, dtype
from ..base.rpps import Pipe, align as _whole
from ..base.types import Category, Rep
from ..base.device import bits_of, BITS
from ..base.control import publish, anchor
from .checks import build as build_check
from ..base.device import gpu_only

class Align(BitStage):
    """Align a bit stream on a marker that repeats every `period` units, and resolve its polarity

        aligned = coded_bits + rp.sync.Align(period=204, pattern=[0xB8] + [0x47]*7)   # DVB-S after Viterbi
        aligned = bits + rp.sync.Align(period=64, markers=(0x7E,))                     # any of a set, every period

    Takes channel or data bits, as LLRs or hard bits, and gives the same form back, starting on a marker and with the
    polarity put right (LLRs negated, bits inverted). This is sync on bits: block estimation, then
    tracking at the block rate.

    What starts each period is either
      markers: a set of unit values, any of which may start any period, or
      pattern: what starts each period in turn, repeating: a value, or a set of values, per period. DVB-S sends 0x47 and,
        every eighth packet, 0xB8. As a set those two cannot tell the polarity (inverted, one is the other); as a pattern
        they can, and the pattern's phase is found too.

    Acquisition: once enough periods are in, every bit offset, pattern phase and polarity is scored by the fraction of
    periods that start as expected, and the best one locks if it reaches `threshold`. Otherwise the oldest period is
    dropped and it tries again as more arrives. What comes before lock is dropped (counted).
    Tracking: each whole period's start is checked, and it goes out as it completes; one that doesn't start as expected
    waits for the next that does. After `misses` of those in a row the lock is given up, they are not sent, and acquisition
    starts again from the first of them.

      check: no fixed value: the blocks that pass a check (rpps.sync.checks, a dict): a code's parity, with its cycle of
        offset words (`{"code": "rds"}`), a constant weight, a unit repeated further on, the majority of copies. The
        check may read past the period (output then waits for those bits; at a flush the periods left go out as they
        are). A period is good when its score reaches `ok`. With start "pattern" and a cycle, only whole cycles go out
        (a decoder after it counts words from its first bit): losing lock drops the cycle it happens in, through the
        period that missed.

    stride: bits between the offsets a period may start at, counted from the first bit given (default 1: any bit), a
    divisor of a period's bits: a superframe of whole frames, given frame-aligned bits, starts on a frame (and a short
    check word is looked at no more than that)

    `period` and `stride` can be controlled (a header names a sub-channel's size): a new value starts acquisition over,
    what was held dropped; the value in use changes nothing.

    Positions: what the first lock drops is not anchored (a deinterleaver's start-up, dropped there, then cancels its
    delay). What is dropped after output has started (a lock lost and found again) is, for placing what comes after in the
    input; changes carried forward do not use it (when it becomes known depends on the blocks).

    period: units per period. unit: bits per unit (8: bytes, most significant bit first). acquire: periods to score, at
    least one whole pattern (it waits for one period more, so every offset is scored on whole periods; at the stream's
    end, with a check, the offsets it holds whole periods at: a capture of one frame locks). start: "any" period, or "pattern": the output starts on the pattern's first position (a frame
    of periods: DVB-S energy dispersal restarts every 8 packets). publish: each period out is a frame start, {"frame": k}
    published from it (rpps.base.control; "bits": the period's), so a header after it reads one period at a time (DVB-S's transport packets).
    Its estimates are in `stream.est[name]`.
    """
    def __init__(self, period, markers=None, pattern=None, unit=8, acquire=None, threshold=0.9, misses=3, polarity=True,
                 name="align", start="any", publish=False, check=None, ok=0.5, stride=1):
        if start not in ("any", "pattern"):
            raise ValueError(f"start is 'any' or 'pattern', not {start!r}")
        self.start, self.publish = start, bool(publish)
        if sum(v is not None for v in (markers, pattern, check)) != 1:
            raise ValueError("give one of markers (any of a set), pattern (one per period) or check")
        self.period, self.unit = int(period), int(unit)
        self.check, self.ok = None if check is None else build_check(check), float(ok)
        if self.check is None:
            rows = [markers] if pattern is None else list(pattern)
            self._allowed = np.zeros((len(rows), 1 << self.unit), dtype=bool) # [pattern position, unit value]: expected?
            for i, r in enumerate(rows):
                self._allowed[i, np.atleast_1d(np.asarray(r, dtype=np.int64))] = True
            self.length = len(rows)
            self._history = self._look = 0
        else:
            self.length = self.check.positions
            self._history = self.check.history
            self._look = max(0, self.check.reach - self.period*self.unit) # bits past a period its check reads
        acquire = max(8, 2*self.length) if acquire is None else int(acquire)
        self.acquire, self.threshold, self.misses = int(acquire), float(threshold), int(misses)
        self.polarity, self.name = bool(polarity), name
        self.stride = int(stride)
        self._shape_ok(self.period, self.stride)
        self._w = 1 << np.arange(self.unit - 1, -1, -1) # Unit value from its bits, first bit most significant

    def __str__(self):
        return f"Align({self.name})"

    CONTROLS = {"period": "live", "stride": "live"}
    FAILED = True # (what a decoder before it could not decode stays with its bits)

    def _shape_ok(self, period, stride):
        if period < 1 or stride < 1 or (period*self.unit) % stride:
            raise ValueError(f"align: a stride of {stride} bits does not divide a period of {period} units of {self.unit}")

    def control(self, period=None, stride=None):
        period = self.period if period is None else int(period)
        stride = self.stride if stride is None else int(stride)
        self._shape_ok(period, stride)
        self.period, self.stride = period, stride
        if self.check is not None:
            self._look = max(0, self.check.reach - period*self.unit)

    @property
    def span(self):
        """Bits in one period"""
        return self.period*self.unit

    def new_state(self, meta):
        return SimpleNamespace(prev=np.zeros(self._history, bool), pending=None, bad=None, pend_pos=None, locked=False, flip=False, miss=0, index=0,
                               dropped=0, periods=0, fraction=0.0, boundary=None, locks=0, frames=0,
                               shape=(self.period, self.stride), gap=False)

    @staticmethod
    def _hard(x):
        return x < 0 if x.dtype.kind == "f" else x.astype(bool)

    def _units(self, bits):
        """Unit values of whole units of hard bits"""
        n = len(bits)//self.unit*self.unit
        return bits[:n].reshape(-1, self.unit).astype(np.int64) @ self._w

    def _expected(self, heads, first):
        """Which of these period starts are as expected, the first being pattern position `first`"""
        idx = (first + np.arange(len(heads))) % self.length
        return self._allowed[idx, heads]

    def _estimate_check(self, bits, prev):
        """`_estimate` by the check: `acquire` periods at every offset, scored for every polarity and cycle position"""
        P, J, L, g = self.span, self.acquire, self.length, self.stride
        ks = (np.arange(J)[:, None]*P + np.arange(0, P, g)[None, :]).reshape(-1)
        best = (0.0, 0, False, 0)
        for flip in (False, True) if self.polarity else (False,):
            b = np.concatenate((prev, bits))
            s = self.check.score(~b if flip else b, ks).reshape(L, J, P//g)
            j = np.arange(J)
            sc = np.stack([s[(first + j) % L, j].mean(axis=0) for first in range(L)], axis=1) # [offset, first position]
            off, first = np.unravel_index(int(np.argmax(sc)), sc.shape)
            if sc[off, first] > best[0] + 1e-12:
                best = (float(sc[off, first]), int(off)*g, flip, int(first))
        return best

    def _good_checks(self, st, count, final):
        """Whether each of the first `count` pending periods passes at its cycle position (at a flush, one whose check
        reaches past the stream's end counts as passing)"""
        P = self.span
        bits = np.concatenate((st.prev, self._hard(st.pending)))
        reach = self.check.reach
        whole = min(count, max(0, (len(st.pending) - reach)//P + 1)) if final else count
        ok = np.ones(count, bool)
        if whole:
            s = self.check.score(~bits if st.flip else bits, np.arange(whole)*P)
            ok[:whole] = s[(st.index + np.arange(whole)) % self.length, np.arange(whole)] >= self.ok
        return ok

    def _estimate(self, bits):
        """Best (fraction, bit offset, polarity flipped, pattern position of the first period) over a window of hard bits"""
        from ..math.bits import periodic_scores
        sc = periodic_scores(bits, self.span, self.unit, self._allowed, polarity=self.polarity)
        if self.stride > 1 and sc.size:
            sc = np.where((np.arange(sc.shape[1]) % self.stride == 0)[None, :, None], sc, 0.0)
        if not sc.size or sc.max() <= 0:
            return (0.0, 0, False, 0)
        flip, off, first = np.unravel_index(int(np.argmax(sc)), sc.shape)
        return (float(sc[flip, off, first]), int(off), bool(flip), int(first))

    def step(self, x, st, meta):
        x = np.asarray(x)
        if st.shape != (self.period, self.stride): # (controlled: what was held belongs to the old periods)
            st.__dict__.update(vars(self.new_state(meta)), dropped=st.dropped + (0 if st.pending is None else len(st.pending)),
                               periods=st.periods, locks=st.locks, frames=st.frames, gap=st.periods > 0)
        if st.pending is None:
            st.pending, st.pend_pos = x[:0], meta.pos
        if meta.failed is not None or st.bad is not None: # (`bad`: a mask beside `pending`, once anything has failed)
            had = np.zeros(len(st.pending), bool) if st.bad is None else st.bad
            st.bad = np.concatenate((had, np.zeros(len(x), bool) if meta.failed is None else meta.failed))
        st.pending = np.concatenate((st.pending, x))
        P, out, bad = self.span, [], []
        final, look = bool(meta.flush), self._look
        cycles = self.check is not None and self.start == "pattern" and self.length > 1
        while True:
            if not st.locked:
                need = (self.acquire + 1)*P + look # One period more, so every offset sees `acquire` whole periods
                last = final and self.check is not None and len(st.pending) >= self.acquire*P + look
                if len(st.pending) < need and not last: # (the end: the offsets it holds whole periods at, by the check)
                    break
                if self.check is None:
                    frac, off, flip, first = self._estimate(self._hard(st.pending[:need]))
                else:
                    bits = self._hard(st.pending[:need])
                    if len(bits) < need: # (random bits after the end: an offset whose periods reach them fails its
                        pad = np.random.default_rng(0).integers(0, 2, need - len(bits)).astype(bool) # check; zeros
                        bits = np.concatenate((bits, pad))                                           # are a codeword)
                    frac, off, flip, first = self._estimate_check(bits, st.prev)
                if len(st.pending) < need and frac < self.threshold:
                    break
                if frac >= self.threshold:
                    st.locked, st.flip, st.miss, st.fraction, st.index = True, flip, 0, frac, first
                    st.locks += 1
                    self._drop(st, off)
                    if self.start == "pattern" and first: # On to the pattern's first position: a whole frame of periods
                        skip = self.length - first
                        self._drop(st, skip*P)
                        st.index = 0
                    st.boundary = st.pend_pos
                else:
                    self._drop(st, P) # Not there yet: forget the oldest period and wait for more
                continue
            count = max(0, len(st.pending) - (0 if final else look))//P
            if cycles and not final:
                count -= count % self.length
            if not count:
                break
            chunk = st.pending[:count*P]
            if st.flip:
                chunk = -chunk if chunk.dtype.kind == "f" else ~chunk.astype(bool)
            if self.check is None:
                heads = self._units(self._hard(chunk).reshape(-1, P)[:, :self.unit].reshape(-1))
                ok = self._expected(heads, st.index)
            else:
                ok = self._good_checks(st, count, final)
            k, lost = len(ok), None
            for i, good in enumerate(ok): # Track: count misses in a row; give the lock up after `misses`
                st.miss = 0 if good else st.miss + 1
                if st.miss >= self.misses:
                    k = max(0, i + 1 - st.miss) # Keep the periods before the misses started
                    lost = i + 1
                    break
            held = lost is None and not final and st.miss > 0
            if held: # Periods that missed wait for one that doesn't (or the lock's end), however the blocks are cut
                k -= st.miss
                st.miss = 0 # (they are looked at again)
            if cycles and (held or lost is not None):
                k -= k % self.length
            n_out = sum(len(c) for c in out)
            if k and st.gap: # The first periods after a drop
                anchor(meta, self, st.pend_pos, n_out, back=True)
                st.gap = False
            if self.publish:
                for j in range(k):
                    at = st.pend_pos + j*P
                    anchor(meta, self, at, n_out + j*P)
                    publish(meta, self, {"frame": st.frames, "bits": P}, at=at, out=n_out + j*P)
                    st.frames += 1
            out.append(chunk[:k*P])
            bad.append(np.zeros(k*P, bool) if st.bad is None else st.bad[:k*P])
            st.periods += k
            st.index = (st.index + k) % self.length
            self._consume(st, k*P)
            if lost is not None:
                if self.check is not None: # (the periods that missed are of no use, and would be tried again)
                    self._drop(st, (lost - k)*P)
                st.locked, st.miss = False, 0
                continue
            if final or held:
                break
            continue
        meta.stream.est[self.name] = dict(locked=st.locked, boundary=st.boundary, polarity=-1 if st.flip else 1,
                                          fraction=st.fraction, periods=st.periods, dropped=st.dropped, locks=st.locks,
                                          index=st.index)
        mask = np.concatenate(bad) if bad else None
        meta.failed = mask if mask is not None and mask.any() else None
        return np.concatenate(out) if out else x[:0]

    def _consume(self, st, n):
        if self._history and n:
            st.prev = np.concatenate((st.prev, self._hard(st.pending[:n])))[-self._history:]
        st.pending, st.pend_pos = st.pending[n:], st.pend_pos + n
        if st.bad is not None:
            st.bad = st.bad[n:]

    def _drop(self, st, n):
        self._consume(st, n)
        st.dropped += n
        if n > 0 and st.periods > 0 and not st.gap: # (once a stretch: how it is dropped depends on the block cut)
            events.report("slip", "alignment lost: items dropped", step=type(self).__name__)
        st.gap = st.gap or (n > 0 and st.periods > 0)

    @gpu_only
    def rows_form(self, i, rows, gpu):
        """rpps.base.rows, a GPU's: a pattern or markers, no check or stride"""
        if i.kind != BITS or self.check is not None or self.publish or self.stride != 1:
            return None
        if not (self.acquire <= 64 and self.length <= 16 and self.unit <= 16 and self.misses <= self.acquire):
            return None
        return bits_of(gpu.align_rows(rows, self._allowed, self.period, self.unit, self.acquire, self.threshold, self.misses,
                                      self.polarity, self.start == "pattern", incap=i.cap), i)

class AlignTx(Pipe):
    """The transmit side of an `Align`: known bits written into every period, over what the steps before left there

        framed = bits * rp.sync.AlignTx(512, [(range(8), [0, 0, 0, 1, 1, 0, 1, 1])])   # an alignment word at each period's start

    period: bits per period. writes: [(positions within the period, the bits there)]. The stream is whole periods: its
    last is filled out with zeros. Receiving, the bits pass as they are (the `Align` finds them)"""
    CATEGORY = Category.SYNC

    def __init__(self, period, writes):
        self.period = int(period)
        at = [np.asarray(list(p), np.int64).reshape(-1) for p, _ in writes]
        bits = [np.asarray(b, bool).reshape(-1) for _, b in writes]
        if not at or any(len(p) != len(b) for p, b in zip(at, bits)):
            raise ValueError("AlignTx: each write is as many bits as positions")
        self.at, self.bits = np.concatenate(at), np.concatenate(bits)
        if len(self.at) and not 0 <= self.at.min() <= self.at.max() < self.period:
            raise ValueError(f"AlignTx: the bits written are within a period of {self.period}")

    def __str__(self):
        return f"AlignTx({len(self.at)}/{self.period})"

    def takes(self, encode):
        return {Rep.DATA, Rep.CHANNEL}

    def pos_rate(self, decode):
        return 1.0

    def encode(self, data):
        ctx = dict(data.ctx)
        y = _whole(ctx, (self, "tx"), np.asarray(data.bits()).astype(bool).reshape(-1), self.period, pad=True).copy()
        y.reshape(-1, self.period)[:, self.at] = self.bits
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.CHANNEL)

    def decode(self, data):
        return data
