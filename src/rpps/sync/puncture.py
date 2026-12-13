from types import SimpleNamespace

import numpy as np

from ..base import BitStage
from ..base.device import DeviceIn, streamed, SOFT
from ..code.coding import puncture_period, mismatch
from ..base.device import gpu_only

class Puncture(BitStage):
    """Find where a punctured convolutional code's puncture pattern starts, and start the stream there

        aligned = llrs + rp.sync.Puncture(rp.code.load("conv/k7_171_133/3_4")) + ...   # then Viterbi

    Block estimation on channel bits: windows of `window` coded bits at fixed stream positions, each offset into the
    puncture period tried on one by decoding it and coding the decision again; the right offset reproduces what was
    received (only channel errors differ), a wrong one does not. rotations: the constellation's turns as bit transforms
    (rp.symbol.mapping.bit_rotations: the carrier's M-fold phase left by an M-th power estimate) tried with every offset;
    the one found is applied to everything after. The first window where the best hypothesis's mismatch is under
    DECISIVE of the best one not equivalent to it (within EQUIVALENT: a code that decodes inverted bits too) decides (the stream's start is where the timing and carrier before were settling:
    there every offset decodes badly, and the pick was chance); after `max_windows` the best summed over them. The bits
    before the offset are dropped, once; after that the stream passes through. Its estimate is in `stream.est[name]`
    (offset, the mismatch rate at each offset in the window that decided, windows).

    rails: offset QPSK's two bits a symbol, its rails staggered. A quarter turn of its carrier is also half a symbol of
    timing, so the carrier and timing estimates before can leave either rail a symbol early: each rail taking the next
    symbol's bit is tried too, with every turn and offset (`rail` in the estimate: None, 0 or 1)
    """
    DECISIVE = 0.5
    EQUIVALENT = 0.02

    def __init__(self, code, window=4000, name="puncture", max_windows=8, rotations=None, rails=False):
        self.code, self.window, self.name = code, int(window), name
        self.period = puncture_period(code)
        self.max_windows = int(max_windows)
        self.rotations = list(rotations) if rotations else [None]
        self.k = len(self.rotations[0][0]) if self.rotations[0] is not None else 1
        self.rails = (None, 0, 1) if rails else (None,)
        if rails:
            if self.k not in (1, 2):
                raise ValueError(f"Puncture: rails are the two bits a symbol of offset QPSK, not {self.k}")
            self.k = 2

    def __str__(self):
        return f"Puncture({self.code.name})"

    def new_state(self, meta):
        return SimpleNamespace(pending=None, offset=None, rates=None, checked=0, total=None, windows=0, rot=None, held=None,
                               rail=None, last=None)

    def _rate(self, hard):
        k, n = mismatch(self.code, hard)
        return k/n if n else 1.0

    def _turn(self, x, rot):
        """x (a whole number of symbols' bits or LLRs) turned by rot = (perm, flip)"""
        if rot is None or (list(rot[0]) == list(range(self.k)) and not any(rot[1])):
            return x
        perm, flip = rot
        y = np.asarray(x).reshape(-1, self.k)[:, list(perm)]
        if y.dtype.kind == "f":
            return (y*np.where(flip, -1.0, 1.0)).reshape(-1).astype(np.asarray(x).dtype)
        return (y.astype(bool) ^ np.asarray(flip, bool)).reshape(-1).astype(np.asarray(x).dtype)

    def _whole(self, st, x):
        """x after what was held back, cut to whole symbols (the rest held for the next call)"""
        x = x if st.held is None else np.concatenate((st.held, x))
        n = len(x)//self.k*self.k
        st.held = x[n:] if n < len(x) else None
        return x[:n]

    @staticmethod
    def _late(x, rail):
        """x (whole pairs) with `rail`'s bit taken from the next pair: a pair shorter"""
        if rail is None or len(x) < 2:
            return x
        y = x[:-2].copy()
        y[rail::2] = x[2 + rail::2]
        return y

    def _follow(self, st, x, flush):
        """The stream once the hypothesis is chosen: whole symbols, the late rail put right, turned"""
        x = self._whole(st, x)
        if st.rail is not None:
            if st.last is not None:
                x = np.concatenate((st.last, x))
            if flush and len(x): # (the last symbol's late bit never came: an erasure)
                x = np.concatenate((x, np.zeros(2, x.dtype)))
            st.last = x[-2:] if len(x) >= 2 and not flush else None
            x = self._late(x, st.rail)
        return self._turn(x, st.rot)

    def step(self, x, st, meta):
        x = np.asarray(x)
        if st.offset is not None:
            return self._follow(st, x, meta.flush) if self.k > 1 else x
        st.pending = x if st.pending is None else np.concatenate((st.pending, x))
        step = np.lcm(self.period, self.k)
        n = self.window//step*step
        hyps = [(o, r, rail) for rail in self.rails for r in range(len(self.rotations)) for o in range(self.period)]
        extra = self.period + (2 if len(self.rails) > 1 else 0)
        while st.offset is None and len(st.pending) - st.checked >= n + extra:
            c = st.checked # (a multiple of the period and the symbol from the stream's start: alike in every window)
            rates = []
            for o, r, rail in hyps:
                seg = st.pending[c:c + n + extra]
                seg = self._late(seg[:len(seg)//self.k*self.k], rail)
                seg = np.concatenate((self._turn(seg[:n], self.rotations[r]), seg[n:n + self.period]))[o:o + n]
                rates.append(self._rate(seg < 0 if seg.dtype.kind == "f" else seg.astype(bool)))
            st.total = np.asarray(rates) if st.total is None else st.total + rates
            st.windows += 1
            low = min(rates)
            # Of the hypotheses as good as the best (a turn a code is transparent to: inverted bits), the first: no turn
            # unless one decodes clearly better (what follows, a sync word's polarity, takes inverted bits)
            best = next(i for i, v in enumerate(rates) if v <= low + self.EQUIVALENT)
            others = [v for v in rates if v > low + self.EQUIVALENT]
            if len(hyps) == 1 or (others and rates[best] < self.DECISIVE*min(others)):
                st.offset, st.rot, st.rail, st.rates = *hyps[best], rates
            elif st.windows >= self.max_windows:
                b = next(i for i, v in enumerate(st.total) if v <= min(st.total) + self.EQUIVALENT*st.windows)
                st.offset, st.rot, st.rail, st.rates = *hyps[b], list(st.total/st.windows)
            else:
                st.checked += n
        if st.offset is None and meta.flush and len(st.pending) >= self.period: # The stream's end: the best so far
            b = int(np.argmin(st.total)) if st.total is not None else 0
            st.offset, st.rot, st.rail = hyps[b]
            st.rates = list(st.total/st.windows) if st.total is not None else None
        if st.offset is None:
            return x[:0]
        pending, st.pending = st.pending, None
        rot = self.rotations[st.rot]
        st.rot = rot
        out = self._follow(st, pending, meta.flush)[st.offset:] if self.k > 1 else pending[st.offset:]
        meta.stream.est[self.name] = dict(offset=st.offset, windows=st.windows, rail=st.rail, rotation=None if rot is None else
                                          {"perm": list(rot[0]), "flip": list(rot[1])},
                                          rates=None if st.rates is None else [round(float(r), 4) for r in st.rates])
        return out

    @gpu_only
    def rows_form(self, i, rows, gpu):
        """rpps.base.rows, a GPU's: a code whose trellis the device decodes"""
        trellis = getattr(self.code, "trellis", None)
        t = trellis() if i.kind == SOFT and trellis is not None else None
        if t is None or len(self.rails) > 1:
            return None
        rotations = None if self.rotations == [None] else self.rotations
        stage = gpu.puncture_rows(rows, *t, rotations, period=self.period, window=self.window, max_windows=self.max_windows,
                                  decisive=self.DECISIVE, equivalent=self.EQUIVALENT, incap=i.cap,
                                  outcap=i.cap + 2*self.period + 64)
        return streamed(stage, DeviceIn(SOFT, stage.cap, i.Fs, 1), backlog=stage.backlog)
