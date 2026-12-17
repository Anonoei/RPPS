"""Adaptive equalizers, updated symbol by symbol (second class): `symbols + rp.sync.loops.CMA(11)`, `rp.sync.loops.LMS`

Each makes one output per symbol from `sps` input samples per symbol (1, or 2 for a fractionally spaced equalizer).
The taps carry across blocks, so any block length gives the same stream. First class: `rp.sync.equalize.BlockLS`, the
taps solved by least squares per window (blind, by least squares constant modulus, until the eye opens).
"""
from types import SimpleNamespace

import numpy as np

from ... import _accel
from ...base import Stage
from ... import _strings
_s = _strings.of(__name__)

class _Equalizer(Stage):
    __slots__ = ("taps", "mu", "sps")
    def __init__(self, taps=11, mu=0.01, sps=None):
        """taps: filter length. mu: step size (smaller is steadier, larger tracks faster).
        sps: input samples per symbol (None: what the data says, rounded)"""
        if taps < 1:
            raise ValueError(_s.at_least(what="taps", least=1, got=taps))
        self.taps, self.mu, self.sps = int(taps), mu, sps

    def new_state(self, meta):
        w = np.zeros(self.taps, dtype=np.complex64)
        w[self.taps//2] = 1.0 # Start as a pass-through at the middle tap
        sps = self.sps or max(1, meta.isps)
        return SimpleNamespace(w=w, tail=np.zeros(self.taps - 1, dtype=np.complex64), next=self.taps - 1, sps=sps, n=0)

    def error(self, y, st):
        """Update direction for output y: w += mu * error * conj(x)"""
        raise NotImplementedError()

    def _native_mode(self):
        """0 CMA, 1 LMS: the error functions rpps._native.equalize knows (a subclass with its own runs in Python)"""
        err = type(self).error
        return 0 if err is CMA.error else 1 if err is LMS.error else None

    def step(self, samples, st, meta):
        N, sps, mu = self.taps, st.sps, self.mu
        buf = np.concatenate((st.tail, samples.astype(np.complex64, copy=False)))
        out = []
        n, w = st.next, st.w
        mode = self._native_mode() if _accel.native is not None else None
        if mode is not None:
            pts = getattr(st, "points", None)
            train = getattr(self, "training", None)
            none = np.zeros(0, dtype=np.complex64)
            out, w, n, st.n = _accel.native.equalize(
                buf, np.ascontiguousarray(w, dtype=np.complex64), int(n), int(sps), float(mu), mode, float(getattr(self, "R", 0.0)),
                none if pts is None else np.ascontiguousarray(pts, dtype=np.complex64), pts is not None,
                none if train is None else np.ascontiguousarray(train, dtype=np.complex64), train is not None, int(st.n))
        while mode is None and n < len(buf):
            x = buf[n - N + 1:n + 1][::-1]
            y = np.dot(w, x)
            w = w + mu*self.error(y, st)*np.conj(x)
            out.append(y)
            n += sps
            st.n += 1
        keep = min(n - N + 1, len(buf))
        st.tail, st.next, st.w = buf[keep:], n - keep, w
        meta.op.Fs = meta.Fs/sps
        meta.op.sps = meta.sps/sps
        return np.asarray(out, dtype=np.complex64)

class CMA(_Equalizer):
    """Constant modulus algorithm: blind, for constant-envelope modulations (PSK, FSK) -- it fixes ISI but not rotation

    modulus: the symbol amplitude it steers towards (1.0)
    """
    __slots__ = ("R",)
    def __init__(self, taps=11, mu=0.005, sps=None, modulus=1.0):
        super().__init__(taps, mu, sps)
        self.R = modulus**2

    def error(self, y, st):
        return -y*(abs(y)**2 - self.R)

class LMS(_Equalizer):
    """Least mean squares against a training sequence for the first symbols, then against the nearest point of
    `points` (decision directed). Needs a carrier that is already locked

        eq = rp.sync.loops.LMS(11, points=rp.symbol.load("QPSK").points, training=known_symbols)

    With neither, the constellation is the detected one (meta.det, see rp.sync.Acquire), so after the
    carrier correction: `... + rp.sync.phase.FFCarrier() + rp.sync.loops.LMS(7, 0.002)`.
    """
    __slots__ = ("points", "training")
    def __init__(self, taps=11, mu=0.01, sps=None, points=None, training=None):
        super().__init__(taps, mu, sps)
        self.points = None if points is None else np.asarray(points, dtype=np.complex64)
        self.training = None if training is None else np.asarray(training, dtype=np.complex64)

    def new_state(self, meta):
        st = super().new_state(meta)
        st.points = self.points
        return st

    def step(self, samples, st, meta):
        if st.points is None and self.training is None: # The detected constellation, once there is one
            det = meta.det
            if det is None:
                return samples[:0]
            from ..acquire import candidates
            st.points = candidates([det.mod])[det.mod].astype(np.complex64)
        return super().step(samples, st, meta)

    def error(self, y, st):
        k = st.n
        if self.training is not None and k < len(self.training):
            d = self.training[k]
        elif st.points is not None:
            d = st.points[np.argmin(np.abs(st.points - y))]
        else:
            return 0.0
        return d - y
