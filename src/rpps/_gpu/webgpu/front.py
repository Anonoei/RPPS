"""The receive front's operations (front.wgsl; the callers: rpps.sync). `hold` puts a stream's samples on the device once a
call; what is read from them comes back as numpy. Instants are relative to the first sample held, and step by step"""
from typing import TYPE_CHECKING, Any

import numpy as np

from .core import operation


def _fixed(v):
    """Instants as (lo, hi) words of 32.32 fixed point"""
    t = np.round(np.asarray(v, dtype=np.float64)*4294967296.0).astype(np.int64)
    return np.stack((t & 0xffffffff, (t >> 32) & 0xffffffff), axis=-1).astype(np.uint32)


class Held:
    """Samples on the device (its own buffer: a stream's, not shared). `pending`: dispatches that make them, run with the
    first read of them"""
    def __init__(self, buffer, n, pending=()):
        self.buffer, self.n, self.pending = buffer, n, list(pending)


class Front:
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    def hold(self, x):
        x = np.ascontiguousarray(x, dtype=np.complex64)
        b = self.new_buffer(8*len(x))
        if len(x):
            self.write(b, x)
        return Held(b, len(x))

    def _front(self, a=0, b=0, c=0, f=0.0):
        return self.uniform(a, b, c, float(f))

    def _taps(self, taps):
        h = np.ascontiguousarray(taps, dtype=np.complex64)
        return self.constant(("front_taps", h.tobytes()), lambda: h)

    def _read(self, held, step, *reads):
        """`step` after what makes `held`, and what it leaves"""
        out = self.run(held.pending + [step], reads=reads)
        held.pending = []
        return out

    @operation
    def preamble_metric(self, y, preamble, energy):
        """(c, m) at every position of `y` a whole preamble fits: its correlation with `preamble`, and that normalized by
        the window's and the preamble's energies (as rpps._native.preamble_metric, in float32)"""
        y = np.ascontiguousarray(y, dtype=np.complex64)
        L = len(preamble)
        npos = len(y) - L + 1
        if npos <= 0:
            return np.zeros(0, np.complex64), np.zeros(0, np.float32)
        xb = self.upload("front_x", y)
        c, m = self.buffer("front_out", 8*npos), self.buffer("front_real", 4*npos)
        step = self.step("front", "preamble", {0: self._front(a=npos, b=L, f=energy), 1: xb,
                                               2: self._taps(np.conj(preamble)), 3: c, 4: m}, (npos + 255)//256)
        return tuple(self.run([step], reads=[(c, np.complex64, npos), (m, np.float32, npos)]))

    @operation
    def fir(self, x, taps):
        """`x` filtered by `taps` (the first len(x) outputs), held"""
        held = self.hold(x)
        out = Held(self.new_buffer(8*held.n), held.n)
        if held.n:
            out.pending = [self.step("front", "fir", {0: self._front(a=held.n, b=len(taps)), 1: held.buffer,
                                                      2: self._taps(taps), 3: out.buffer}, (held.n + 255)//256)]
        return out

    def _sets(self, A, S, counts):
        sets = np.concatenate((_fixed(A), _fixed(S)), axis=1)
        starts = np.concatenate(([0], np.cumsum(counts))).astype(np.uint32)
        return self.upload("front_sets", sets), self.upload("front_starts", starts), starts

    @operation
    def energy(self, held, A, S, counts):
        """Sum of |y|^2 over each set of instants A[s] + k S[s], k < counts[s] (cubic)"""
        sets, starts, _ = self._sets(A, S, counts)
        out = self.buffer("front_real", 4*len(counts))
        step = self.step("front", "energy", {0: self._front(a=held.n), 1: held.buffer, 4: out, 5: sets, 6: starts},
                         len(counts))
        got, = self._read(held, step, (out, np.float32, len(counts)))
        return got.astype(np.float64)

    @operation
    def values(self, held, A, S, counts):
        """y at every instant of the sets, one set after another (cubic)"""
        sets, starts, s = self._sets(A, S, counts)
        n = int(s[-1])
        out = self.buffer("front_out", 8*n)
        step = self.step("front", "values", {0: self._front(a=held.n, b=len(counts), c=n), 1: held.buffer, 3: out,
                                             5: sets, 6: starts}, (n + 255)//256)
        return self._read(held, step, (out, np.complex64, n))[0]
