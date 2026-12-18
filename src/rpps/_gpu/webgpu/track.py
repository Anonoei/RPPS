"""Block timing's window sums (track.wgsl; the caller: rpps.sync.time.OerderMeyr). Windows of samples held
(`Front.hold`), each with its own phase line: `start` the first sample's index, `count`, `phi0` and `rate` in turns (a
turn: 1.0)"""
from typing import TYPE_CHECKING, Any

import numpy as np

from .core import operation


def _turns(v):
    """Turns as wrapping 32-bit words"""
    v = np.asarray(v, dtype=np.float64)
    return (np.round((v - np.floor(v))*4294967296.0).astype(np.int64) & 0xffffffff).astype(np.uint32)


class Track:
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    @operation
    def line_sums(self, held, start, count, phi0, rate):
        """Per window (first, second, energy): sum |x|^2 e^{-j 2 pi phase} over each half, and sum |x|^2"""
        out = [np.zeros((0, 8), np.float32)]
        for a in range(0, len(start), self.max_groups):
            s = slice(a, a + self.max_groups)
            m = len(start[s])
            win = self.upload("track_win", np.stack((np.asarray(start[s], np.uint32), np.asarray(count[s], np.uint32),
                                                     _turns(phi0[s]), _turns(rate[s])), axis=1))
            sums = self.buffer("track_sums", 32*m)
            got, = self._read(held, self.step("track", "line", {1: held.buffer, 2: win, 3: sums}, m),
                              (sums, np.float32, 8*m))
            out.append(got.reshape(m, 8))
        v = np.concatenate(out).astype(np.float64)
        return v[:, 0] + 1j*v[:, 1], v[:, 2] + 1j*v[:, 3], v[:, 4]
