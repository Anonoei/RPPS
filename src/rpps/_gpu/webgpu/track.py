"""Block timing and carrier estimation (track.wgsl; the callers: rpps.sync). Windows of samples held (`Front.hold`), each
with its own phase line: `start` the first sample's index, `count`, `phi0` and `rate` in turns (a turn: 1.0)"""
import numpy as np

from .core import operation


def _turns(v):
    """Turns as wrapping 32-bit words"""
    v = np.asarray(v, dtype=np.float64)
    return (np.round((v - np.floor(v))*4294967296.0).astype(np.int64) & 0xffffffff).astype(np.uint32)


class Track:
    def _windows(self, start, count, phi0, rate):
        return self.upload("track_win", np.stack((np.asarray(start, np.uint32), np.asarray(count, np.uint32),
                                                  _turns(phi0), _turns(rate)), axis=1))

    def _over(self, held, entry, order, start, count, phi0, rate, per):
        n = len(start)
        if not n:
            return np.zeros((0, 4*per), np.float32)
        out = []
        for a in range(0, n, self.max_groups):
            s = slice(a, a + self.max_groups)
            m = len(start[s])
            sums = self.buffer("track_sums", 16*per*m)
            bind = {1: held.buffer, 2: self._windows(start[s], count[s], phi0[s], rate[s]), 3: sums}
            if entry == "power":
                bind[0] = self.uniform(order)
            got, = self._read(held, self.step("track", entry, bind, m), (sums, np.float32, 4*per*m))
            out.append(got.reshape(m, 4*per))
        return np.concatenate(out)

    @operation
    def line_sums(self, held, start, count, phi0, rate):
        """Per window (first, second, energy): sum |x|^2 e^{-j 2 pi phase} over each half, and sum |x|^2"""
        v = self._over(held, "line", 0, start, count, phi0, rate, 2).astype(np.float64)
        return v[:, 0] + 1j*v[:, 1], v[:, 2] + 1j*v[:, 3], v[:, 4]

    @operation
    def power_sums(self, held, start, count, phi0, rate, order):
        """Per window (sum z, sum |z|) of z = unit(x e^{-j 2 pi phase})^order"""
        v = self._over(held, "power", order, start, count, phi0, rate, 1).astype(np.float64)
        return v[:, 0] + 1j*v[:, 1], v[:, 2]

    @operation
    def turn_back(self, held, start, count, phi0, rate):
        """Every window's samples times e^{-j 2 pi phase}, one window after another"""
        starts = np.concatenate(([0], np.cumsum(count))).astype(np.uint32)
        n = int(starts[-1])
        if not n:
            return np.zeros(0, np.complex64)
        out = self.buffer("track_out", 8*n)
        step = self.step("track", "turn", {0: self.uniform(n, len(start)), 1: held.buffer,
                                           2: self._windows(start, count, phi0, rate), 4: out,
                                           5: self.upload("track_starts", starts)}, self._groups(n))
        return self._read(held, step, (out, np.complex64, n))[0]

    @operation
    def acquire_peaks(self, held, start, count, order, N):
        """Per window the largest of the N-point FFT of unit(x)^order: (bin, magnitudes before, at, after) (W, 4)"""
        W = len(start)
        out = np.empty((W, 4), np.float32)
        most = max(1, min(self.max_groups, self.max_binding//(8*N)))
        for a in range(0, W, most):
            s = slice(a, a + most)
            m = len(start[s])
            u = self.uniform(order, N, m)
            win = self._windows(start[s], count[s], np.zeros(m), np.zeros(m))
            z, got = self.buffer("track_spec", 8*N*m), self.buffer("track_sums", 16*m)
            first = held.pending + [self.step("track", "pad", {0: u, 1: held.buffer, 2: win, 6: z}, self._groups(N*m))]
            held.pending = []
            more, Z = self._transform(z, N, m, 1.0, "track")
            steps = first + more + [self.step("track", "peak", {0: u, 3: got, 6: Z}, m)]
            r, = self.run(steps, reads=[(got, np.float32, 4*m)])
            out[a:a + m] = r.reshape(m, 4)
        return out
