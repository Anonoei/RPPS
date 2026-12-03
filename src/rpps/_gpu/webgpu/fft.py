"""FFTBank's operation (fft.wgsl; the caller: rpps.signal.fftbank): the forward FFT of every hop once, then each channel's
bins and inverse FFT from it, in float32"""
import numpy as np


class FFT:
    def _groups(self, items):
        """Dispatch (x, y) for `items` invocations of 256-wide groups"""
        g = (items + 255)//256
        x = min(g, self.max_groups)
        return (x, (g + x - 1)//x)

    def _twiddles(self, n):
        return self.constant(("twiddle", n), lambda: np.exp(-2j*np.pi*np.arange(max(n//2, 1))/n).astype(np.complex64))

    def _transform(self, first, n, rows, sign, name):
        """Stages of the FFT of `rows` rows of `n` in the buffer `first`: (steps, the buffer holding the result)"""
        a, b = first, self.buffer(f"fft_{name}1", 8*n*rows)
        tw = self._twiddles(n)
        steps, span = [], 1
        while span < n:
            u = self.uniform(n, rows, span, n//(2*span), 0, 0, 0, float(sign), 0)
            steps.append(self.step("fft", "stage", {0: u, 1: a, 2: b, 3: tw}, self._groups(n//2*rows)))
            a, b = b, a
            span *= 2
        return steps, a

    def fft_channels(self, segs, channels):
        """The channels of hops `segs` (rows, n): channels is [(bins (m,), mask (m,) real, first, keep, ramp (keep,),
        turn (rows,))]; each gives (rows, keep): the inverse FFT of the hop's `bins` under `mask` (with numpy's 1/m),
        its samples [first, first + keep) turned by ramp x turn"""
        segs = np.ascontiguousarray(segs, dtype=np.complex64)
        rows, n = segs.shape
        out = []
        most = max(1, self.max_binding//(8*n))
        if rows > most:
            parts = [self.fft_channels(segs[a:a + most], [(*c[:5], c[5][a:a + most]) for c in channels])
                     for a in range(0, rows, most)]
            return [np.concatenate(p) for p in zip(*parts)]
        with self.lock:
            x = self.upload("fft_x0", segs)
            most_m = max(len(c[0]) for c in channels)
            for name in ("fft_y0", "fft_y1"):
                self.buffer(name, 8*most_m*rows)
            steps, X = self._transform(x, n, rows, 1.0, "x")
            # (every channel in one submission and one read: a wait each would cost more than the transforms)
            z = self.buffer("fft_z", 8*rows*sum(c[3] for c in channels))
            at = 0
            for i, (bins, mask, first, keep, ramp, turn) in enumerate(channels):
                m = len(bins)
                key = (bins.tobytes(), mask.tobytes())
                bb = self.constant(("fft_bins", key), lambda: bins.astype(np.uint32))
                mb = self.constant(("fft_mask", key), lambda: (mask/m).astype(np.float32))
                y0 = self.buffer("fft_y0", 8*m*rows)
                u = self.uniform(n, rows, 0, 0, m, first, keep, 1.0, at)
                steps.append(self.step("fft", "gather", {0: u, 1: X, 2: y0, 4: bb, 5: mb}, self._groups(m*rows)))
                more, Y = self._transform(y0, m, rows, -1.0, "y")
                r = self.upload(f"fft_ramp{i}", np.asarray(ramp, np.complex64))
                t = self.upload(f"fft_turn{i}", np.asarray(turn, np.complex64))
                steps += more + [self.step("fft", "crop", {0: u, 1: Y, 2: z, 6: r, 7: t}, self._groups(keep*rows))]
                at += keep*rows
            self.run(steps)
            y = self.read(z, np.complex64, at)
        ends = np.cumsum([c[3]*rows for c in channels])
        return [part.reshape(rows, c[3]) for part, c in zip(np.split(y, ends[:-1]), channels)]
