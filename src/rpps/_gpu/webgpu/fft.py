"""FFTBank's operation (fft.wgsl; the caller: rpps.signal.fftbank): the forward FFT of every hop once, then each channel's
bins and the inverse FFT from them (channels of one size together), in float32"""
import numpy as np

from .core import operation


class FFT:
    def _groups(self, items):
        """Dispatch (x, y) for `items` invocations of 256-wide groups"""
        g = (items + 255)//256
        x = min(g, self.max_groups)
        return (x, (g + x - 1)//x)

    def _twiddles(self, n):
        return self.constant(("twiddle", n), lambda: np.exp(-2j*np.pi*np.arange(n)/n).astype(np.complex64))

    def _transform(self, first, n, rows, sign, name):
        """Stages of the FFT of `rows` rows of `n` in the buffer `first`: (steps, the buffer holding the result)"""
        a, b = first, self.buffer(f"fft_{name}1", 8*n*rows)
        tw = self._twiddles(n)
        steps, span = [], 1
        while span < n:
            radix = 4 if span*4 <= n else 2
            u = self.uniform(n, rows, span, n//(radix*span), 0, 0, 0, float(sign), 0)
            steps.append(self.step("fft", "stage4" if radix == 4 else "stage", {0: u, 1: a, 2: b, 3: tw},
                                   self._groups(n//radix*rows)))
            a, b = b, a
            span *= radix
        return steps, a

    @operation
    def fft_channels(self, segs, channels):
        """The channels of hops `segs` (rows, n): channels is [(bins (m,), mask (m,) real, first, keep, ramp (keep,),
        turn (rows,))]; each gives (rows, keep): the inverse FFT of the hop's `bins` under `mask` (with numpy's 1/m),
        its samples [first, first + keep) turned by ramp x turn"""
        segs = np.ascontiguousarray(segs, dtype=np.complex64)
        rows, n = segs.shape
        kept = sum(c[3] for c in channels)
        # (a row of each buffer: a hop, every channel's bins, every channel's output)
        widest = max(n, kept, sum(len(c[0]) for c in channels))
        most = max(1, self.max_binding//(8*widest))
        if rows > most:
            parts = [self.fft_channels(segs[a:a + most], [(*c[:5], c[5][a:a + most]) for c in channels])
                     for a in range(0, rows, most)]
            return [np.concatenate(p) for p in zip(*parts)]
        sizes = {} # {m: the channels of that many bins}
        for i, c in enumerate(channels):
            sizes.setdefault(len(c[0]), []).append(i)
        offset = np.cumsum([0] + [c[3]*rows for c in channels]).tolist() # each channel's place in the output
        x = self.upload("fft_x0", segs)
        steps, X = self._transform(x, n, rows, 1.0, "x")
        # (every channel in one submission and one read: a wait each would cost more than the transforms)
        z = self.buffer("fft_z", 8*offset[-1])
        for j, (m, which) in enumerate(sizes.items()):
            y0 = self.buffer(f"fft_y{j}_0", 8*m*rows*len(which))
            for k, i in enumerate(which):
                bins, mask = channels[i][:2]
                key = (bins.tobytes(), mask.tobytes())
                bb = self.constant(("fft_bins", key), lambda: bins.astype(np.uint32))
                mb = self.constant(("fft_mask", key), lambda: (mask/m).astype(np.float32))
                u = self.uniform(n, rows, 0, 0, m, 0, 0, 1.0, k*m*rows)
                steps.append(self.step("fft", "gather", {0: u, 1: X, 2: y0, 4: bb, 5: mb}, self._groups(m*rows)))
            more, Y = self._transform(y0, m, rows*len(which), -1.0, f"y{j}_")
            steps += more
            for k, i in enumerate(which):
                _, _, first, keep, ramp, turn = channels[i]
                ramp = np.ascontiguousarray(ramp, np.complex64) # (a channel's own, the same every call)
                r = self.constant(("fft_ramp", ramp.tobytes()), lambda: ramp)
                t = self.upload(f"fft_turn{i}", np.asarray(turn, np.complex64))
                u = self.uniform(n, rows, 0, k*m*rows, m, first, keep, 1.0, offset[i])
                steps.append(self.step("fft", "crop", {0: u, 1: Y, 2: z, 6: r, 7: t}, self._groups(keep*rows)))
        y, = self.run(steps, reads=[(z, np.complex64, offset[-1])])
        return [y[a:b].reshape(rows, c[3]) for a, b, c in zip(offset[:-1], offset[1:], channels)]
