"""FFTs of rows on the device (fft.wgsl), in float32: a step of other operations (carrier acquisition, loops.py)"""
import numpy as np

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
