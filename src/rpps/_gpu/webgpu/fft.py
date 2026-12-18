"""FFTs of rows on the device (fft.wgsl), in float32: a step of other operations (carrier acquisition, loops.py)"""
from typing import TYPE_CHECKING, Any

import numpy as np


class FFT:
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    def fft_rows(self, x, inverse=False):
        """The FFT (or inverse, divided by n) of each row of complex64 x (rows, n), n a power of 2: np.fft's values in
        float32. None where the device can't hold it"""
        rows, n = x.shape
        if 8*rows*n > self.max_binding or n < 2 or n & (n - 1):
            return None
        def run():
            steps, out = self.transform(self.upload("fft_rows_in", x), n, rows, -1.0 if inverse else 1.0, "rows")
            return self.run(steps, reads=[(out, np.complex64, n*rows)])[0].reshape(rows, n)
        y = self.on_own_thread(run)
        if inverse:
            y *= np.float32(1.0/n)
        return y

    def _twiddles(self, n):
        return self.constant(("twiddle", n), lambda: np.exp(-2j*np.pi*np.arange(n)/n).astype(np.complex64))

    def transform(self, first, n, rows, sign, name, cache=None):
        """Stages of the FFT of `rows` rows of `n` in the buffer `first`: (steps, the buffer holding the result)"""
        a, b = first, self.buffer(f"fft_{name}1", 8*n*rows)
        tw = self._twiddles(n)
        steps, span = [], 1
        while span < n:
            radix = 4 if span*4 <= n else 2
            u = self.uniform(n, rows, span, n//(radix*span), 0, 0, 0, float(sign), 0)
            steps.append(self.step("fft", "stage4" if radix == 4 else "stage", {0: u, 1: a, 2: b, 3: tw},
                                   self.groups(n//radix*rows), cache))
            a, b = b, a
            span *= radix
        return steps, a
