"""The GPU backend's fft_rows gives np.fft's values, in float32"""
import numpy as np
import pytest

from rpps import _accel


@pytest.mark.parametrize("n,rows", [(2, 3), (64, 100), (1024, 7), (1 << 16, 4)])
def test_rows_of_transforms_match_numpy(n, rows):
    gpu = _accel.gpu()
    if gpu is None:
        pytest.skip("no GPU")
    rng = np.random.default_rng(n)
    x = (rng.standard_normal((rows, n)) + 1j*rng.standard_normal((rows, n))).astype(np.complex64)
    for inverse, want in ((False, np.fft.fft(x, axis=-1)), (True, np.fft.ifft(x, axis=-1))):
        got = gpu.fft_rows(x, inverse=inverse)
        np.testing.assert_allclose(got, want, atol=2e-6*np.abs(want).max())
    assert n < 4 or gpu.fft_rows(x[:, :-1]) is None # (not a power of 2)

def test_prewarm_compiles_every_kernel():
    from rpps import _accel
    from rpps._gpu.webgpu.core import kernels
    gpu = _accel.gpu()
    if gpu is None:
        pytest.skip("no GPU")
    assert len(kernels()) > 80
    gpu.prewarm().join()
    assert all(k in gpu._pipelines for k in kernels())
