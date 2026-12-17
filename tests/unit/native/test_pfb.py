"""The filter bank's kernels against their references (rpps.signal.pfbank)"""
import numpy as np
import pytest

from rpps import _accel
from rpps.signal.pfbank import _fold, _overlap


def noise(*shape, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) + 1j*rng.standard_normal(shape)).astype(np.complex64)

@pytest.mark.parametrize("M, taps, rows", [(4, 3, 5), (16, 8, 1), (256, 8, 70), (2048, 4, 9)])
def test_fold(M, taps, rows):
    h = np.random.default_rng(1).standard_normal(M*taps).astype(np.float32)
    x = noise((rows - 1)*(M//2) + M*taps)
    np.testing.assert_allclose(_accel.native.pfb_fold(x, h, M, M//2, rows), _fold(x, h, M, M//2, rows), atol=1e-4)

@pytest.mark.parametrize("N, taps, blocks, first", [(4, 8, 11, 0), (4, 8, 11, 7), (16, 3, 1, -5), (512, 8, 20, 3)])
def test_overlap(N, taps, blocks, first):
    h = np.random.default_rng(2).standard_normal(taps*N).astype(np.float32)
    v = noise(blocks + 2*taps - 1, N)
    np.testing.assert_allclose(_accel.native.pfb_overlap(v, h, first, blocks), _overlap(v, h, first, blocks), atol=1e-4)

def test_windows_outside_the_signal_are_refused():
    with pytest.raises(ValueError):
        _accel.native.pfb_fold(noise(100), np.ones(64, np.float32), 16, 8, 100)
    with pytest.raises(ValueError):
        _accel.native.pfb_overlap(noise(4, 8), np.ones(64, np.float32), 0, 2)
