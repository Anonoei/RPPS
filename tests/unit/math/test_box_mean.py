import numpy as np
import pytest

from rpps.math.rolling import box_mean


@pytest.mark.parametrize("k", [1, 2, 3, 4, 7, 31])
def test_the_mean_of_the_points_there_are(k):
    v = np.random.default_rng(k).random(50)
    want = [v[max(0, i - k//2):i - k//2 + k].mean() for i in range(len(v))]
    assert np.allclose(box_mean(v, k), want)

@pytest.mark.parametrize("k", [3, 7, 31])
def test_zeros_past_the_ends_is_a_convolution(k):
    v = np.random.default_rng(k).random(50)
    assert np.allclose(box_mean(v, k, zeros=True), np.convolve(v, np.ones(k)/k, "same"))

def test_along_an_axis():
    Z = np.random.default_rng(0).random((4, 30)).astype(np.float32)
    y = box_mean(Z, 3, axis=1, dtype=np.float32)
    assert np.allclose(y[2], box_mean(Z[2], 3), rtol=1e-5)
    assert np.array_equal(box_mean(Z.T, 3, axis=0, dtype=np.float32), y.T)
