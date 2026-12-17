"""rpps.math.fft.zoom: chosen bins of a long transform, the full transform's"""
import numpy as np
import pytest

from rpps.math.fft import zoom


@pytest.mark.parametrize("n,m,count", [(1000, 4000, 37), (4099, 16396, 5), (65537, 262148, 3000), (10, 10, 10), (1, 7, 3)])
def test_zoom_is_the_bins_of_the_full_transform(n, m, count):
    rng = np.random.default_rng(n)
    x = rng.standard_normal(n) + 1j*rng.standard_normal(n)
    full = np.fft.fft(x, m)
    starts = [0, m//3, -count]
    got = zoom(x, m, starts, count)
    for row, k0 in zip(got, starts):
        np.testing.assert_allclose(row, full[(k0 + np.arange(count)) % m], atol=1e-9*np.abs(full).max())
    np.testing.assert_array_equal(zoom(x, m, starts[1], count), got[1])
