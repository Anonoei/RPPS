"""`correlate_bank`: each template as `correlate` gives it alone"""
import numpy as np
import pytest

from rpps.signal.filters import correlate, correlate_bank

@pytest.mark.parametrize("nx, nh", [(100, 8), (5000, 64), (20001, 256), (300, 256)])
def test_each_as_alone(nx, nh):
    rng = np.random.default_rng(0)
    noise = lambda *shape: rng.standard_normal(shape) + 1j*rng.standard_normal(shape)
    x, t = noise(nx), noise(3, nh)
    got = list(correlate_bank(x, t))
    assert len(got) == 3
    for row, c in zip(t, got):
        assert c.dtype == np.complex64
        np.testing.assert_allclose(c, correlate(x, row), rtol=0, atol=1e-4*np.sqrt(2*nh))
