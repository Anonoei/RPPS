import numpy as np
import pytest

from rpps.math.fft import autocorrelation


@pytest.mark.parametrize("n, lags", [(5003, 1), (5003, 1250), (5003, 5003), (64, 200), (0, 5), (10, 0)])
def test_as_the_direct_sum(rng, n, lags):
    x = rng.standard_normal(n)
    direct = [np.dot(x[:n - k], x[k:]) for k in range(min(lags, n))]
    assert autocorrelation(x, lags) == pytest.approx(np.array(direct), abs=1e-8)
