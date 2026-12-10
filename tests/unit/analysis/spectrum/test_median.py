import numpy as np
import pytest

from rpps.analysis.spectrum.boxes.read import _median


@pytest.mark.parametrize("n", [1, 2, 4, 5, 16, 17])
def test_median_rows_match_numpy(n):
    x = np.random.default_rng(n).gamma(3.0, size=(50, n))
    assert np.array_equal(_median(x), np.median(x, axis=1))
