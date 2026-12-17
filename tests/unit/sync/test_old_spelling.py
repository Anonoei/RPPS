"""The stable names spelled "centre" until 0.11 still answer for a release, with a warning"""
import numpy as np
import pytest

import rpps as rp


def test_centres_in():
    with pytest.warns(DeprecationWarning, match="centers_in"):
        old = rp.sync.centres_in(1000, 3.5, 8.0)
    assert np.array_equal(old, rp.sync.centers_in(1000, 3.5, 8.0))


def test_lock_centres():
    lk = rp.sync.Lock.__new__(rp.sync.Lock)
    lk.centers = np.arange(3.0)
    with pytest.warns(DeprecationWarning, match="Lock.centers"):
        assert lk.centres is lk.centers
