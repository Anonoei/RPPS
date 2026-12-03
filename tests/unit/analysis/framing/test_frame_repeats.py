"""frames.find on streams that repeat, are empty or silent"""
import warnings

import numpy as np
import pytest

from rpps.analysis.framing import frames


def _qpsk(rng, n):
    return np.exp(1j*(np.pi/2*rng.integers(0, 4, n) + np.pi/4))


@pytest.mark.parametrize("fixed", [1.0, 0.75])
def test_a_repeating_stream_gives_no_shorter_frame(fixed):
    # A frame of 1482 symbols sent again and again (or most of it): the lags a third as long are coherent by repetition
    rng = np.random.default_rng(1)
    uw, same = _qpsk(rng, 9), _qpsk(rng, 1473)
    keep = rng.random(1473) < fixed
    y = np.concatenate([np.concatenate((uw, np.where(keep, same, _qpsk(rng, 1473)))) for _ in range(19)])
    y = y + 0.126*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))
    found = frames.find(y, "qpsk")
    assert found is None or found.period % 1482 == 0


@pytest.mark.parametrize("y", [np.zeros(0, complex), np.zeros(4096, complex)])
def test_no_symbols_and_silence_have_no_frames_and_warn_of_nothing(y):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert frames.find(y, "qpsk") is None
