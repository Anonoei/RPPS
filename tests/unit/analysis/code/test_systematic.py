"""A long systematic code is solved from clean words at a known length, past what the sparse-check search finds"""
import numpy as np
import pytest

from rpps.analysis.code.block import linear


def _words(n, k, W):
    rng = np.random.default_rng(5)
    A = (rng.random((k, n - k)) < 8/k).astype(np.int32)
    u = rng.integers(0, 2, (W, k))
    p = np.cumsum((u @ A) % 2, axis=1) % 2 # (an accumulator, as an IRA code's)
    return np.concatenate([u, p], axis=1).astype(np.uint8)


@pytest.mark.parametrize("k", [256, 400])
def test_systematic(k):
    n = 480
    words = _words(n, k, 1400)
    (h, g), = linear.solve_block(words.ravel(), n=n, offset=0)
    assert (h.params["n"], h.params["k"]) == (n, k)
    assert "systematic" in str(h) or h.params["kind"] == "ldpc"
    assert g is not None


def test_random_bits_are_no_code():
    b = np.random.default_rng(6).integers(0, 2, 480*1400).astype(np.uint8)
    assert linear.solve_block(b, n=480, offset=0) == []
