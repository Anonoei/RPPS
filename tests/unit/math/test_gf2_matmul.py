"""gf2.matmul is the integer product mod 2, computed as floats"""
import numpy as np
import pytest

from rpps.math import gf2


@pytest.mark.parametrize("shape", [((5, 7), (7, 3)), ((1, 200), (200, 64)), ((4, 9, 6), (6, 2)), ((0, 5), (5, 3)), ((3, 0), (0, 4))])
@pytest.mark.parametrize("dtype", [np.uint8, bool, np.int64])
def test_matches_the_integer_product(rng, shape, dtype):
    a = rng.integers(0, 2, shape[0]).astype(dtype)
    b = rng.integers(0, 2, shape[1]).astype(dtype)
    want = (a.astype(np.int64) @ b.astype(np.int64)) % 2
    got = gf2.matmul(a, b)
    assert got.dtype == np.uint8 and np.array_equal(got, want)


def test_a_long_inner_sum_is_exact(rng):
    a = np.ones((2, 40000), dtype=np.uint8)
    b = np.ones((40000, 1), dtype=np.uint8)
    assert np.array_equal(gf2.matmul(a, b), [[0], [0]])
    assert np.array_equal(gf2.matmul(a[:, :39999], b[:39999]), [[1], [1]])
