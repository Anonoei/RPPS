"""The convolutions of a stream with every generator are one product over the windows, as the tap-by-tap sums they replaced"""
import numpy as np
import pytest

from rpps.analysis.code.conv import mother


def convolve_loop(c, polys, K):
    n = len(c)
    out = np.zeros((len(polys), n - K + 1), dtype=np.uint8)
    for k in range(K):
        shifted = c[K - 1 - k:n - k]
        for i, g in enumerate(polys):
            if g[k]:
                out[i] ^= shifted
    return out


def sum_loop(r, polys, K):
    n = len(r)
    out = np.zeros((len(polys), n - K + 1), dtype=np.float64)
    for k in range(K):
        shifted = r[K - 1 - k:n - k]
        for i, g in enumerate(polys):
            if g[k]:
                out[i] += shifted
    return out


@pytest.mark.parametrize("K,n", [(3, 3), (3, 10), (7, 5000), (9, 64)])
@pytest.mark.parametrize("P", [1, 2, 5])
def test_the_products_match_the_loops(rng, K, n, P):
    polys = [rng.integers(0, 2, K).tolist() for _ in range(P)]
    c = rng.integers(0, 2, n).astype(np.uint8)
    r = rng.standard_normal(n)
    got = mother._convolve_all(c, polys, K)
    assert got.dtype == np.uint8 and np.array_equal(got, convolve_loop(c, polys, K))
    assert np.allclose(mother._sum_all(r, polys, K), sum_loop(r, polys, K), rtol=0, atol=1e-9)
