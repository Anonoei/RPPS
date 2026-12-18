"""The demapper over rows of differing counts on a GPU, against rpps.math.demap.llr_rows on each row"""
import numpy as np
import pytest

import rpps as rp
from rpps.math import demap, settings
from support.gpu import GPU, needs_gpu


@needs_gpu
@pytest.mark.parametrize("name", ("psk/qpsk", "psk/8psk", "qam/16qam"))
@pytest.mark.parametrize("maxlog", (False, True))
def test_as_the_host(name, maxlog):
    rng, c = np.random.default_rng(len(name)), rp.symbol.load(name)
    points, labels = np.asarray(c.points), c.labels().astype(bool)
    cap, counts = 9000, (9000, 5000, 257, 1, 0) # (over the noise stride, odd lengths, none)
    x = np.zeros((len(counts), cap), np.complex64)
    for r, n in enumerate(counts):
        x[r, :n] = points[rng.integers(0, len(points), n)] + (0.05 + 0.08*r)*(rng.standard_normal(n) + 1j*rng.standard_normal(n))
    got = GPU.demap_rows(GPU.rows_of(x, counts), points, labels, maxlog, em=settings.demap.EM_SYMBOLS).numpy()
    for r, n in enumerate(counts):
        assert len(got[r]) == n*c.bits_per_symbol, r
        if n:
            want = demap.llr_rows(np, x[r:r + 1, :n], points, labels, demap.mask_matrix(labels), maxlog=maxlog, floor=1e-6)[0]
            np.testing.assert_allclose(got[r], want, rtol=2e-4, atol=2e-3, err_msg=str(r))
