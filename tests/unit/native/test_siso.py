"""The forward-backward kernel (rpps._native.siso) against the numpy reference"""
import numpy as np
import pytest

import rpps as rp
from rpps.code.types import Trellis, siso
from support.native import both
from support.trellis import random_trellis

def same(ref, got, atol=1e-9):
    for a, b in zip(ref, got):
        if a is None:
            assert b is None
        else:
            assert a.shape == b.shape
            finite = np.isfinite(a)
            assert np.array_equal(finite, np.isfinite(b)) and np.array_equal(a[~finite], b[~finite])
            assert np.allclose(a[finite], b[finite], rtol=1e-9, atol=atol)

@pytest.mark.parametrize("maxlog", [False, True])
@pytest.mark.parametrize("S, M, P, regular", [(8, 2, 1, True), (16, 2, 1, True), (5, 2, 3, True), (6, 2, 1, False), (8, 4, 1, True),
                                              (16, 4, 2, True), (7, 3, 1, False), (1, 2, 1, True)])
def test_siso(S, M, P, regular, maxlog, rng):
    tr = random_trellis(rng, S, M, P, regular=regular)
    W, T = 5, 4*P*6
    x = rng.normal(0, 2, (W, T, 3))
    table = rng.normal(0, 1, (tr.C, 3))
    prior = rng.normal(0, 1, (W, T, M))
    prior[0, 2, 0] = -np.inf
    start = rng.normal(0, 1, (W, S))
    for kw in (dict(), dict(prior=prior, start=start, end=0), dict(start=0, labels=True), dict(circular=True),
               dict(circular=P, metric="distance", scale=0.7), dict(labels=True, prior=prior, metric="distance")):
        ref, got = both(lambda: siso(tr, x, table, maxlog=maxlog, **kw))
        same(ref, got)
    metrics = rng.normal(0, 2, (W, T, tr.C))
    ref, got = both(lambda: siso(tr, metrics, scale=1.3, maxlog=maxlog))
    same(ref, got)

@pytest.mark.parametrize("maxlog", [False, True])
def test_siso_many_short_words(maxlog, rng):
    """More words than a chunk holds: each on its own, whichever thread takes it"""
    tr = Trellis.feedforward([[1, 0, 1], [1, 1, 1]])
    x = rng.normal(0, 2, (3000, 11, 2))
    ref, got = both(lambda: siso(tr, x, tr.llr_table, start=0, end=0, maxlog=maxlog))
    same(ref, got)

@pytest.mark.parametrize("maxlog", [True, False])
@pytest.mark.parametrize("ref_, params", [("block/turbo/dvbrcs", {"couples": 48}), ("block/turbo/dvbrcs2", {}),
                                          ("block/turbo/ccsds_1_2", {})])
def test_turbo_layouts(ref_, params, maxlog, rng):
    code = rp.code.load(ref_, **params).decoder
    code.maxlog, saved = maxlog, code.maxlog
    W = 2
    llr = rng.normal(0, 1, W*code.den) # (noise: every metric in play)
    x = np.asarray(rp.code.load(ref_, **params).encoder.encode(rng.integers(0, 2, W*code.num).astype(bool)))
    llr = llr*1.2 + 1.4*(1 - 2.0*x)
    iters, code.iters = code.iters, 3
    try:
        ref, got = both(lambda: (code.app(llr),))
    finally:
        code.maxlog, code.iters = saved, iters
    same(ref, got, atol=1e-6)
