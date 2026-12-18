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


@pytest.mark.parametrize("W, wrap, threads", [(4, 0, 1), (11, 0, 1), (16, 24, 2), (9, 7, 1)])
def test_siso_lanes_match_one_word_at_a_time(monkeypatch, W, wrap, threads):
    """Max-log on a binary regular trellis, four words side by side in vector lanes, the rest one by one"""
    from rpps import _accel
    rng = np.random.default_rng(W)
    S, T = 8, 120
    nxt = np.array([[(s*2 + u) % S for u in range(2)] for s in range(S)], np.int32)[None]
    label = rng.integers(0, 4, (1, S, 2)).astype(np.int32)
    pred = np.zeros((1, S, 2), np.int32)
    pred_in = np.zeros((1, S, 2), np.int32)
    count = [0]*S
    for s in range(S):
        for u in range(2):
            d = nxt[0, s, u]
            pred[0, d, count[d]], pred_in[0, d, count[d]] = s, u
            count[d] += 1
    tab = rng.choice([-1.0, 1.0], (4, 2))
    x = rng.standard_normal((W, T, 2))*3
    x[0] = np.round(x[0])
    alpha = np.full((W, S), -np.inf)
    alpha[:, 0] = 0
    beta = np.zeros((W, S))
    run = lambda: _accel.native.siso(x, tab, 1, 0.5, nxt, label, 4, pred, pred_in, np.zeros(0), alpha, beta, wrap, True,
                                     False, threads)
    monkeypatch.setenv("RPPS_NO_LANES", "1")
    want = run()
    monkeypatch.delenv("RPPS_NO_LANES")
    assert all(np.array_equal(a, b) for a, b in zip(want, run()))
