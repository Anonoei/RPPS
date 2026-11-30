"""Cell operators (symbol.Interleave, symbol.QDelay) and the reliability weights that travel with symbols"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import StreamError

def cells(n, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=n) + 1j*rng.normal(size=n)).astype(np.complex64)

def through(op, x, w, sizes, encode):
    """x (and its weights) through the operator in pieces: (symbols, weights or None)"""
    ctx, out, ws, at = {}, [], [], 0
    stream = None
    for k, n in enumerate(sizes):
        d = rp.Data(x[at:at + n], sps=1, ctx=ctx, stream=stream, flush=k == len(sizes) - 1)
        stream = d.stream
        d.weights = None if w is None else w[at:at + n]
        d = d * op if encode else d / op
        ctx = d.ctx
        out.append(d.data)
        if len(d):
            ws.append(d.weights)
        at += n
    got = None if not ws or ws[0] is None else np.concatenate(ws)
    return np.concatenate(out), got

OPS = [lambda: rp.symbol.QDelay(40), lambda: rp.symbol.QDelay(25, 3),
       lambda: rp.symbol.Interleave("block/dvbt2_time", ncells=100, blocks=2),
       lambda: rp.symbol.Interleave("forney/drm_cell_long", n=20), lambda: rp.symbol.Take(10, 3, 4, 5),
       lambda: rp.symbol.Interleave(rp.code.init("s", {"base": "interleave", "type": "block", "perm": [2, 0, 3, 1, 4],
                                                       "shift": [0, 3, 1]}))]

@pytest.mark.parametrize("make", OPS)
@pytest.mark.parametrize("dims", [None, (), (2,)])
@pytest.mark.parametrize("encode", [True, False])
def test_the_output_does_not_depend_on_the_cuts(make, dims, encode):
    x = cells(1000)
    w = None if dims is None else np.random.default_rng(1).exponential(1.0, (1000, *dims)).astype(np.float32)
    ref, rw = through(make(), x, w, [1000], encode)
    for sizes in ([0, 1, 3, 0, 96, 400, 500], [7]*142 + [6]):
        got, gw = through(make(), x, w, sizes, encode)
        assert np.array_equal(got, ref)
        assert (gw is None) == (rw is None)
        if rw is not None:
            np.testing.assert_array_equal(gw, rw)

def test_qdelay_is_the_cyclic_delay_of_q():
    x = cells(12)
    y = (rp.Data(x, sps=1) * rp.symbol.QDelay(6)).data
    for b in (0, 6):
        for q in range(6):
            assert y[b + q] == x[b + q].real + 1j*x[b + (q - 1) % 6].imag
    d = rp.Data(y, sps=1)
    d.weights = np.arange(1, 13, dtype=np.float32)
    back = d / rp.symbol.QDelay(6)
    assert np.array_equal(back.data, x)
    assert back.weights[:6, 0].tolist() == [1, 2, 3, 4, 5, 6] and back.weights[:6, 1].tolist() == [2, 3, 4, 5, 6, 1]

@pytest.mark.parametrize("make", OPS[:3] + OPS[4:])
def test_decoding_undoes_encoding_and_weights_follow_their_symbols(make):
    x = cells(1000, 2)
    sent, _ = through(make(), x, None, [1000], True)
    back, _ = through(make(), sent, None, [333, 667], False)
    np.testing.assert_array_equal(back, x[:len(back)])
    mark = (np.abs(sent.real) + 1).astype(np.float32)
    _, w = through(make(), sent, mark, [1000], False)
    if w.ndim == 1: # (an interleaver: each weight beside the symbol it came with)
        np.testing.assert_array_equal(w, through(make(), mark.astype(np.complex64), None, [1000], False)[0].real)

def test_a_convolutional_cell_interleaver_erases_its_start_up_in_the_weights():
    n, d = 20, 5
    perm, delay = rp.symbol.Interleave("block/drm_cell", n=n), rp.symbol.Interleave("forney/drm_cell_long", n=n)
    x = cells(n*30, 3)
    sent = rp.Data(x, sps=1) * perm * delay
    p = perm.impl.src # y[n][i] = z[n - i mod D][p(i)] (ES 201 980 7.6)
    for m in (7, 20):
        for i in range(n):
            assert sent.data[m*n + i] == x[(m - i % d)*n + p[i]]
    r = rp.Data(sent.data, sps=1)
    r.weights = np.ones(len(r), dtype=np.float32)
    back = r / delay / perm
    late = (d - 1)*n
    assert np.array_equal(back.data[late:], x[:-late])
    assert back.weights[late:].all() and (back.weights[:late] == 0).sum() == n*(d - 1)//2

def test_weights_that_start_late_stay_beside_their_symbols():
    op = rp.symbol.Interleave("forney/drm_cell_long", n=10)
    a = rp.Data(cells(100), sps=1)
    out = a / op
    assert out.weights is None
    b = rp.Data(cells(100, 1), sps=1, ctx=out.ctx, stream=a.stream)
    b.weights = np.full(100, 2.0, np.float32)
    w = (b / op).weights
    assert set(np.unique(w)) == {1.0, 2.0} # What waited in the delay lines came without any: 1

def test_a_frame_start_drops_a_cut_block():
    op = rp.symbol.QDelay(8)
    a = rp.Data(cells(11), sps=1)
    out = a / op
    op.mark_frame()
    x = cells(8, 4)
    got = rp.Data(x, sps=1, ctx=out.ctx, stream=a.stream) / op
    assert np.array_equal(got.data, (rp.Data(x, sps=1) / rp.symbol.QDelay(8)).data)

def test_contracts():
    for make in OPS:
        with pytest.raises(StreamError):
            rp.Data(np.zeros(100, bool)) * make()
        with pytest.raises(StreamError):
            rp.Data(np.zeros(100, np.complex64)) / make() # samples

def test_carriers_take_their_data_carriers_weights():
    c = rp.symbol.Carriers({"n_fft": 64, "cp": 16, "carriers": {"from": -26, "to": 26},
                            "cells": [{"role": "pilot", "carriers": [-21, -7, 7, 21], "value": 1}]})
    grid = rp.Data(cells(64*3), sps=1)
    grid.weights = np.arange(192, dtype=np.float32)
    out = grid / c
    bins = c.map.bins[c.map.symbol(0).data]
    assert np.array_equal(out.weights, np.arange(192, dtype=np.float32).reshape(3, 64)[:, bins].reshape(-1))

def test_a_stage_hands_weights_on_only_when_it_says_so():
    class Known(rp.Stage):
        WEIGHTS = True
        def step(self, x, st, meta):
            meta.weights = np.abs(x).astype(np.float32)
            return x
    class Keeps(rp.Stage):
        WEIGHTS = True
        def step(self, x, st, meta):
            return x
    class Plain(rp.Stage):
        def step(self, x, st, meta):
            return x
    d = rp.Data(cells(50), sps=1) + Known()
    assert np.array_equal(d.weights, np.abs(d.data))
    assert np.array_equal((d + Keeps()).weights, d.weights)
    assert (d + Plain()).weights is None
    llr = d / rp.symbol.load("QPSK")
    assert llr.weights is None
    np.testing.assert_allclose(llr.data, rp.symbol.load("QPSK").llr(d.data, weights=d.weights))
    class Short(Keeps):
        def step(self, x, st, meta):
            return x[:-1]
    with pytest.raises(StreamError):
        d + Short()

def test_a_profile_runner_keeps_weights_through_its_cuts():
    from rpps.profile.runner import Runner
    d = rp.Data(cells(20), sps=1)
    d.weights = np.arange(20, dtype=np.float32)
    a, b = Runner._slice(d, 0, 7, {}, False), Runner._slice(d, 7, 20, {}, False)
    assert np.array_equal(Runner._join([a, b]).weights, d.weights)
    b.weights = np.stack((b.weights, b.weights), axis=1)
    a.weights = None
    j = Runner._join([a, b]).weights
    assert j.shape == (20, 2) and (j[:7] == 1).all() and np.array_equal(j[7:], b.weights)

def test_a_profile_names_them_as_class_steps():
    from rpps.profile.steps import REGISTRY, context
    spec = {"symbol": "class", "class": "rpps.symbol.QDelay", "args": {"length": 8}}
    rx, tx, gives = REGISTRY["symbol"]["class"]("class", spec, rp.base.types.Rep.SYMBOLS, context())
    assert isinstance(rx[0][1], rp.symbol.QDelay) and gives == rp.base.types.Rep.SYMBOLS

def test_a_parallel_region_refuses_weights():
    from rpps.parallel.runner import ParallelRunner
    d = rp.Data(cells(8), sps=1)
    d.weights = np.ones(8, np.float32)
    with pytest.raises(StreamError):
        ParallelRunner._finish(None, d)

def test_take_keeps_some_units_of_every_block_and_puts_them_back():
    x = cells(60)
    d = rp.Data(x, sps=1, flush=True)
    d.weights = np.arange(60, dtype=np.float32)
    got = d / rp.symbol.Take(5, first=1, count=2, unit=6)
    at = np.r_[6:18, 36:48]
    assert np.array_equal(got.data, x[at]) and np.array_equal(got.weights, at.astype(np.float32))
    back = (rp.Data(got.data, sps=1, flush=True) * rp.symbol.Take(5, first=1, count=2, unit=6)).data
    assert np.array_equal(back[at], x[at]) and not np.delete(back, at).any()
    op = rp.symbol.Take(5, first=1, count=2, unit=6)
    op.control(first=3, count=1)
    assert np.array_equal((rp.Data(x, sps=1, flush=True) / op).data, x[np.r_[18:24, 48:54]])
    for first, count in ((4, 2), (-1, 1), (0, 0)):
        with pytest.raises(rp.errors.ConfigError):
            rp.symbol.Take(5, first=first, count=count)
