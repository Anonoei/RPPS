"""Multilevel coding with multistage decoding (symbol.Multilevel)"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError, StreamError

def mlc(iterations=0, **kw):
    """8PSK, natural (set partitioning) labels: a Hamming, a longer and an unequal-protection code, level by level"""
    c = rp.symbol.PSK(8, offset=0, mapping=list(range(8)))
    uep = rp.code.init("u", {"base": "block", "type": "uep", "constraint": 3, "generator": ["0o7", "0o5"],
                             "patterns": {"half": [[1], [1]], "two_thirds": [[1, 1], [1, 0]]},
                             "parts": [{"coded": 24, "puncture": "half"}, {"coded": 60, "puncture": "two_thirds"}]})
    levels = [{"bits": [2], "code": uep, "interleave": rp.code.init("p", {
                   "base": "interleave", "type": "block", "perm": {"kind": "congruential", "n": 84, "a": 5}})},
              {"bits": [1], "code": "block/hamming/7_4"},
              {"bits": [0], "code": "block/hamming/7_4"}]
    return rp.symbol.Multilevel(c, 84, levels, iterations, **kw)

def message(m, frames, seed=0):
    return np.random.default_rng(seed).integers(0, 2, frames*m.data_bits).astype(bool)

def noisy(x, sigma, seed=1):
    rng = np.random.default_rng(seed)
    return (x + sigma*(rng.normal(size=len(x)) + 1j*rng.normal(size=len(x)))).astype(np.complex64)

@pytest.mark.parametrize("iterations", [0, 2])
def test_round_trip_and_data_order(iterations):
    m = mlc(iterations)
    bits = message(m, 3)
    tx = rp.Data(bits) * m
    assert tx.REP == rp.base.types.Rep.SYMBOLS and len(tx) == 3*84
    rx = rp.Data(noisy(tx.data, 0.02), sps=1) / m
    assert rx.REP == rp.base.types.Rep.DATA and np.array_equal(rx.data, bits) and rx.failed is None
    # Part by part across the levels: the first level's protected part, the other levels, then its other part
    uep, h = m.levels[0], m.levels[1]
    assert uep.parts == [12, 38] and h.k == 4
    assert m._where[0][:12].tolist() == list(range(12)) and m._where[1][:4].tolist() == [12, 13, 14, 15]
    assert m._where[0][12] == 12 + h.words*4*2

@pytest.mark.parametrize("sizes", [[500], [0, 1, 99, 0, 150, 250], [13]*38 + [6]])
def test_both_directions_do_not_depend_on_the_cuts(sizes):
    m = mlc()
    bits = message(m, 4)[:500]
    whole = (rp.Data(bits, flush=True) * m).data
    ctx, out, at = {}, [], 0
    for k, n in enumerate(sizes):
        d = rp.Data(bits[at:at + n], ctx=ctx, flush=k == len(sizes) - 1) * m
        ctx, at = d.ctx, at + n
        out.append(d.data)
    assert np.array_equal(np.concatenate(out), whole)
    y = noisy(whole, 0.25)
    w = np.random.default_rng(2).exponential(1.0, len(y)).astype(np.float32)
    def rx(sizes):
        ctx, out, at, stream = {}, [], 0, None
        for k, n in enumerate(sizes):
            d = rp.Data(y[at:at + n], sps=1, ctx=ctx, stream=stream, flush=k == len(sizes) - 1)
            stream, d.weights = d.stream, w[at:at + n]
            d = d / mlc_rx
            ctx, at = d.ctx, at + n
            out.append(d.data)
        return np.concatenate(out)
    mlc_rx = mlc(1)
    cut = [s*len(y)//500 for s in sizes]
    cut[-1] += len(y) - sum(cut)
    assert np.array_equal(rx(cut), rx([len(y)]))

def errors(m, sigma, frames=60, weights=False):
    bits = message(m, frames)
    tx = (rp.Data(bits) * m).data
    rng = np.random.default_rng(7)
    h = np.sqrt(rng.exponential(1.0, len(tx))) if weights is not None else np.ones(len(tx))
    y = noisy(tx*h, sigma) / np.maximum(h, 1e-6)
    d = rp.Data(y.astype(np.complex64), sps=1)
    if weights:
        d.weights = (h*h).astype(np.float32)
    return int(np.count_nonzero((d / m).data != bits))

def test_iterations_and_weights_help():
    assert errors(mlc(3), 0.2, weights=None) < errors(mlc(0), 0.2, weights=None)
    assert errors(mlc(0), 0.2, weights=True) < 0.7*errors(mlc(0), 0.2, weights=False)

def test_a_levels_decision_restricts_the_next_ones_points():
    """The LLRs of a level, given the levels before, are those of the points that agree with their decisions"""
    from rpps.math import demap
    m = mlc()
    c = m.constellation
    lab = c.labels().astype(bool)
    y = noisy(c.points[np.random.default_rng(3).integers(0, 8, 84)], 0.2).astype(np.complex128)[None]
    decided = np.random.default_rng(4).integers(0, 2, (1, 84, 3)).astype(bool)
    got = m._llrs(y, None, np.array([0.08]), c.points, lab, [1], [2], decided, False)
    for k in (0, 5, 40):
        sub = lab[:, 2] == decided[0, k, 2]
        p = np.exp(-np.abs(y[0, k] - c.points[sub])**2/0.08)
        want = np.log(p[~lab[sub, 1]].sum()) - np.log(p[lab[sub, 1]].sum())
        assert got[0, k, 0] == pytest.approx(want, rel=1e-5, abs=1e-5)

def test_definitions_that_do_not_fit_are_refused():
    c = rp.symbol.PSK(8)
    h = "block/hamming/7_4"
    for cells, levels in ((84, [{"bits": [0, 1], "code": h}]), (80, [{"bits": [0, 1, 2], "code": h}]),
                          (84, [{"bits": [0, 1, 2], "code": "conv/k7_171_133"}]),
                          (84, [{"bits": [0, 1, 2], "code": h, "interleaver": None}])):
        with pytest.raises(ConfigError):
            rp.symbol.Multilevel(c, cells, levels)

def test_contracts():
    m = mlc()
    with pytest.raises(StreamError):
        rp.Data(np.zeros(84, np.complex64), sps=1) * m
    with pytest.raises(StreamError):
        rp.Data(np.zeros(84, bool)) / m
    assert (rp.Data(np.zeros(m.data_bits, bool)) * rp.code.scram.load("drm_energy") * m).REP == rp.base.types.Rep.SYMBOLS
