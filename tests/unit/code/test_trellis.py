"""The trellis and the soft-in soft-out algorithm on it (rpps.code.types.Trellis, siso)"""
import itertools
import sys

import numpy as np
import pytest

import rpps as rp
from rpps.code.types import Trellis, siso, bit_llrs
from support.signals import bits
from support.trellis import random_trellis, enumerate_paths

@pytest.mark.parametrize("maxlog", [False, True])
@pytest.mark.parametrize("S, M, P, regular, T", [(4, 2, 1, True, 6), (3, 2, 3, False, 6), (4, 4, 1, True, 4), (5, 3, 2, False, 5),
                                                 (8, 4, 1, True, 3)])
def test_siso_matches_enumeration(S, M, P, regular, T, maxlog, rng):
    """Inputs, labels and both state metrics of random trellises, with priors and knowledge of both ends"""
    tr = random_trellis(rng, S, M, P, regular=regular)
    assert tr.regular == regular or not regular
    W = 3
    gamma = rng.normal(0, 2, (W, T, tr.C))
    prior = rng.normal(0, 1, (W, T, M))
    start, end = rng.normal(0, 1, (W, S)), rng.normal(0, 1, (W, S))
    got = siso(tr, gamma, prior=prior, start=start, end=end, labels=True, maxlog=maxlog)
    plain = siso(tr, gamma, prior=prior, start=start, end=end, maxlog=maxlog)
    assert plain.labels is None and np.allclose(plain.inputs, got.inputs)
    for w in range(W):
        want = enumerate_paths(tr, gamma[w], prior[w], start[w], end[w], maxlog)
        for a, b in zip((got.inputs[w], got.labels[w], got.alpha[w], got.beta[w]), want):
            assert np.allclose(a, b, atol=1e-9)

@pytest.mark.parametrize("maxlog", [False, True])
def test_siso_windows_chain(maxlog, rng):
    """A block decoded in two windows that hand each other their state metrics is the block decoded whole"""
    tr = random_trellis(rng, 8, 2)
    x = rng.normal(0, 1.5, (2, 40, tr.C))
    whole = siso(tr, x, start=0, maxlog=maxlog)
    first = siso(tr, x[:, :17], start=0, maxlog=maxlog)
    rest = siso(tr, x[:, 17:], start=first.alpha, maxlog=maxlog)
    first = siso(tr, x[:, :17], start=0, end=rest.beta, maxlog=maxlog)
    assert np.allclose(np.concatenate((first.inputs, rest.inputs), axis=1), whole.inputs, atol=1e-9)
    assert np.allclose(rest.alpha, whole.alpha, atol=1e-9) and np.allclose(first.beta, whole.beta, atol=1e-9)

def test_siso_circular_is_the_middle_of_three_laps(rng):
    tr = random_trellis(rng, 8, 4)
    x = rng.normal(0, 1.5, (2, 30, tr.C))
    laps = siso(tr, np.tile(x, (1, 3, 1)), maxlog=True)
    assert np.allclose(siso(tr, x, circular=True, maxlog=True).inputs, laps.inputs[:, 30:60], atol=1e-9)
    with pytest.raises(ValueError, match="period"):
        siso(random_trellis(rng, 4, 2, P=4, C=4), rng.normal(0, 1, (1, 6, 4)), circular=True)

@pytest.mark.parametrize("maxlog", [False, True])
def test_siso_estimates_a_channel_with_memory(maxlog, rng):
    """MLSE: a trellis of a 3-tap channel over BPSK, its table the noiseless outputs, complex samples and distances"""
    h = np.array([0.8, 0.5 - 0.3j, 0.25j])
    nxt = np.array([[(u << 1) | (s >> 1) for u in (0, 1)] for s in range(4)])
    tr = Trellis(nxt) # every branch its own label s*2 + u
    sym = lambda b: 1.0 - 2.0*b
    table = np.array([h[0]*sym(u) + h[1]*sym(s >> 1) + h[2]*sym(s & 1) for s in range(4) for u in (0, 1)])
    sigma = 0.45
    u = rng.integers(0, 2, 8)
    full = np.concatenate(([0, 0], u))
    y = np.convolve(sym(full), h)[2:len(full)] + sigma*(rng.standard_normal(8) + 1j*rng.standard_normal(8))
    got = siso(tr, y[None, :, None], table, metric="distance", scale=1/(2*sigma**2), start=0, maxlog=maxlog).llr()[0]
    seqs = np.array(list(itertools.product([0, 1], repeat=8)))
    out = np.array([np.convolve(sym(np.concatenate(([0, 0], s))), h)[2:10] for s in seqs])
    score = -(np.abs(y - out)**2).sum(axis=1)/(2*sigma**2)
    comb = np.maximum if maxlog else np.logaddexp
    want = [comb.reduce(score[seqs[:, t] == 0]) - comb.reduce(score[seqs[:, t] == 1]) for t in range(8)]
    assert np.allclose(got, want, atol=1e-9)

def test_siso_labelled_bits(rng):
    """The coded bits' posteriors of a convolutional code from its labels, against its codewords listed"""
    code = rp.code.init("t", {"base": "conv", "generator": [[1, 0, 1], [1, 1, 1]], "constraint": 3, "termination": "zero"},
                        decoder="bcjr")
    tr, K = code.decoder.trellis, 5
    msgs = np.array(list(itertools.product([0, 1], repeat=K)), dtype=bool)
    cws = np.array([code.encoder.encode(m) for m in msgs]).astype(int)
    llr = rng.normal(0, 1.5, cws.shape[1])
    post = siso(tr, llr.reshape(1, -1, 2), tr.llr_table, start=0, end=0, labels=True)
    got = bit_llrs(post.labels[0], tr.bits).reshape(-1)
    score = ((1 - 2*cws)*llr/2).sum(axis=1)
    for j in range(cws.shape[1]):
        if len(np.unique(cws[:, j])) == 2:
            want = np.logaddexp.reduce(score[cws[:, j] == 0]) - np.logaddexp.reduce(score[cws[:, j] == 1])
            assert got[j] == pytest.approx(want, abs=1e-9)

def test_siso_erasures_infinities_and_empty():
    tr = Trellis.feedforward([[1, 0, 1], [1, 1, 1]])
    x = np.zeros((2, 5, 2))
    x[0, 1, 0], x[0, 2, 1], x[1, 3, 0] = np.nan, np.inf, -np.inf
    assert np.isfinite(siso(tr, x, tr.llr_table, start=0).llr()).all()
    for W, T in ((0, 5), (2, 0)):
        p = siso(tr, np.zeros((W, T, 2)), tr.llr_table, start=0)
        assert p.llr().shape == (W, T) and p.alpha.shape == (W, tr.S)

def test_siso_refuses_wrong_shapes():
    tr = Trellis.feedforward([[1, 0, 1], [1, 1, 1]])
    for kw in (dict(x=np.zeros((1, 3, 3))), dict(x=np.zeros((1, 3, 2)), table=np.zeros((3, 2))),
               dict(x=np.zeros((1, 3, 4)), prior=np.zeros((1, 3, 3))), dict(x=np.zeros((1, 3, 4)), start=9),
               dict(x=np.zeros((1, 3, 4)), metric="cosine")):
        with pytest.raises(ValueError):
            siso(tr, **kw)

def test_trellis_predecessors_irregular():
    tr = Trellis([[0, 0], [0, 1], [1, 1]])
    assert not tr.regular
    assert tr.pred_valid[0].sum() == 6 and not tr.pred_valid[0, 2].any()
    got = {(s, u): d for d in range(3) for s, u, v in zip(tr.pred_state[0, d], tr.pred_input[0, d], tr.pred_valid[0, d]) if v}
    assert got == {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 1, (2, 0): 1, (2, 1): 1}

@pytest.mark.parametrize("ref, params, ebn0", [("block/turbo/lte", {"K": 104}, 0.8), ("block/turbo/ccsds_1_3", {}, 0.4),
                                               ("block/turbo/dvbrcs", {"couples": 48}, 1.5)])
@pytest.mark.parametrize("effort", ["balanced", "max"])
def test_turbo_words_together_are_each_word_alone(ref, params, ebn0, effort, rng):
    """A batch (compacted as words settle, at max effort) gives every word what it gives alone"""
    code = rp.code.load(ref, **params)
    k, n = code.encoder.num, code.encoder.den
    W = 3 if k > 1000 else 6
    msg = bits(rng, W*k)
    x = code.encoder.encode(msg)
    sigma = np.sqrt(n/k/(2*10**(ebn0/10)))
    llr = 2*((1 - 2.0*x) + sigma*rng.standard_normal(len(x)))/sigma**2
    with rp.effort(effort):
        app, (out, errors) = code.decoder.app(llr), code.decoder.decode(llr, status=True)
        alone = [(code.decoder.app(w), code.decoder.decode(w, status=True)) for w in llr.reshape(W, n)]
    assert np.allclose(app, np.concatenate([a for a, _ in alone]), atol=1e-9)
    assert np.array_equal(out, np.concatenate([d[0] for _, d in alone]))
    assert np.array_equal(errors, np.concatenate([d[1] for _, d in alone]))

def test_turbo_long_batch_is_split(rng, monkeypatch):
    module = sys.modules["rpps.code.types.turbo"] # (the package's `turbo` is the class)
    code = rp.code.load("block/turbo/lte", K=40).decoder
    llr = rng.normal(0, 2, 5*code.den)
    whole = code.app(llr)
    monkeypatch.setattr(module, "BATCH_STEPS", 100) # one word a call
    assert np.allclose(code.app(llr), whole, atol=1e-9)
    assert len(code.app(llr[:0])) == 0

def test_bcjr_decodes_inverted_outputs(rng):
    code = rp.code.init("inv", {"base": "conv", "generator": [[1, 1, 1], [1, 0, 1]], "constraint": 3, "invert": [0, 1],
                                "termination": "zero"}, decoder="bcjr")
    msg = bits(rng, 200)
    assert np.array_equal(code.decoder.decode(code.encoder.encode(msg)), msg)
