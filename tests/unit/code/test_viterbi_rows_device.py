"""A convolutional code's stream over rows on a GPU: the host's Viterbi block by block, however the stream is cut"""
import numpy as np
import pytest

import rpps as rp
from support.gpu import GPU, needs_gpu

CODES = ("conv/k7_171_133/1_2", "conv/k7_171_133/3_4", "conv/k7_171_133/ccsds_1_2", "conv/k3_5_7/1_2", "conv/k9_561_753/1_2")

def _decoder(name):
    return rp.code.load(name).decoder

def _device(dec, rows, cuts, block, overlap):
    """rows (a list of soft values) through the device in pieces of `cuts` values, each row at its own pace"""
    masks = (dec.patterns.astype(np.int64) @ (1 << np.arange(dec.den)))[dec._pat]
    inv = None if dec.invert is None else np.asarray(dec.invert)
    puncture = np.ones((dec.den, 1), bool) if dec.puncture is None else dec.puncture
    v = GPU.viterbi_rows(len(rows), dec.prev, masks, dec.prev_in, puncture, inv, block, overlap, incap=max(cuts))
    at, got, i = [0]*len(rows), [[] for _ in rows], 0
    while True:
        size = cuts[i % len(cuts)]
        take = [rows[r][at[r]:at[r] + max(size - 37*r % max(size, 1), 0)] for r in range(len(rows))]
        at = [a + len(t) for a, t in zip(at, take)]
        i += 1
        last = all(a >= len(r) for a, r in zip(at, rows))
        piece = np.zeros((len(rows), size), np.float32)
        for r, t in enumerate(take):
            piece[r, :len(t)] = t
        out = v.push(GPU.rows_of(piece, [len(t) for t in take]), flush=last)
        for r, bits in enumerate(out.numpy()):
            got[r].append(bits.copy())
        if last:
            return [np.concatenate(g).astype(bool) for g in got], v.D, v.L

def _host(dec, soft, D, L):
    """The same blocks one at a time on the host"""
    llr = dec.depuncture(soft)
    if dec.invert is not None:
        llr = llr*dec.invert[None, :]
    steps = len(llr)
    llr = np.concatenate((np.zeros((L, dec.den)), llr))
    out = []
    for at in range(0, steps, D):
        block = np.zeros((D + 2*L, dec.den))
        have = llr[at:at + D + 2*L]
        block[:len(have)] = have
        decision, pm = dec._forward(block, np.zeros(dec.n_states))
        out.append(dec.prev_in[dec._states(decision, int(np.argmin(pm)))][L:L + min(D, steps - at)])
    return np.concatenate(out).astype(bool) if out else np.zeros(0, bool)

def _soft(rng, name, bits, noise):
    code = rp.code.load(name)
    sent = np.asarray(rp.Data(bits, flush=True) * code)
    soft = 1.0 - 2.0*sent + noise*rng.standard_normal(len(sent))
    return (np.round(soft*4)/4).astype(np.float32) # (exact in float32, so the device's sums are the host's)

@needs_gpu
@pytest.mark.parametrize("name", CODES)
@pytest.mark.parametrize("cuts", ((20_000,), (700,), (1, 5000, 333)))
def test_the_host_block_by_block(name, cuts):
    rng, dec = np.random.default_rng(len(name)), _decoder(name)
    sent = [rng.integers(0, 2, n).astype(bool) for n in (6000, 5000, 900)]
    rows = [_soft(rng, name, b, noise) for b, noise in zip(sent, (0.3, 1.0, 0.5))]
    got, D, L = _device(dec, rows, cuts, 512, 96)
    for r in range(3):
        want = _host(dec, rows[r], D, L)
        np.testing.assert_array_equal(got[r], want)
    whole = np.asarray(dec.decode(rows[0], soft=True)) # (a continuous Viterbi: the same where the channel is good)
    n = min(len(whole), len(got[0]))
    assert n > 5900 and np.mean(got[0][:n] != whole[:n]) < 2e-3

@needs_gpu
def test_too_much_is_refused():
    dec = _decoder("conv/k7_171_133/1_2")
    with pytest.raises(ValueError, match="at most"):
        v = GPU.viterbi_rows(1, dec.prev, np.zeros((64, 2)), dec.prev_in, np.ones((2, 1), bool), incap=16)
        v.push(GPU.rows_of(np.zeros((1, 17), np.float32)))
