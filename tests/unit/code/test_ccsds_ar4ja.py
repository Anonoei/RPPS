"""CCSDS AR4JA LDPC (131.0-B-5 7.4): the shipped definitions against the standard's numbers and encoding rule"""
import numpy as np
import pytest

import rpps as rp
from rpps.math.gf2 import rref

M = {1024: {"1_2": 512, "2_3": 256, "4_5": 128}, 4096: {"1_2": 2048, "2_3": 1024, "4_5": 512},
     16384: {"1_2": 8192, "2_3": 4096, "4_5": 2048}} # Table 7-2
EBN0 = {"1_2": 2.5, "2_3": 3.3, "4_5": 4.0} # dB: well above each code's waterfall at k = 1024

def load(k, rate):
    return rp.code.load(f"block/ldpc/ccsds_ar4ja_{k}_{rate}")

def noisy(x, k, rate, rng, ebn0=None):
    num, den = (int(v) for v in rate.split("_"))
    var = 1/(2*num/den*10**((EBN0[rate] if ebn0 is None else ebn0)/10))
    return 2*((1.0 - 2.0*x) + np.sqrt(var)*rng.standard_normal(len(x)))/var

@pytest.mark.parametrize("k", M)
@pytest.mark.parametrize("rate", ["1_2", "2_3", "4_5"])
def test_lengths_and_matrix_shape(k, rate):
    """Table 7-5: n = k/r sent; H is 3M x M(K+3), the last M columns not sent (7.4.2.5)"""
    c, m = load(k, rate).encoder, M[k][rate]
    num, den = (int(v) for v in rate.split("_"))
    assert (c.num, c.den) == (k, k*den//num)
    assert (c.inner.M, c.inner.N) == (3*m, c.den + m)
    assert np.array_equal(c.punctured, np.arange(c.den, c.den + m))

@pytest.mark.parametrize("term,theta,phi0", [(1, 3, 16), (2, 0, 103), (3, 1, 105)])
def test_first_block_row_from_the_tables(term, theta, phi0):
    """M = 512: Pi_k has row i in column M/4 ((theta + j) mod 4) + (phi(j, M) + i) mod M/4 (7.4.2.4, table 7-3).
    Pi_1 sits in row block 1, Pi_2 and Pi_3 in row block 2, all in the last column block of H(1/2)"""
    checks, m = load(1024, "1_2").encoder.inner.checks, 512
    row = (0 if term == 1 else m) + 0
    col = 4*m + m//4*(theta % 4) + phi0 % (m//4)
    assert col in checks[row]

@pytest.mark.parametrize("rate", ["1_2", "2_3", "4_5"])
def test_encoder_is_the_standards_generator(rate, rng):
    """7.4.3.3 - 7.4.3.5: G = [I | W], W = (P^-1 Q)^T with P the last 3M columns of H, the last M columns punctured"""
    c, m = load(1024, rate).encoder, M[1024][rate]
    H = c.inner.dense().astype(np.uint8)
    Q, P = H[:, :1024], H[:, 1024:]
    assert P.shape == (3*m, 3*m)
    solved, pivots = rref(np.concatenate((P, Q), axis=1), pivot_cols=3*m) # [I | P^-1 Q]
    assert pivots == list(range(3*m))
    W = solved[:, 3*m:].T
    u = rng.integers(0, 2, (6, 1024)).astype(np.int64)
    parity = (u @ W) % 2
    expect = np.concatenate((u, parity[:, :2*m]), axis=1)
    assert np.array_equal(c.encode(u.reshape(-1)).reshape(6, -1), expect)

@pytest.mark.parametrize("k,rate", [(1024, "1_2"), (1024, "2_3"), (1024, "4_5"), (4096, "1_2"), (16384, "4_5")])
def test_decodes_noise(k, rate, rng):
    code = load(k, rate)
    u = rng.integers(0, 2, 4*k).astype(bool)
    x = code.encoder.encode(u)
    assert not code.encoder.inner.syndrome(code.encoder._codewords(u)).any()
    llr = noisy(x, k, rate, rng)
    got, errs = code.decoder.decode(llr, status=True)
    assert (errs >= 0).all() and np.array_equal(got, u)
    assert np.array_equal(errs, ((llr < 0) != x).reshape(4, -1).sum(axis=1)) # sent bits the decoder corrected

def test_through_the_operators(rng):
    code = load(1024, "2_3")
    u = rng.integers(0, 2, 3*1024).astype(bool)
    tx = rp.Data(u) * code
    llr = noisy(np.asarray(tx.data), 1024, "2_3", rng).astype(np.float32)
    rx = tx.derive(llr, rp.Category.SYMBOL, rp.dtype.LLR, rp.base.Mod, rep=rp.Rep.CHANNEL) / code
    assert np.array_equal(np.asarray(rx.data).astype(bool), u) and rx.failed is None
