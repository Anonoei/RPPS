"""Ordered statistics decoding (rpps.code.types.osd), alone and after belief propagation"""
import numpy as np
import pytest

import rpps as rp
from rpps.code.types.soft import information


def noisy(rng, tx, rate, ebn0_db):
    var = 1/(2*rate*10**(ebn0_db/10))
    return 2*(1 - 2.0*tx + np.sqrt(var)*rng.standard_normal(len(tx)))/var

def test_order_three_is_maximum_likelihood_on_golay(rng):
    """d_min 8: order 2 is nearly, order 3 all but exactly the exhaustive search over the 4096 words"""
    code = rp.code.load("block/golay/24_12", decoder="osd")
    code.decoder.order = 3
    u = ((np.arange(4096)[:, None] >> np.arange(11, -1, -1)) & 1).astype(bool)
    book = code.encoder.encode(u.reshape(-1)).reshape(4096, 24)
    tx = book[rng.integers(0, 4096, 400)]
    L = noisy(rng, tx.reshape(-1), 0.5, 2.0).reshape(400, 24)
    ml = np.argmax(L @ (1 - 2.0*book).T, axis=1)
    got = code.decoder.decode(L.reshape(-1)).reshape(400, 12)
    assert np.mean((got != u[ml]).any(axis=1)) <= 0.01

@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_every_linear_code_decodes_clean_and_corrects(rng, order):
    for ref in ("block/hamming/7_4", "block/golay/23_12"):
        code = rp.code.load(ref, decoder="osd")
        code.decoder.order = order
        u = rng.integers(0, 2, code.decoder.num*20).astype(bool)
        tx = code.encoder.encode(u)
        out, errors = code.decoder.decode(tx, status=True)
        assert np.array_equal(out, u) and not errors.any()
    if order >= 1: # One weak wrong bit
        L = 4.0*(1 - 2.0*tx.astype(float))
        L[::23] *= -0.1
        out, errors = code.decoder.decode(L, status=True)
        assert np.array_equal(out, u) and (errors == 1).all()

def ft8_messages(rng, W):
    crc = rp.link.load("crc/crc14_ft8").encoder
    out = []
    for m in rng.integers(0, 2, (W, 77)):
        v = crc.compute_bits(np.concatenate((m, np.zeros(5, int))))
        out.append(np.concatenate((m, (v >> np.arange(13, -1, -1)) & 1)))
    return np.array(out, dtype=bool)

def test_ft8_parity_matches_the_generator(rng):
    """Rows 1 and 83 of the generator matrix of WSJT-X (ldpc_174_91_c_generator.f90): the first and last parity bit"""
    code = rp.code.load("block/ldpc/ft8_174_91")
    u = rng.integers(0, 2, (50, 91)).astype(bool)
    c = code.encoder.encode(u.reshape(-1)).reshape(50, 174)
    assert np.array_equal(c[:, :91], u)
    for row, bit in (("8329ce11bf31eaf509f27fc", 91), ("608cc857594bfbb55d69600", 173)):
        g = np.array([int(b) for b in f"{int(row, 16):092b}"[:91]])
        assert np.array_equal(c[:, bit], (u @ g) % 2 == 1)
    assert not code.encoder.syndrome(c).any()

def test_osd_after_belief_propagation_decodes_more_ft8_words(rng):
    with_osd = rp.code.load("block/ldpc/ft8_174_91")
    bp = with_osd.decoder
    W = 300
    u = ft8_messages(rng, W)
    L = noisy(rng, with_osd.encoder.encode(u.reshape(-1)), 77/174, 2.0)
    out, errors = with_osd.decoder.decode(L, status=True)
    out = out.reshape(W, 91)
    fallback, bp.osd = bp.osd, None
    try:
        alone = bp.decode(L).reshape(W, 91)
    finally:
        bp.osd = fallback
    fails, before = (out != u).any(axis=1).sum(), (alone != u).any(axis=1).sum()
    assert fails <= 0.5*before # Measured near a quarter of belief propagation's failures
    assert ((errors >= 0) & (out != u).any(axis=1)).sum() <= 3 # The CRC lets about 2^-14 of wrong words through
    noise = rng.normal(0, 2, 174*100)
    assert (with_osd.decoder.decode(noise, status=True)[1] >= 0).sum() <= 1

def test_ft8_words_decode_the_same_however_they_are_cut(rng):
    code = rp.code.load("block/ldpc/ft8_174_91")
    u = ft8_messages(rng, 8)
    L = noisy(rng, code.encoder.encode(u.reshape(-1)), 77/174, 2.0)
    whole = code.decoder.decode(L)
    parts = [code.decoder.decode(p) for p in L.reshape(8, 174)]
    assert np.array_equal(whole, np.concatenate(parts))
    assert code.kernel({}, "/") is not None and "Ldpc" not in type(code.kernel({}, "/")).__name__

def test_posteriors_feed_the_fallback(rng):
    code = rp.code.load("block/ldpc/ft8_174_91")
    dec = rp.code.load("block/ldpc/ft8_174_91").decoder
    assert dec.feed == 3
    u = ft8_messages(rng, 600)
    L = noisy(rng, code.encoder.encode(u.reshape(-1)), 77/174, 2.0)
    fed = (dec.decode(L).reshape(600, 91) != u).any(axis=1).sum()
    dec.feed = 0
    assert fed < (dec.decode(L).reshape(600, 91) != u).any(axis=1).sum()
    with pytest.raises(ValueError, match="feed"):
        rp.code.init("f", {"base": "block", "type": "ldpc", "gallager": {"n": 48}, "osd": {"order": 1, "feed": 2}})

def test_punctured_ldpc_takes_the_fallback(rng):
    obj = {"base": "block", "type": "ldpc", "gallager": {"n": 96, "wc": 3, "wr": 6, "seed": 2}, "iters": 20,
           "puncture": [1, 5, 9]}
    plain = rp.code.init("g", obj)
    both = rp.code.init("go", {**obj, "osd": {"order": 2}})
    u = rng.integers(0, 2, plain.decoder.num*200).astype(bool)
    L = noisy(rng, plain.encoder.encode(u), 0.5, 2.0)
    k = plain.decoder.num
    wrong = [(c.decoder.decode(L).reshape(200, k) != u.reshape(200, k)).any(axis=1).sum() for c in (plain, both)]
    assert wrong[1] < wrong[0]

def test_margin_rejects_noise(rng):
    code = rp.code.init("m", {"base": "block", "type": "ldpc", "gallager": {"n": 96, "wc": 3, "wr": 6, "seed": 2},
                              "decoder": "osd", "osd": {"order": 2, "margin": 8}})
    L = rng.normal(0, 2, 96*100)
    cw, ok = code.decoder.decode_codewords(L.reshape(100, 96))
    assert not ok.any() and (information(L.reshape(100, 96), cw) <= code.decoder.num + 8).all()
    tx = code.encoder.encode(rng.integers(0, 2, code.decoder.num*100).astype(bool))
    assert code.decoder.decode_codewords(noisy(rng, tx, 0.5, 5.0).reshape(100, 96))[1].mean() > 0.9

def test_refusals():
    with pytest.raises(rp.errors.ConfigError):
        rp.code.load("block/ldpc/dvbs2_64800_1_2", decoder="osd")
    with pytest.raises(ValueError):
        rp.code.init("b", {"base": "block", "type": "ldpc", "gallager": {"n": 48}, "osd": {"depth": 2}})
