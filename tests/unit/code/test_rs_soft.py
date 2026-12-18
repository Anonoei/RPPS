"""Soft decision Reed-Solomon (rpps.code.types.rs_soft)"""
import numpy as np
import pytest

import rpps as rp


def mfsk(rng, symbols, M, esn0_db):
    """Noncoherent M-ary orthogonal FSK over white noise: natural log likelihoods (symbols, M)"""
    a = np.sqrt(10**(esn0_db/10))
    y = (rng.standard_normal((len(symbols), M)) + 1j*rng.standard_normal((len(symbols), M)))/np.sqrt(2)
    y[np.arange(len(symbols)), symbols] += a
    x = 2*a*np.abs(y)
    return np.log(np.i0(x))

def as_symbols(bits, m):
    return bits.reshape(-1, m) @ (1 << np.arange(m - 1, -1, -1))

def test_jt65_is_systematic_and_sent_last_symbol_first(rng):
    code = rp.code.load("block/rs/jt65")
    plain = rp.code.RS(63, 12, m=6, poly=0x43, fcr=3, prim=1)
    u = rng.integers(0, 2, 72*3).astype(bool)
    sent = code.encoder.encode(u).reshape(3, 63, 6)
    assert np.array_equal(sent[:, ::-1, :].reshape(-1), plain.encoder.encode(u))
    assert np.array_equal(sent[:, 51:][:, ::-1, :].reshape(-1), u)

@pytest.mark.kernels
def test_far_past_half_the_distance(rng):
    """Es/N0 5.5 dB noncoherent 64-FSK: errors-only decoding fails nearly every word, the search decodes most"""
    code = rp.code.load("block/rs/jt65")
    dec = code.decoder.inner if hasattr(code.decoder, "inner") else code.decoder.dec
    hard = rp.code.RS(63, 12, m=6, poly=0x43, fcr=3, prim=1).decoder
    W = 40
    u = rng.integers(0, 64, (W, 12))
    cw = hard.encode(u.reshape(-1), symbols=True)
    L = mfsk(rng, cw, 64, 5.5)
    out, errors = dec.decode(L, symbols=True, symbol_likelihoods=True, status=True)
    solved = (out.reshape(W, 12) == u).all(axis=1)
    bm = hard.decode(np.argmax(L, axis=1), symbols=True).reshape(W, 12)
    assert solved.mean() >= 0.85 and (bm == u).all(axis=1).mean() <= 0.4
    assert not ((errors >= 0) & ~solved).any() # Nothing accepted is wrong
    assert errors[solved].max() > dec.t

def test_bit_llrs_and_block_cuts(rng):
    code = rp.code.load("block/rs/jt65")
    u = rng.integers(0, 2, 72*6).astype(bool)
    tx = code.encoder.encode(u)
    var = 1/(2*(12/63)*10**(0.65))
    L = 2*(1 - 2.0*tx + np.sqrt(var)*rng.standard_normal(len(tx)))/var
    out, errors = code.decoder.decode(L, status=True)
    assert (errors >= 0).all() and np.array_equal(out, u)
    assert np.array_equal(out, np.concatenate([code.decoder.decode(w) for w in L.reshape(6, -1)]))
    assert np.array_equal(code.decoder.decode(tx), u)

def test_noise_is_refused(rng):
    obj = {"base": "block", "type": "rs_soft", "n": 63, "k": 12, "m": 6, "poly": 0x43, "trials": 100}
    dec = rp.code.init("n", obj).decoder
    L = rng.normal(0, 2, 378*4)
    assert (dec.decode(L, status=True)[1] == -1).all()

@pytest.mark.parametrize("extra", [{"chase": 6, "trials": 0}, {"trials": 100}, {"trials": 0}])
def test_never_worse_than_errors_only_and_every_schedule_helps(rng, extra):
    obj = {"base": "block", "type": "rs", "n": 31, "k": 15, "m": 5, "poly": 0x25}
    hard = rp.code.init("h", obj)
    soft = rp.code.init("s", {**obj, **extra, "decoder": "rs_soft", "margin": 8})
    u = rng.integers(0, 32, (150, 15))
    cw = hard.encoder.encode(u.reshape(-1), symbols=True)
    L = mfsk(rng, cw, 32, 8.0)
    a = (hard.decoder.decode(np.argmax(L, axis=1), symbols=True).reshape(150, 15) == u).all(axis=1)
    b = (soft.decoder.decode(L, symbols=True, symbol_likelihoods=True).reshape(150, 15) == u).all(axis=1)
    assert not (a & ~b).any() and b.sum() > a.sum()

def test_punctured_and_dual_basis(rng):
    for ref in ({"puncture": [-1, -2, -3]}, {"basis": "dual", "beta": 117, "m": 8, "poly": 0x187, "fcr": 112, "prim": 11,
                                             "n": 255, "k": 223}):
        obj = {"base": "block", "type": "rs_soft", "n": 63, "k": 35, "m": 6, "poly": 0x43, "trials": 64, **ref}
        code = rp.code.init("p", obj)
        k, m, n = code.decoder.num, code.decoder.unit, code.decoder.den
        u = rng.integers(0, 2, 2*k*m).astype(bool)
        tx = code.encoder.encode(u)
        L = 5*(1 - 2.0*tx)
        bad = rng.choice(len(tx)//m//2, (code.decoder.nroots - len(code.decoder.puncture))//2 + 2, replace=False)
        for s in bad: # More wrong symbols than errors-only corrects, each of them unsure
            L[s*m:(s + 1)*m] = rng.normal(0, 0.05, m)
        out, errors = code.decoder.decode(L, status=True)
        assert (errors >= 0).all() and np.array_equal(out, u)
    same = rp.code.load("block/rs/ccsds_255_223_dual", decoder="rs_soft")
    u = rng.integers(0, 2, 223*8).astype(bool)
    assert np.array_equal(same.decoder.decode(5*(1 - 2.0*same.encoder.encode(u))), u)
