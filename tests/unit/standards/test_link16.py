"""Link 16 pulse symbols (link16/pulse), against a transmitter written here from public descriptions: CCSK (the 32 left shifts of S0),
Reed-Solomon (31,15) on GF(32) (x^5+x^2+1, roots alpha^1..alpha^16), MSK chips.

NOT VALIDATED against MIL-STD-6016 / STANAG 5516 or any real Link 16 signal: the structure is assumed from public
theses, the cover is a placeholder (the real one is keyed) and the RS generator is the usual narrow-sense choice, so this tests
the profile against the same assumptions, not against the standard."""
import numpy as np
import pytest

import rpps as rp
from support.radio_tx import receive

SPS, FS = 4, 20e6
S0 = [int(c) for c in "01111100111010010000101011101100"]

EXP = [1]
for _ in range(30):
    v = EXP[-1] << 1
    EXP.append(v ^ 0x25 if v & 0x20 else v)
LOG = {v: i for i, v in enumerate(EXP)}

def mul(a, b):
    return EXP[(LOG[a] + LOG[b]) % 31] if a and b else 0

def rs_encode(data):
    """Systematic RS(31,15) over GF(32), roots alpha^1..alpha^16, data first"""
    g = [1]
    for j in range(1, 17):
        g = [a ^ mul(b, EXP[j]) for a, b in zip(g + [0], [0] + g)]
    rem = [0]*16
    for d in data:
        f = d ^ rem[0]
        rem = [a ^ mul(f, c) for a, c in zip(rem[1:] + [0], g[1:])]
    return list(data) + rem

def ccsk(sym):
    return S0[sym:] + S0[:sym]

def cover_chips():
    """The placeholder cover (the profile's own sequence: only the cover is taken from the profile)"""
    return np.asarray(rp.sequence.load("link16_cover_demo").bits(32), np.uint8)

def msk(chips, rng=None, esn0=None):
    """MSK at SPS samples a chip: chip 1 the higher frequency, a quarter turn a chip"""
    d = np.repeat(2.0*np.asarray(chips) - 1, SPS)
    x = np.exp(1j*np.cumsum(d)*np.pi/2/SPS).astype(np.complex64)
    if esn0 is not None:
        sigma = np.sqrt(SPS/2/10**(esn0/10)/2)
        x = x + (sigma*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    return x

def word_chips(word):
    syms = [int("".join(str(b) for b in word[5*i:5*i + 5]), 2) for i in range(15)]
    cov = cover_chips()
    sync = S0 + S0
    return np.concatenate((sync, *[np.array(ccsk(s), np.uint8) ^ cov for s in rs_encode(syms)]))

def scene(seed, n=4, esn0=None, flips=0):
    rng = np.random.default_rng(seed)
    words = [rng.integers(0, 2, 75) for _ in range(n)]
    chips = []
    for w in words:
        c = word_chips(w)
        if flips: # symbols of the first frame replaced (the code corrects up to 8 of 31)
            for k in rng.choice(31, flips, replace=False):
                c[64 + 32*k:64 + 32*k + 32] ^= rng.integers(0, 2, 32).astype(np.uint8)
        chips.append(c)
    return msk(np.concatenate(chips), rng, esn0), words

def check(msgs, words):
    got = [np.unpackbits(np.frombuffer(bytes(m.frame), np.uint8))[:75] for m in msgs]
    assert len(got) == len(words)
    for g, w in zip(got, words):
        assert np.array_equal(g, w)

def test_words_from_the_public_description():
    x, words = scene(1)
    check(receive("link16/pulse", x, FS/SPS, SPS), words)

def test_words_in_any_block_cut():
    x, words = scene(2)
    check(receive("link16/pulse", x, FS/SPS, SPS, block=1013), words)

def test_reed_solomon_corrects_symbols():
    x, words = scene(3, n=2, flips=6)
    check(receive("link16/pulse", x, FS/SPS, SPS), words)

def test_in_noise():
    x, words = scene(4, esn0=12)
    check(receive("link16/pulse", x, FS/SPS, SPS), words)

def test_transmitter_makes_the_same_chips():
    w = np.random.default_rng(6).integers(0, 2, 75)
    y = np.asarray(rp.profile.load("link16/pulse").tx()(rp.Data(w.astype(bool), Fs=FS/SPS, sps=1), fields={}).data)
    assert np.allclose(np.abs(y), 1, atol=1e-3) # constant envelope
    want = word_chips(w)
    f = np.angle(y[1:]*np.conj(y[:-1])) # the frequency, a sample a point
    best = 0
    for lag in range(SPS): # (the pulse filter delays the chips by some samples)
        n = (len(f) - lag)//SPS
        chips = (f[lag:lag + n*SPS].reshape(n, SPS).mean(axis=1) > 0).astype(np.uint8)
        for skip in range(3):
            m = min(len(chips) - skip, len(want))
            best = max(best, (chips[skip:skip + m] == want[:m]).mean())
    assert best > 0.97
