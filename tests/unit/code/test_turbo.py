"""Turbo codes and rate matching"""
import numpy as np
import pytest

import rpps as rp
from support.signals import bits

# --- turbo, rate matching -------------------------------------------------------------------------------------

def test_turbo_tail_terminates(rng):
    c = rp.code.types.rsc("0o13", "0o15", 4)
    x = rng.integers(0, 2, 101).astype(np.uint8)
    _, tx, _ = c.encode(x)
    s = 0
    for b in list(x) + list(tx):
        s = c.next[s, b]
    assert s == 0

def test_turbo_through_rate_matching(rng):
    K, E = 248, 900
    t = rp.code.load("block/turbo/lte", K=K).encoder
    good = 0
    for rv in range(4):
        rm = rp.code.load("block/ratematch/lte_turbo", K=K, E=E, rv=rv).encoder
        for _ in range(3):
            c = bits(rng, K)
            tx = rm.encode(t.encode(c))
            llr = 2*((1 - 2.0*tx) + rng.normal(0, 0.9, E))/0.81
            good += np.array_equal(t.decode(rm.decode(llr)), c)
    assert good >= 11

def test_turbo_qpp_needs_a_listed_size():
    with pytest.raises(ValueError):
        rp.code.load("block/turbo/lte", K=41)

def test_conv_rate_matching_repeats(rng):
    D, E = 40, 1920
    rm = rp.code.load("block/ratematch/lte_conv", D=D, E=E).encoder
    x = bits(rng, 3*D)
    y = rm.encode(x)
    assert len(y) == E
    sums = rm.decode(1.0 - 2.0*y)
    assert np.allclose(np.abs(sums), E/(3*D)) # Each coded bit repeated 16 times
    assert np.array_equal(sums < 0, x)

def test_turbo_rate_matching_punctures(rng):
    K = 40
    rm = rp.code.load("block/ratematch/lte_turbo", K=K, E=100, rv=0).encoder
    sums = rm.decode(np.ones(100))
    assert (sums > 0).sum() == 100 and len(sums) == 3*(K + 4) # 100 distinct positions, the rest erased

@pytest.mark.parametrize("rate, n", [("1_2", 2), ("1_3", 3), ("1_4", 4), ("1_6", 6)])
def test_ccsds_turbo_lengths_and_decoding(rate, n, rng):
    """CCSDS 131.0-B-5 6: (k + 4)/r symbols a word; decodes at Eb/N0 1.5 dB"""
    c = rp.code.load(f"block/turbo/ccsds_{rate}", k=1784)
    assert c.encoder.den == n*(1784 + 4) and c.encoder.num == 1784
    msg = rng.integers(0, 2, 1784).astype(bool)
    x = c.encoder.encode(msg)
    assert np.array_equal(x[:2*n:n], msg[:2]) # the systematic bit leads every bit time
    ebn0 = 10**(1.5/10)
    sigma = np.sqrt(n/(2*ebn0))
    llr = 2*((1 - 2.0*x) + rng.normal(0, sigma, len(x)))/sigma**2
    assert np.array_equal(c.decoder.decode(llr), msg)

def test_ccsds_turbo_terminates_both_encoders(rng):
    c = rp.code.load("block/turbo/ccsds_1_3", k=1784).encoder
    sa, _ = c._run(rng.integers(0, 2, 1784).astype(np.uint8))
    assert len(sa) == 1788

# --- turbo_mux: other tail arrangements ------------------------------------------------------------------------

CCSDS_HALF = [["0a", "1a"], ["0a", "1b"]]
# One encoder's tail after the other's, each with its own systematic tail bits
ONE_THEN_OTHER = [f"{s}{e}:{t}" for e in "ab" for t in range(3) for s in ("0", "1")]

def _code(tail, outputs=CCSDS_HALF, K=200, **kw):
    from rpps.code.types.turbo import turbo_mux
    from rpps.logger import Logger
    perm = np.random.default_rng(5).permutation(K)
    return turbo_mux(Logger(), K, "0b1011", {"1": "0b1101"}, 4, perm, outputs, tail=tail, **kw), perm

def test_turbo_tail_written_out_is_the_default(rng):
    """The periodic outputs going on over the tail, listed bit by bit: the same code"""
    K = 200
    listed = [[f"{o}:{t}" for o in CCSDS_HALF[(K + t) % 2]] for t in range(3)]
    a, _ = _code(None)
    b, _ = _code(listed)
    u = bits(rng, 3*K)
    assert a.den == b.den and np.array_equal(a.encode(u), b.encode(u))
    y = (1.0 - 2.0*a.encode(u)) + 0.7*rng.standard_normal(3*a.den)
    assert np.allclose(a.app(4*y), b.app(4*y))

def test_turbo_tail_one_encoder_after_the_other(rng):
    K = 200
    c, perm = _code(ONE_THEN_OTHER, K=K)
    assert c.den == 2*K + 12
    u = bits(rng, K)
    x = c.encode(u)
    r = rp.code.types.rsc("0b1011", "0b1101", 4)
    za, xa, ta = r.encode(u.astype(np.uint8))
    zb, xb, tb = r.encode(u.astype(np.uint8)[perm])
    assert np.array_equal(x[2*K:], np.array([v for s, p in ((xa, ta), (xb, tb)) for t in range(3) for v in (s[t], p[t])]))
    assert np.array_equal(x[:2*K:2], u) and np.array_equal(x[1:2*K:4], za[::2]) and np.array_equal(x[3:2*K:4], zb[1::2])
    y = (1.0 - 2.0*x) + 0.65*rng.standard_normal(len(x))
    assert np.array_equal(c.decode(2*y/0.65**2), u)

def test_turbo_systematic_of_the_second_encoder_adds_up(rng):
    """Encoder b's systematic stream sent in place of a's: it is the message interleaved, and decodes it"""
    K = 200
    c, perm = _code(ONE_THEN_OTHER, outputs=[["0b", "1a", "1b"]], K=K)
    u = bits(rng, K)
    x = c.encode(u)
    assert np.array_equal(x[:3*K:3], u[perm])
    y = (1.0 - 2.0*x) + 0.6*rng.standard_normal(len(x))
    assert np.array_equal(c.decode(2*y/0.36), u)
    llr = np.zeros(c.den)
    llr[:3*K:3] = 1.0 - 2.0*x[:3*K:3] # only 0b: still every message bit
    assert np.array_equal(c.decode(llr), u)

@pytest.mark.parametrize("entry", ["0a", "0a:3", "2a:0", "0c:1", "1a:x"])
def test_turbo_tail_refuses_what_it_cannot_send(entry):
    with pytest.raises(ValueError, match="tail"):
        _code([entry])
