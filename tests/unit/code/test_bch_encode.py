"""The BCH encoder is one matrix product over GF(2): it equals the bit-serial polynomial division it replaced"""
import numpy as np
import pytest

import rpps as rp
from rpps.code import serial


def bchgf(_log, n, k, m, poly, t):
    return serial.init("b", {"base": "block", "type": "bch", "n": n, "k": k, "m": m, "poly": hex(poly), "t": t}).encoder


def divide(c, u):
    """The reference: u(x) x^r mod g(x), one message bit at a time"""
    u = np.asarray(u, dtype=np.uint8).reshape(-1, c.num)
    r = c.den - c.num
    rem = np.concatenate((u, np.zeros((len(u), r), dtype=np.uint8)), axis=1)
    for i in range(c.num):
        nz = rem[:, i] == 1
        rem[nz, i:i + r + 1] ^= c.gen
    return np.concatenate((u, rem[:, c.num:]), axis=1).reshape(-1).astype(bool)


@pytest.mark.parametrize("n,k,m,poly,t", [(63, 16, 6, 0x43, 11), (255, 215, 8, 0x11D, 5), (127, 106, 7, 0x89, 3)])
@pytest.mark.parametrize("words", [0, 1, 5])
def test_encode_matches_polynomial_division(rng, n, k, m, poly, t, words):
    c = bchgf(None, n, k, m, poly, t)
    u = rng.integers(0, 2, words*k).astype(bool)
    assert np.array_equal(c.encode(u), divide(c, u))


def test_encode_matches_on_a_shipped_dvbs2_code(rng):
    c = rp.code.load("block/bch/dvbs2_short_1_2").encoder
    u = rng.integers(0, 2, 3*c.num).astype(bool)
    assert np.array_equal(c.encode(u), divide(c, u))


def test_encode_in_chunks_is_the_same(rng):
    c = bchgf(None, 255, 215, 8, 0x11D, 5)
    u = rng.integers(0, 2, 40*215).astype(bool)
    whole = c.encode(u)
    assert np.array_equal(whole, np.concatenate([c.encode(u[a:a + 7*215]) for a in range(0, len(u), 7*215)]))
