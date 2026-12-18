"""Idle data through a scrambler, then differential QPSK, is no error-correcting code"""
import numpy as np

import rpps as rp
from rpps.analysis.identify import _blind


def scrambled_ones(n):
    s = np.zeros(n, dtype=np.uint8)
    for t in range(n):
        s[t] = 1 ^ (s[t - 3] if t >= 3 else 0) ^ (s[t - 20] if t >= 20 else 1)
    return s


def symbols(bits):
    step = np.array([0, 1, 3, 2])[2*bits[0::2] + bits[1::2]]
    return np.exp(0.5j*np.pi*(np.cumsum(step) + 0.5))


def test_the_recurrence_is_seen_after_differential_decoding():
    h = _blind._differential_recurrence(symbols(scrambled_ones(40000)), rp.symbol.load("qpsk"))
    assert h is not None and h.kind == "frame-blind" and h.params["kind"] == "recurrence"


def test_random_data_has_none():
    bits = np.random.default_rng(1).integers(0, 2, 40000).astype(np.uint8)
    assert _blind._differential_recurrence(symbols(bits), rp.symbol.load("qpsk")) is None
