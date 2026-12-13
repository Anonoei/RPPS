"""Bursts no shipped profile names: their header (a sync word they share) and their time plan are still told"""
import numpy as np
import pytest

import rpps as rp
from rpps.analysis.identify.capture._verify import _unknown
from rpps.signal.filters.shaping import rrc_pulse

FS, SPS = 1e6, 8

def _burst(symbols):
    up = np.zeros(len(symbols)*SPS, complex)
    up[::SPS] = symbols
    return np.convolve(up, rrc_pulse(np.arange(-8*SPS, 8*SPS + 1)/SPS, 0.35))

def _capture(bursts, gap):
    rng = np.random.default_rng(1)
    parts = []
    for b in bursts:
        parts += [b, np.zeros(gap - len(b), complex)]
    x = np.concatenate([np.zeros(gap, complex), *parts])
    x = x/np.abs(bursts[0]).std() + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return x.astype(np.complex64)

def test_a_shared_preamble_and_a_time_plan_are_told_of_bursts_no_profile_names():
    rng = np.random.default_rng(0)
    qpsk = np.exp(1j*np.pi/4)*1j**np.arange(4)
    word = qpsk[rng.integers(0, 4, 32)]
    x = _capture([_burst(np.r_[word, qpsk[rng.integers(0, 4, 600)]]) for _ in range(12)], 10000)
    group = rp.analysis.burst.find(x, FS).groups()[0]
    t = rp.analysis.burst.trial(group, x, profiles="named")
    assert t.named is None and t.linear is None # (nothing demodulated whole)
    [h] = t.header
    turns = [int(round(q*2/np.pi)) % 4 for q in np.angle(word[1:]*np.conj(word[:-1]))]
    assert h["order"] == 4 and h["period"] is None
    assert any(h["steps"][i:i + 24] == turns[j:j + 24] for i in range(len(h["steps"]) - 23) for j in range(8))
    said = _unknown(group, t)
    assert "sync word of" in said and "time plan:" in said

def test_a_word_repeating_inside_long_bursts_is_told_with_its_period():
    rng = np.random.default_rng(2)
    qpsk = np.exp(1j*np.pi/4)*1j**np.arange(4)
    word = qpsk[rng.integers(0, 4, 12)]
    def burst(): # (each starts at its own place in its frames: no header they share)
        s = np.concatenate([np.r_[word, qpsk[rng.integers(0, 4, 188)]] for _ in range(14)])
        return _burst(s[rng.integers(0, 200):][:2400])
    x = _capture([burst() for _ in range(6)], 30000)
    group = rp.analysis.burst.find(x, FS).groups()[0]
    t = rp.analysis.burst.trial(group, x, profiles="named")
    assert [h["period"] for h in t.header] == [200]
