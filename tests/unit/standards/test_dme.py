"""DME / TACAN pulse pairs (dme/x, dme/y_reply, dme/y_interrogation), against pairs made here from the published shape:
Gaussian pulses 3.5 us wide at half amplitude, X channels 12 us apart, Y channels 30 us (reply) or 36 us (interrogation).
Not checked against the standard's text or a real DME ground station (the numbers come from public sources)."""
import numpy as np
import pytest

import rpps as rp
from support.radio_tx import receive

FS = 2e6
MODES = {"dme/x": 12, "dme/y_reply": 30, "dme/y_interrogation": 36}

def pair(spacing_us):
    """One pair at 2 MS/s: pulse centres `spacing_us` apart, each Gaussian with a 3.5 us full width at half maximum"""
    sigma = 3.5/(2*np.sqrt(2*np.log(2)))
    g = np.exp(-0.5*(np.arange(-14, 15)/2/sigma)**2)
    n = int(spacing_us*2)
    z = np.zeros(n + len(g))
    z[:len(g)] += g
    z[n:] += g
    return z

def scene(spacing_us, noise, seed, gaps=(400, 900, 150, 2000, 700, 300, 1200, 80)):
    rng = np.random.default_rng(seed)
    parts = []
    for g in gaps:
        parts += [np.zeros(g), pair(spacing_us)]
    parts.append(np.zeros(500))
    x = np.concatenate(parts)
    x = x*np.exp(0.7j) + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return x.astype(np.complex64), len(gaps)

@pytest.mark.parametrize("name", MODES)
@pytest.mark.parametrize("noise", [0.02, 0.1])
def test_every_pair_is_found(name, noise):
    for seed in range(2):
        x, n = scene(MODES[name], noise, seed)
        assert len(receive(name, x, FS, 1)) == n

@pytest.mark.parametrize("name", MODES)
def test_pairs_come_in_any_block_cut(name):
    x, n = scene(MODES[name], 0.05, 3)
    assert len(receive(name, x, FS, 1, block=997)) == n

def test_other_spacings_are_not_pairs():
    for name, other in (("dme/x", 30), ("dme/y_reply", 12), ("dme/y_reply", 36), ("dme/y_interrogation", 30)):
        x, _ = scene(other, 0.05, 1)
        assert receive(name, x, FS, 1) == []

@pytest.mark.parametrize("name", MODES)
def test_noise_makes_no_pair(name):
    rng = np.random.default_rng(5)
    z = (0.3*(rng.standard_normal(400000) + 1j*rng.standard_normal(400000))).astype(np.complex64)
    assert receive(name, z, FS, 1) == []

@pytest.mark.parametrize("name", MODES)
def test_transmitted_pair_has_the_spacing(name):
    out = np.abs(np.asarray(rp.profile.load(name).tx()(rp.Data(np.zeros(1, bool), Fs=FS, sps=1), fields={}).data))
    on = np.concatenate(([False], out > 0.5*out.max()))
    edges = np.flatnonzero(np.diff(on.astype(int)) == 1) + 1
    assert len(edges) == 2 and (edges[1] - edges[0])/2 == MODES[name]
    assert on.sum() == 14 # two pulses of 7 half-microsecond chips
