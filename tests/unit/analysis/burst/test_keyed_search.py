"""rp.analysis.burst.keyed: the FSK and on-off keyed signals of a block of samples, with the steps that receive them"""
import numpy as np
import pytest

import rpps as rp
from rpps.analysis import burst

FS = 1e6

def _noisy(rng, n):
    return ((rng.standard_normal(n) + 1j*rng.standard_normal(n))*0.04).astype(np.complex64)

@pytest.mark.parametrize("Fs,offset", [(1e6, 80e3), (250e3, 0.0)])
def test_a_signal_that_never_stops(rng, Fs, offset):
    """At 250 kS/s it fills two fifths of the band and is no burst to the finder: the survey's box is tried"""
    sps = int(round(Fs/50e3))
    bits = rng.integers(0, 2, 10_000)
    x = np.exp(2j*np.pi*np.cumsum(np.repeat(2.0*bits - 1, sps)*25e3)/Fs + 2j*np.pi*offset*np.arange(len(bits)*sps)/Fs)
    y = (x + (rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))*0.04).astype(np.complex64)
    k, = burst.keyed(y, Fs)
    assert k.trial.fsk is not None and k.trial.fsk.baud == pytest.approx(50e3, rel=1e-3) and abs(k.freq - offset) < 5e3
    out = rp.profile.Profile("t", {"steps": k.steps}, params={"sps": k.sps}).rx()(rp.Data(y, Fs=Fs, sps=k.sps, flush=True))
    got = (np.asarray(out.data) < 0).astype(np.uint8)
    errors = min(np.mean(got[a:a + 1000] != bits[2000:3000]) for a in range(1900, 2100))
    assert errors < 0.01, errors

def test_noise_alone(rng):
    assert burst.keyed(_noisy(rng, 100_000), FS) == []

def _fsk(levels, sps, spacing, Fs, offset):
    """Rectangular FSK: a level steps the frequency by spacing/2"""
    f = np.repeat(levels, sps)*spacing/2 + offset
    return np.exp(2j*np.pi*np.cumsum(f)/Fs)

def _run(k, y, Fs):
    """The bits the steps give, one array a part (a burst chain gives one each)"""
    out = rp.profile.Profile("t", {"steps": k.steps}, params={"sps": k.sps}).rx()(rp.Data(y, Fs=Fs, sps=k.sps, flush=True))
    parts = out if isinstance(out, (list, tuple)) else [out]
    return [(np.asarray(p.data) < 0 if np.asarray(p.data).dtype.kind == "f" else np.asarray(p.data)).astype(np.uint8).ravel()
            for p in parts]

def _found(sent, got):
    """The least share of wrong bits of `sent`'s middle at any place in `got`"""
    n = len(sent)//2
    want = sent[n//2:n//2 + n]
    return min((np.mean(got[a:a + n] != want) for a in range(len(got) - n + 1)), default=1.0)

def test_four_tones(rng):
    Fs, sps, offset = 1e6, 100, 60e3
    levels = rng.choice([-3, -1, 1, 3], 5000)
    x = _fsk(levels, sps, 8e3, Fs, offset)
    y = (x + _noisy(rng, len(x))).astype(np.complex64)
    k, = burst.keyed(y, Fs)
    assert k.trial.fsk.M == 4 and k.trial.fsk.baud == pytest.approx(10e3, rel=1e-3), k.trial
    assert k.steps[-1] == {"symbol": "constellation", "name": "ask/4level"}
    # (P25's and DMR's dibits: +3 is 01, +1 00, -1 10, -3 11)
    sent = np.array([{3: (0, 1), 1: (0, 0), -1: (1, 0), -3: (1, 1)}[v] for v in levels], np.uint8).ravel()
    got, = _run(k, y, Fs)
    assert _found(sent[2000:4000], got[1000:6000]) < 0.01

def test_a_hopper(rng):
    Fs, sps, carriers = 1e6, 100, (-200e3, 100e3, 260e3)
    y = _noisy(rng, 900_000)
    sent = []
    for i in range(24):
        bits = np.concatenate((np.tile([1, 0], 16), rng.integers(0, 2, 168)))
        x = _fsk(2*bits - 1, sps, 10e3, Fs, carriers[i % 3])
        at = 5000 + i*36000
        y[at:at + len(x)] += x.astype(np.complex64)
        sent.append(bits.astype(np.uint8))
    found = burst.keyed(y, Fs)
    k = found[0]
    assert k.steps[0]["sync"] == "burst" and len(k.steps[0]["carriers"]) == 3, (k.trial, k.steps)
    parts = _run(k, y, Fs)
    assert len(parts) == len(sent)
    wrong = [_found(b, p) for b, p in zip(sent, parts)]
    assert np.mean(np.array(wrong) < 0.02) > 0.9, wrong
