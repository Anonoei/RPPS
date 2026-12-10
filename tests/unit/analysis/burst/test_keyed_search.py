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
