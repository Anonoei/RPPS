"""Samples a filter has been through are surveyed and searched inside what it left (survey `band`, chain_steps.passband)"""
import numpy as np
import pytest

import rpps as rp
from rpps.analysis.chain import Chain
from rpps.analysis.chain_steps import passband
from rpps.signal.filters import low_pass_kaiser

FS = 2e6

def capture(seed=1, signal=True, n=1 << 20):
    """Noise, with 2-FSK at +30 kHz (4.8 kBd, tones 6 kHz apart)"""
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal(n) + 1j*rng.standard_normal(n))*np.sqrt(0.5)*0.01
    if signal:
        bits = rng.integers(0, 2, int(n*4800/FS) + 1)*2 - 1
        x = x + 0.03*np.exp(2j*np.pi*np.cumsum(30e3 + 3e3*bits[(np.arange(n)*4800/FS).astype(int)])/FS)
    return x.astype(np.complex64)

def filtered(x, atten=60):
    return (rp.Data(x, Fs=FS) + low_pass_kaiser(100e3, 20e3, atten, fs=FS)).data

@pytest.mark.parametrize("atten", [40, 80])
def test_filtered_noise_holds_no_signal_inside_the_band(atten):
    y = filtered(capture(signal=False), atten)
    assert len(rp.analysis.survey(y, FS)) > 0 # (what looking everywhere makes of it)
    assert len(rp.analysis.survey(y, FS, band=(-100e3, 100e3))) == 0

def test_boxes_are_in_the_captures_own_frequencies():
    sv = rp.analysis.survey(filtered(capture()), FS, band=(-20e3, 80e3))
    assert sv.Fs == FS and all(-20e3 <= s.mid <= 80e3 and s.Fs == FS and s.lo < s.mid < s.hi for s in sv)
    strong = [s.mid for s in sv if s.snr > 15] # (the two tones, 27 and 33 kHz)
    assert strong and all(25e3 < f < 35e3 for f in strong), strong

def test_the_passband_of_a_chains_steps():
    low = {"signal": "lowpass", "cutoff": 100e3}
    assert passband([], FS) is None
    assert passband([low], FS) == (-100e3, 100e3)
    assert passband([{"signal": "shift", "freq": 5e3}], FS) is None
    assert passband([low, {"signal": "shift", "freq": 30e3}], FS) == (-70e3, 130e3)
    assert passband([low, {"signal": "shift", "freq": 30e3}, {"signal": "conjugate"}], FS) == (-130e3, 70e3)
    assert passband([low, {"signal": "resample", "up": 1, "down": 4}], FS) == (-100e3, 100e3)
    assert passband([low, {"signal": "resample", "up": 1, "down": 12}], FS) is None # (it fills the new rate)
    assert passband([{"signal": "channelize", "freq": 3e5, "width": 5e4}], FS) == (-25e3, 25e3)

def test_a_search_of_a_low_passed_layer():
    with Chain(capture(), "samples", Fs=FS, sps=4) as c:
        c.add({"signal": "lowpass", "cutoff": 100e3, "transition": 20e3, "atten_db": 60})
        found = c.search()
    assert len(found) == 1 and found[0]["what"].startswith("2-FSK at 4.8 kBd, +30")
