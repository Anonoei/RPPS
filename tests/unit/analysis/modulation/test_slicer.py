"""A demodulated signal sliced by hand (rpps.analysis.modulation.slicer), and the steps that read the same bits"""
import numpy as np
import pytest

import rpps as rp
from rpps.analysis.modulation import slicer
from rpps.profile import Profile


def keyed(rng, n, sps, hi=0.7, lo=-0.2, smooth=0.7, noise=0.05):
    """n random bits as two levels, a bit sps samples, smoothed by a moving average of `smooth` bits, and noise"""
    bits = rng.integers(0, 2, n)
    t = np.arange(int(n*sps))
    x = np.where(bits[np.minimum((t/sps).astype(int), n - 1)] == 1, hi, lo)
    k = np.ones(max(1, int(sps*smooth)))
    return bits, np.convolve(x, k/k.sum(), "same") + noise*rng.standard_normal(len(x))

def agree(got, bits):
    """The share of bits the decisions give, at the best shift of up to two bits (where the first is decided)"""
    m = min(len(got), len(bits)) - 2
    return max((got[j:j + m] == bits[:m]).mean() for j in range(3))

@pytest.mark.parametrize("sps", [8, 8.333, 25.0])
def test_threshold_offset_and_bits_are_found(rng, sps):
    bits, x = keyed(rng, 300, sps)
    s = slicer.slice(x, sps)
    assert abs(s.threshold - 0.25) < 0.06                    # half way between 0.7 and -0.2
    assert 0.25*sps < s.offset < 0.75*sps                    # in the open part of the eye
    assert s.opening > 0.6 and agree(s.bits, bits) == 1.0

def test_what_is_said_is_used_and_an_inverted_threshold_inverts_the_bits(rng):
    bits, x = keyed(rng, 200, 10)
    given = slicer.slice(x, 10, offset=5, level=0.25)
    assert given.offset == 5 and given.threshold == 0.25 and given.at[1] - given.at[0] == 10
    assert np.array_equal(given.bits, (x[np.round(given.at).astype(int)] > 0.25))
    high = slicer.slice(x, 10, offset=5, level=2.0)
    assert not high.bits.any()

def test_a_fractional_rate_is_read_between_samples():
    x = np.zeros(100)
    x[10:20] = 1.0
    s = slicer.slice(x, 2.5, offset=0.5, level=0.5)
    assert len(s.bits) == 40 and s.bits[3:9].tolist() == [0, 1, 1, 1, 1, 0]

@pytest.mark.parametrize("bad", [0.5, 0])
def test_a_bit_takes_a_sample_at_least(bad):
    with pytest.raises(ValueError):
        slicer.slice(np.zeros(50), bad)

def test_a_signal_shorter_than_a_bit_is_refused():
    with pytest.raises(ValueError, match="shorter"):
        slicer.slice(np.zeros(4), 8)

def test_traces_of_a_complex_signal(rng):
    Fs, sps = 250e3, 25
    bits = rng.integers(0, 2, 120)
    f = np.repeat(np.where(bits, 1, -1)*20e3, sps)
    x = np.exp(2j*np.pi*np.cumsum(f)/Fs)*np.repeat(np.where(rng.integers(0, 2, 120), 1.0, 0.4), sps)
    assert np.allclose(slicer.trace(x, "amplitude"), np.abs(x))
    freq = slicer.trace(x, "frequency", Fs)
    assert len(freq) == len(x) and abs(np.median(freq[freq > 0]) - 20e3) < 500
    assert len(slicer.trace(x, "phase")) == len(x)
    assert np.array_equal(slicer.trace(np.arange(5.0), "real"), np.arange(5.0))
    with pytest.raises(ValueError):
        slicer.trace(x, "nonsense")
    assert slicer.best(x*np.repeat(np.ones(120), sps), sps, Fs) in ("amplitude", "frequency")
    assert slicer.index(freq, sps, Fs) == pytest.approx(40e3/(Fs/sps), rel=0.05)

def test_the_steps_read_the_bits_the_slicer_shows(rng):
    """slicer.steps on the same real signal: the bits a profile gives are the bits drawn (a rate that is not whole too)"""
    for sps in (10, 8.5):
        bits, x = keyed(rng, 150, sps)
        s = slicer.slice(x, sps, level=0.25)
        steps = slicer.steps(sps, s.offset % sps, s.threshold)
        out = Profile("t", {"steps": steps}, params={"sps": sps}).rx()(rp.Data(x.astype(np.float32), Fs=1e3*sps, sps=sps, flush=True))
        got = (np.asarray(out.data).ravel() < 0).astype(np.uint8) # (LLRs: positive is 0)
        assert agree(got, bits) == 1.0
        assert abs(len(got) - len(s.bits)) <= 1

@pytest.mark.parametrize("lead", [0, 3, 5])
def test_square_bits_are_placed_by_their_edges(rng, lead):
    """No eye to open: bits as flat as they come, started `lead` samples late: the instant is the middle of a bit"""
    bits = rng.integers(0, 2, 300)
    x = np.concatenate((np.zeros(lead), np.repeat(bits*2.0 - 1, 8)))
    s = slicer.slice(x, 8)
    assert abs((s.offset - lead - 3.5 + 4) % 8 - 4) < 0.6 and agree(s.bits, bits) == 1.0

def test_dpsk_changes_are_one_trace_whatever_the_carrier_offset(rng):
    bits = rng.integers(0, 2, 300)
    x = np.repeat(np.exp(1j*np.cumsum(np.where(bits, np.pi, 0.0))), 8)*np.exp(2j*np.pi*0.013*np.arange(2400) + 1j)
    x = x + 0.03*(rng.standard_normal(2400) + 1j*rng.standard_normal(2400))
    t = slicer.trace(x, "differential", 1.0, 8)
    assert np.all(np.abs(t) <= 1.0 + 1e-9) and abs(slicer.bias(x, 8) - 2*np.pi*0.013*8) < 0.1
    s = slicer.slice(t, 8, level=0.0)
    assert s.opening > 0.8 and max(agree(s.bits, bits), agree(1 - s.bits, bits)) > 0.97
    with pytest.raises(ValueError, match="how many samples"):
        slicer.trace(x, "differential")
