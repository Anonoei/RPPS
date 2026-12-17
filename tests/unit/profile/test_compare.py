"""rpps.profile.compare: a transmission against a reference"""
import numpy as np
import pytest

import rpps as rp


def lte(frames=4):
    tx = rp.profile.load("lte/downlink", n_rb=6, pci=77).tx()
    outs = [tx(frames=10*frames, rate=14e3*128), tx.flush()]
    return np.concatenate([np.asarray(o.data) for o in outs if o is not None])

def test_a_scaled_shifted_copy_matches():
    ref = lte()
    x = np.concatenate((np.zeros(37), 0.5j*ref))
    r = rp.profile.compare(x, ref, profile="lte/downlink", n_rb=6)
    assert r.ok and r.lag == 37 and abs(r.gain - 0.5j) < 1e-4

def test_a_wrong_cell_is_named():
    ref = lte()
    x = ref.copy()
    at = 12*1920 + sum(128 + cp for cp in (10, 9, 9)) # subframe 12, symbol 3, past nothing of its prefix
    body = np.fft.fft(x[at + 9:at + 137])
    body[-5] += 6.0
    y = np.fft.ifft(body)
    x[at:at + 137] = np.concatenate((y[-9:], y))
    r = rp.profile.compare(x, ref, profile="lte/downlink", n_rb=6)
    assert not r.ok and r.differ == [12]
    assert [(l, k) for l, k, _ in r.symbols(12)] == [(3, [-5])]
    assert "symbol 3" in r.text() and "-5" in r.text()

def test_a_wrong_frame_does_not_move_the_gain():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=4000) + 1j*rng.normal(size=4000)
    x = ref.copy()
    x[1000:1100] *= 3
    r = rp.profile.compare(x, ref, frame=100)
    assert r.differ == [10] and abs(r.gain - 1) < 1e-9

def test_lengths_that_differ():
    ref = np.exp(1j*np.arange(1000)**2/300)
    r = rp.profile.compare(ref[:900], ref, frame=100)
    assert not r.ok and not r.differ and r.rest == (0, 100)

def test_parameters_without_a_profile():
    with pytest.raises(ValueError, match="no profile"):
        rp.profile.compare(np.ones(10), np.ones(10), n_rb=6)

# ---- in frequency

def band(seed, n=200_000, width=0.25):
    """Noise-like data in the middle `width` of the band, over a floor"""
    rng = np.random.default_rng(seed)
    X = np.fft.fft(rng.normal(size=n) + 1j*rng.normal(size=n))
    f = np.fft.fftfreq(n)
    return np.fft.ifft(X*np.where(np.abs(f) < width/2, 1.0, 1e-4))

def test_the_same_spectrum_of_other_data():
    s = rp.profile.compare(band(1), 3*band(2), Fs=1e6).spectrum
    assert not s.bands and not s.lines
    assert "the same" in s.text()

# What a transmit or receive chain does to a signal is not a difference

@pytest.mark.parametrize("offset", [37.0, 2500.0, -40e3])
def test_a_carrier_offset_is_not_a_difference(offset):
    ref = band(1)
    x = ref*np.exp(2j*np.pi*offset/1e6*np.arange(len(ref)) + 0.7j)
    r = rp.profile.compare(x, ref, Fs=1e6)
    assert r.ok and "the same" in r.text()

def test_lo_leakage_is_not_a_difference():
    ref = band(1)
    x = ref*np.exp(2j*np.pi*2.5e-3*np.arange(len(ref))) + 0.4*np.std(ref)
    r = rp.profile.compare(x, ref, Fs=1e6)
    assert r.ok and not r.spectrum.lines

def test_a_spur_outside_the_band_is_not_the_signal():
    ref = band(1)
    s = rp.profile.compare(ref + 0.05*np.std(ref)*np.exp(2j*np.pi*0.3*np.arange(len(ref))), ref, Fs=1e6).spectrum
    assert not s.lines and not s.bands and "the same" in s.text()

def test_a_spur_outside_the_band_is_not_a_frame_error():
    ref = band(1)
    r = rp.profile.compare(ref + 0.05*np.std(ref)*np.exp(2j*np.pi*0.3*np.arange(len(ref))), ref, Fs=1e6, tol=0.02)
    assert r.ok

def test_a_noise_floor_is_not_bandwidth():
    ref = band(1)
    rng = np.random.default_rng(5)
    x = ref + 0.06*np.std(ref)*(rng.normal(size=len(ref)) + 1j*rng.normal(size=len(ref)))
    s = rp.profile.compare(x, ref, Fs=1e6).spectrum
    assert "occupies" not in s.text() and not s.bands

# What is the signal's is

@pytest.mark.parametrize("offset", [0.0, 2500.0])
def test_iq_swapped_is_said(offset):
    ref = band(1)*np.exp(2j*np.pi*0.2*np.arange(200_000))
    r = rp.profile.compare(np.conj(ref*np.exp(2j*np.pi*offset/1e6*np.arange(len(ref)))), ref, Fs=1e6)
    assert not r.ok and r.spectrum.conjugate and not r.differ # (the frames themselves match, the right way round)
    assert "I and Q swapped" in r.text()

def test_a_line_in_the_band_the_reference_has_not():
    ref = band(1)
    s = rp.profile.compare(ref + 0.6*np.std(ref)*np.exp(2j*np.pi*0.07*np.arange(len(ref))), ref, Fs=1e6).spectrum
    assert len(s.lines) == 1 and abs(s.lines[0][0] - 70e3) < 4e3 and s.lines[0][1] > 10
    assert "a line at +70" in s.text()

def test_a_band_that_is_down():
    ref = band(1)
    f = np.fft.fftfreq(len(ref))
    x = np.fft.ifft(np.fft.fft(ref)*np.where((f > 0.04) & (f < 0.1), 0.35, 1.0))
    s = rp.profile.compare(x, ref, Fs=1e6).spectrum
    a, b, v = s.bands[0]
    assert abs(a - 40e3) < 8e3 and abs(b - 100e3) < 8e3 and -11 < v < -6
    assert "less than the reference" in s.text()

def test_a_wider_signal():
    s = rp.profile.compare(band(1, width=0.35), band(2, width=0.25), Fs=1e6).spectrum
    (lo, hi), (rlo, rhi) = s.occupied
    assert abs(hi - lo - 350e3) < 10e3 and abs(rhi - rlo - 250e3) < 10e3 and "it occupies" in s.text()

def test_without_a_sample_rate_frequencies_are_parts_of_it():
    t = rp.profile.compare(band(1, width=0.35), band(2, width=0.25)).text()
    assert "occupies 35" in t and "give --fs" in t

# ---- the two ends' sample clocks

def reclocked(x, extra):
    """x sampled by a clock that gives `extra` more samples in its length (x is periodic: exact)"""
    n = len(x)
    X = np.fft.fftshift(np.fft.fft(x))
    m = n + extra
    Y = X[-m//2 + n//2:][:m] if extra < 0 else np.pad(X, (extra//2, extra - extra//2))
    return np.fft.ifft(np.fft.ifftshift(Y))*m/n

@pytest.mark.parametrize("extra", [4, -4, 20])  # 20, -20 and 100 ppm
def test_a_sample_clock_offset_is_not_a_difference(extra):
    ref = band(1)
    r = rp.profile.compare(reclocked(ref, extra), ref, Fs=1e6)
    assert r.ok, r.text()

def test_a_fraction_of_a_sample_of_delay_is_not_a_difference():
    ref = band(1)
    x = np.fft.ifft(np.fft.fft(ref)*np.exp(-2j*np.pi*np.fft.fftfreq(len(ref))*0.37))
    r = rp.profile.compare(x, ref, Fs=1e6)
    assert r.ok, r.text()

def test_everything_a_radio_does_at_once():
    ref = band(1)
    x = reclocked(ref, -8)
    x = 0.4*np.exp(2j)*x*np.exp(2j*np.pi*2.5e-3*np.arange(len(x))) + 0.1*np.std(ref)
    r = rp.profile.compare(np.concatenate((np.zeros(731), x)), ref, Fs=1e6)
    assert r.ok, r.text()

def test_a_wrong_stretch_is_still_found_under_a_clock_offset():
    ref = band(1)
    bad = ref.copy()
    bad[101_000:101_400] = band(7)[:400]
    r = rp.profile.compare(reclocked(bad, 10), ref, Fs=1e6)
    assert r.differ == [50], r.text() # (frames of 2000 samples)
