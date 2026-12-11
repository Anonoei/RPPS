"""Short broadband noise is not a signal: the survey boxes it over the band, the monitor leaves it out"""
import numpy as np

from rpps.analysis.monitor.monitor import _clicks
from rpps.analysis.spectrum.boxes import Finder

FS = 2.4e6

def _boxes(seed, carrier=False):
    """Noise with 1 ms of 10 dB more of it every 30 ms (carrier: and a 300 kHz burst of 20 ms, twice a second, at
    -350 kHz): the survey at each step"""
    rng = np.random.default_rng(seed)
    n = int((2 if carrier else 1)*FS)
    x = (rng.standard_normal(n) + 1j*rng.standard_normal(n)).astype(np.complex64)
    if carrier:
        m = int(0.02*FS)
        f = np.fft.fftfreq(m, 1/FS)
        for a in range(5000, n - m, int(0.5*FS)):
            X = (rng.standard_normal(m) + 1j*rng.standard_normal(m))*(np.abs(f) < 150e3)
            y = np.fft.ifft(X)
            x[a:a + m] += (1.6*y/np.std(y))*np.exp(-2j*np.pi*350e3*np.arange(m)/FS)
    for a in range(1000, n - 2400, int(0.03*FS)):
        x[a:a + 2400] *= 3.1
    finder = Finder(FS, nfft=4096, frames=256, hold=0.0)
    return [sv for a in range(0, n, 240000) if (sv := finder.step(x[a:a + 240000])) is not None]

flat = lambda bursts: 0.0 # (the band no higher: the tests of what spans it)

def _left(sv):
    clicks = _clicks(sv, FS, flat)
    return [b for b in sv if not any(b is c for c in clicks)]

def test_clicks_over_the_band_are_not_signals():
    for seed in range(3):
        looks = _boxes(seed)
        assert any(b.width > 0.9*FS for sv in looks for b in sv) # (as the finder reads them)
        assert not [b for sv in looks for b in _left(sv)]

def test_what_is_left_of_a_click_beside_a_signal_goes_too():
    for seed in range(3):
        looks = _boxes(seed, carrier=True)
        left = [b for sv in looks for b in _left(sv)]
        assert any(abs(b.mid + 350e3) < 100e3 for b in left) # (the signal stays)
        assert not [b for b in left if b.width > 500e3], left

def test_signals_are_not_clicks():
    def box(lo, hi, snr=3.0, bursts=((0.0, 1e-3),)):
        return type("Box", (), {"lo": lo, "hi": hi, "width": hi - lo, "snr": snr, "bursts": list(bursts), "over": None})()
    band = box(-1.15e6, 1.15e6)
    assert _clicks([band], FS, flat) == [band]
    assert not _clicks([box(-0.96e6, 0.96e6)], FS, flat) # (narrower than the band)
    assert not _clicks([box(-1.15e6, 1.15e6, snr=15.0)], FS, flat)
    assert not _clicks([box(-1.15e6, 1.15e6, bursts=())], FS, flat)
    assert not _clicks([box(-1.15e6, -1.0e6), box(1.0e6, 1.15e6)], FS, flat) # (two at the ends: little of it theirs)
    assert not _clicks([box(-1.15e6, -0.1e6), box(0.1e6, 1.15e6, bursts=((0.5, 0.501),))], FS, flat) # (not together)

def test_what_stands_no_higher_than_the_whole_band_does_is_part_of_it():
    rng = np.random.default_rng(1)
    x = (rng.standard_normal(int(FS)) + 1j*rng.standard_normal(int(FS))).astype(np.complex64)
    x[int(0.9*FS):int(0.92*FS)] *= 3.0 # (all of the band: nine times the noise's power)
    f = Finder(FS, nfft=4096, frames=256, hold=0.0)
    f.step(x[-f.need():])
    t0 = f.made*f.hop/FS - 1.0 # (the finder's time: of its own frames)
    here = [(t0 + 0.9, t0 + 0.92)]
    up = f.band_rise(here)
    assert 4.0 < up < 12.0 and f.band_rise([(t0 + 0.95, t0 + 0.97)]) < 0.2

    def box(snr, over=None):
        return type("Box", (), {"lo": 0.0, "hi": 5e5, "width": 5e5, "snr": snr, "bursts": here, "over": over})()
    part, signal, on_another = box(10*np.log10(up)), box(30.0), box(0.0, over=object())
    assert _clicks([part, signal, on_another], FS, f.band_rise) == [part]
