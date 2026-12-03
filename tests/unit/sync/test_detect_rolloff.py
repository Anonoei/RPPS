"""`detect` tries the standard roll-off nearest the spectrum's, any of settings.rate.ROLLOFFS"""
import numpy as np
import pytest

from rpps import sync
from rpps.signal.filters import rrc_pulse
from rpps.sync import acquire, settings

SPS = 4.0

def qpsk(beta, n=16384, snr=15, seed=0):
    rng = np.random.default_rng(seed)
    s = (rng.integers(0, 2, n)*2 - 1 + 1j*(rng.integers(0, 2, n)*2 - 1))/np.sqrt(2)
    L = int(SPS*8)
    h = rrc_pulse(np.arange(-L, L + 1)/SPS, beta)
    h /= np.sqrt(np.sum(h**2))
    up = np.zeros(int(n*SPS), complex)
    up[(np.arange(n)*SPS).astype(int)] = s
    x = np.convolve(up, h, "same")
    x += (rng.normal(size=len(x)) + 1j*rng.normal(size=len(x)))*np.sqrt(np.mean(np.abs(x)**2)/10**(snr/10)/2)
    return x.astype(np.complex64)

@pytest.mark.parametrize("beta", [0.1, 0.2, 0.3, 0.4, 0.5])
def test_the_matched_filter_is_the_spectrums_nearest_standard(beta):
    det = sync.detect(qpsk(beta), 1.0, ["qpsk"], baud=1/SPS)
    assert det.beta in settings.rate.ROLLOFFS
    assert abs(det.beta - beta) <= 0.05 + 1e-9

def test_a_short_spectrum_reading_high_does_not_decide_alone(monkeypatch):
    """On 2048 symbols the spectrum reads 0.35 as 0.5 or more in half the draws: the others are still tried"""
    seen = []
    real = acquire.track_timing
    monkeypatch.setattr(acquire, "find_rolloff", lambda *a, **k: (0.54, 0.1))
    monkeypatch.setattr(acquire, "track_timing", lambda x, sps, beta, *a, **k: (seen.append(beta), real(x, sps, beta, *a, **k))[1])
    det = sync.detect(qpsk(0.35, n=2048, snr=25), 1.0, ["qpsk"], baud=1/SPS)
    assert set(seen) == {*settings.acquire.BETAS, 0.5} and det.beta == 0.35

def test_without_a_spectrum_the_fixed_roll_offs_are_tried(monkeypatch):
    seen = []
    real = acquire.track_timing
    monkeypatch.setattr(acquire, "find_rolloff", lambda *a, **k: (None, None))
    monkeypatch.setattr(acquire, "track_timing", lambda x, sps, beta, *a, **k: (seen.append(beta), real(x, sps, beta, *a, **k))[1])
    sync.detect(qpsk(0.35), 1.0, ["qpsk"], baud=1/SPS)
    assert set(seen) == set(settings.acquire.BETAS)
