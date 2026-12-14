"""The survey of a capture too short for its usual frames"""
import numpy as np
import pytest

from rpps import analysis


@pytest.mark.parametrize("n", [1024, 2048, 2500, 4096])
def test_a_band_in_a_short_capture_is_found(n):
    fs, f0, bw = 250e3, 20e3, 10e3
    rng = np.random.default_rng(0)
    X = np.fft.fft(rng.standard_normal(12500) + 1j*rng.standard_normal(12500))
    X[np.abs(np.fft.fftfreq(12500, 1/fs) - f0) > bw/2] = 0
    x = np.fft.ifft(X)
    x = x/np.std(x) + 0.1*(rng.standard_normal(12500) + 1j*rng.standard_normal(12500))
    found = analysis.survey(x[:n].astype(np.complex64), fs, baud=False, nested=False)
    assert any(abs(s.freq - f0) < bw for s in found)
