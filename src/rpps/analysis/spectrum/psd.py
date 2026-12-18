import numpy as np

from ...math.fft import fft
from ...signal.filters.impl import gaussian


def psd(samps, Fs: float = 1, vbw_hz=None):
    """Perform Power Spectral Density"""
    N = len(samps)
    y = np.abs(fft(samps))**2 / (N*Fs)
    y = np.fft.fftshift(10.0*np.log10(y + 1e-30)) # (a silent block: -300 dB, not -inf)
    if vbw_hz is not None:
        smooth = vbw_calc(N, Fs, vbw_hz)
        y = vbw(y, smooth)
    return y

def vbw_calc(N: int, Fs: float, vbw_hz: float):
    """Convert Hz to gaussian sigma"""
    return vbw_hz/(Fs / N)

def vbw(samps, smooth: float):
    """Perform gaussian smoothing"""
    return gaussian.gaussian(samps, gaussian.fwhm2sigma(smooth))
