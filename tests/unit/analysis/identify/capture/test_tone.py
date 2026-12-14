"""A strong tone on a signal: read with the tones cancelled, and received that way"""
import numpy as np

import rpps as rp
from rpps import source
from rpps.analysis import identify

FS = 1e6
SPS = 8

def _capture(tone_db, n=30_000, esn0=17, offset=-1400.0, seed=1):
    """Shaped QPSK at FS/SPS baud, a tone `tone_db` of its power `offset` Hz off its centre"""
    rng = np.random.default_rng(seed)
    N = SPS*n
    up = np.zeros(N, complex)
    up[::SPS] = (rng.integers(0, 2, n)*2 - 1) + 1j*(rng.integers(0, 2, n)*2 - 1)
    f = np.abs(np.fft.fftfreq(N))*SPS
    x = np.fft.ifft(np.fft.fft(up)*np.sqrt(0.5*(1 + np.cos(np.pi/0.35*np.clip(f - 0.325, 0, 0.35)))))
    x = x/np.std(x) + 10**(tone_db/20)*np.exp(2j*np.pi*offset*np.arange(N)/FS)
    noise = rng.standard_normal(N) + 1j*rng.standard_normal(N)
    return (x + np.sqrt(SPS*10**(-esn0/10)/2)*noise).astype(np.complex64)

def test_a_tone_as_strong_as_half_the_signal():
    x = _capture(-3)
    found, = identify.signals(source.Memory(x, Fs=FS), blind=False, seconds=len(x)/FS)
    assert found.det.mod == "qpsk" and abs(found.det.baud - FS/SPS) < 100
    steps, sps, why = found.symbol_steps()
    assert steps is not None, why
    assert {"sync": "cancel_tones"} in steps
    out = rp.profile.Profile("tone", {"steps": steps}).rx()(rp.Data(x, Fs=FS, sps=sps, flush=True))
    s = np.asarray(out.data)[2000:-100]
    s = s/np.sqrt(np.mean(np.abs(s)**2))
    s = s*np.exp(-1j*np.angle(np.mean(s**4))/4 + 1j*np.pi/4)  # (to the diagonals)
    ideal = (np.sign(s.real) + 1j*np.sign(s.imag))/np.sqrt(2)
    assert np.mean(np.abs(s - ideal)**2) < 0.05

def test_the_tones_of_an_fsk_are_its_own():
    rng = np.random.default_rng(2)
    bits = rng.integers(0, 2, 4000)
    phase = 2*np.pi*np.cumsum(np.repeat((2*bits - 1)*10_000.0, 50))/FS  # (2-FSK, 20 kBd, tones 20 kHz apart)
    noise = rng.standard_normal(len(phase)) + 1j*rng.standard_normal(len(phase))
    x = (np.exp(1j*phase) + 0.05*noise).astype(np.complex64)
    for found in identify.signals(source.Memory(x, Fs=FS), blind=False, seconds=len(x)/FS):
        steps = found.symbol_steps()[0]
        assert found.tone is None and (steps is None or {"sync": "cancel_tones"} not in steps)
