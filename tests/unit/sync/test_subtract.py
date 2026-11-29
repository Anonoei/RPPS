"""Decode and subtract (rpps.sync.cancel, successive)"""
import numpy as np
import pytest

import rpps as rp
from support.signals import shaped

QPSK = np.exp(1j*np.pi/4*np.array([1, 3, 5, 7]))

def power(x):
    return float(np.mean(np.abs(x)**2))

def delayed(x, d):
    f = np.fft.fftfreq(len(x))
    return np.fft.ifft(np.fft.fft(x)*np.exp(-2j*np.pi*f*d))

def scene(rng, n=800, sps=4, delay=137.37, cfo=3e-4, gain=1.7*np.exp(2.1j), noise=1e-3):
    ref = shaped(rng, QPSK, n, sps)[0].astype(complex)
    ref = np.concatenate((np.zeros(40), ref, np.zeros(40)))
    y = np.zeros(len(ref) + 400, complex)
    y[:len(ref)] = ref
    whole = int(delay)
    y = delayed(y, delay)*gain*np.exp(2j*np.pi*cfo*(np.arange(len(y)) - delay))
    w = np.sqrt(noise*power(ref)/2)*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))
    return ref, y, w, whole

def test_cancel_finds_delay_frequency_and_amplitude(rng):
    ref, y, w, _ = scene(rng)
    c = rp.sync.cancel(y + w, ref, start=133, search=10, cfo=0.0, cfo_span=1e-3)
    assert abs(c.start - 137.37) < 0.01 and abs(c.cfo - 3e-4) < 2e-6
    assert abs(c.gain - 1.7*np.exp(2.1j)) < 0.02
    assert power(c.residual - w) < 0.05*power(w) # What is left is the noise, near enough
    assert c.removed > 0.99

def test_cancel_without_search_and_cut_frames(rng):
    ref, y, w, _ = scene(rng)
    c = rp.sync.cancel((y + w)[500:], ref, start=137 - 500, cfo=3e-4)
    assert abs(c.start - (137.37 - 500)) < 0.02 and power(c.residual - w[500:]) < 0.1*power(w)
    c = rp.sync.cancel((y + w)[:2000], ref, start=137, cfo=3e-4)
    assert abs(c.start - 137.37) < 0.02 and power(c.residual - w[:2000]) < 0.1*power(w)
    assert c.residual.dtype == y.dtype

def test_a_window_follows_a_drifting_amplitude(rng):
    ref, y, w, _ = scene(rng, n=2000, cfo=0.0)
    n = np.arange(len(y))
    y = y*(1 + 0.4*np.sin(2*np.pi*n/6000))*np.exp(1j*0.8*np.sin(2*np.pi*n/5000))
    still = rp.sync.cancel(y + w, ref, start=137, search=3)
    moving = rp.sync.cancel(y + w, ref, start=137, search=3, window=400)
    assert power(moving.residual) < 0.1*power(still.residual)
    assert power(moving.residual - w) < power(w)

def test_a_weak_signal_comes_out_from_under_a_strong_one(rng):
    sps, n = 4, 600
    strong, a = shaped(rng, QPSK, n, sps)
    weak, b = shaped(rng, QPSK, n, sps)
    y = 5*strong*np.exp(0.4j) + weak*np.exp(2j*np.pi*0.0001*np.arange(len(weak)))
    y = y + 0.02*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))
    known = {"strong": strong, "weak": weak}
    left = ["strong", "weak"]
    def find(residual):
        if not left:
            return None
        name = left.pop(0)
        return name, known[name], {"search": 2, "cfo_span": 5e-4}
    found, residual = rp.sync.successive(y, find)
    assert [f[0] for f in found] == ["strong", "weak"]
    assert abs(found[1][1].cfo - 1e-4) < 5e-6 and abs(abs(found[1][1].gain) - 1) < 0.02
    assert power(residual) < 0.02*power(weak) # Both gone: the noise and the errors of the two estimates are left

def test_refusals():
    with pytest.raises(ValueError):
        rp.sync.cancel(np.ones(10), np.ones(4))
    with pytest.raises(ValueError):
        rp.sync.cancel(np.ones(10, complex), np.zeros(4))
    with pytest.raises(ValueError):
        rp.sync.cancel(np.ones(10, complex), np.ones(4), start=100)
