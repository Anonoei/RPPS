"""sync.CancelTones: tones estimated and subtracted from samples"""
import numpy as np
import pytest

import rpps as rp

FS = 1e6

def _band(n, seed=0, sps=4, beta=0.35, snr=30):
    """The wanted signal: shaped QPSK at unit power over a noise floor"""
    rng = np.random.default_rng(seed)
    up = np.zeros(n, complex)
    k = len(up[::sps])
    up[::sps] = (rng.integers(0, 2, k)*2 - 1) + 1j*(rng.integers(0, 2, k)*2 - 1)
    f = np.abs(np.fft.fftfreq(n))*sps
    roll = np.sqrt(0.5*(1 + np.cos(np.pi/beta*np.clip(f - (1 - beta)/2, 0, beta))))
    x = np.fft.ifft(np.fft.fft(up)*roll)
    noise = rng.standard_normal(n) + 1j*rng.standard_normal(n)
    return (x/np.std(x) + 10**(-snr/20)*noise/np.sqrt(2)).astype(np.complex64)

def _tone(n, freq, level, phase=0.7):
    return (level*np.exp(1j*(2*np.pi*freq*np.arange(n)/FS + phase))).astype(np.complex64)

def _run(x, **kwargs):
    return np.asarray((rp.Data(x, Fs=FS, flush=True) + rp.sync.CancelTones(**kwargs)).data)

def _error(got, want):
    return np.mean(np.abs(got - want)**2)/np.mean(np.abs(want)**2)

@pytest.mark.parametrize("seed", range(3))
def test_tones_come_off_and_the_signal_stays(seed):
    n = 1 << 15
    x = _band(n, seed)
    y = x + _tone(n, 3141.0, 1.0) + _tone(n, -41234.5, 0.7)
    out = _run(y)
    assert _error(y, x) > 1.4
    assert _error(out, x) < 0.02
    est = rp.Data(y, Fs=FS, flush=True) + rp.sync.CancelTones()
    found = sorted(est.stream.est["tones"]["freq"])
    assert np.allclose(found, [-41234.5, 3141.0], atol=20)

def test_samples_with_no_tone_go_out_as_they_came():
    x = _band(1 << 15)
    assert np.array_equal(_run(x), x)

def test_a_real_signal():
    n = 1 << 15
    x = _band(n).real.astype(np.float32)
    out = _run(x + 2*np.cos(2*np.pi*20_000*np.arange(n)/FS).astype(np.float32))
    assert out.dtype == np.float32
    assert _error(out, x) < 0.05

def test_the_band_and_the_count():
    n = 1 << 15
    x = _band(n)
    inside, outside = _tone(n, 5000.0, 1.0), _tone(n, -60_000.0, 1.0)
    out = _run(x + inside + outside, band=(0, 10e3))
    assert _error(out, x + outside) < 0.02
    out = _run(x + 2*inside + outside, count=1)
    assert _error(out, x + outside) < 0.02

@pytest.mark.parametrize("cut", [1, 63, 1000, 8192, 10_001])
def test_the_output_does_not_depend_on_the_blocks(cut):
    n = 20_000 if cut > 1 else 8300
    y = _band(n) + _tone(n, 3141.0, 1.0)
    stage, stream = rp.sync.CancelTones(), None
    out, d = [], None
    for a in range(0, n, cut):
        d = rp.Data(y[a:a + cut], Fs=FS, flush=a + cut >= n, stream=stream)
        d = d + stage
        stream = d.stream
        out.append(np.asarray(d.data))
    assert np.array_equal(np.concatenate(out), _run(y))

def test_a_tail_too_short_to_estimate_and_nothing_at_all():
    assert len(_run(np.zeros(0, np.complex64))) == 0
    y = _band(8192 + 10) + _tone(8192 + 10, 3141.0, 1.0)
    out = _run(y)
    assert len(out) == len(y) and np.array_equal(out[-10:], y[-10:])

def test_what_it_refuses():
    with pytest.raises(ValueError):
        rp.sync.CancelTones(count=0)
    with pytest.raises(ValueError):
        rp.sync.CancelTones(win=32)

def test_as_a_profile_step():
    y = _band(8192) + _tone(8192, 3141.0, 1.0)
    p = rp.profile.Profile("t", {"steps": [{"sync": "cancel_tones", "count": 1}]})
    got = p.rx()(rp.Data(y, Fs=FS, flush=True))
    assert np.array_equal(np.asarray(got.data), _run(y, count=1))
