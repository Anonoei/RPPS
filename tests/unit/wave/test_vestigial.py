"""Vestigial sideband: rp.wave.VSB, the pilot's lock (rp.sync.ToneLock) and the matched filter"""
import numpy as np
import pytest

import rpps as rp

R = 1e6

def sent(rng, n, sps=2, pilot=1.25):
    a = 2.0*rng.integers(0, 8, n) - 7
    return a, (rp.Data(a.astype(np.complex64), Fs=R, sps=1, flush=True) + rp.wave.VSB(sps, pilot=pilot))

def test_one_sideband_and_its_vestige(rng):
    _, x = sent(rng, 1 << 14)
    assert (x.Fs, x.sps) == (2*R, 2)
    y = np.asarray(x.data)
    P = np.abs(np.fft.fft(y[:1 << 15]*np.hanning(1 << 15)))**2
    f = np.fft.fftfreq(1 << 15, 1/(2*R))
    inside = P[np.abs(f) < 0.22*R].mean()
    assert P[np.abs(f) > 0.3*R].mean() < 1e-3*inside # R/4 (1 + rolloff) either side of the centre
    line = np.argmax(P)
    assert abs(f[line] + R/4) < 2*R/(1 << 15) # the pilot at the carrier

def test_the_real_part_gives_the_symbols_back(rng):
    a, x = sent(rng, 40000)
    got = x + rp.sync.ToneLock(-0.25, unit="baud", win=4096) + rp.wave.VSBMatched()
    delay = 64 + 32 # symbols: the two filters' spans
    y = np.asarray(got.data).real[2*delay::2]
    n = len(y) - 100
    err = y[2000:n] - a[2000:n] - 1.25
    assert np.sqrt(np.mean(err**2)) < 0.15 # (truncated pulses; 21 is the symbols' power)

def test_the_pilot_is_searched_for_when_the_signal_starts(rng):
    _, x = sent(rng, 60000)
    s = np.asarray(x.data)
    f = 3000.0
    s = np.concatenate((np.zeros(30000), s*np.exp(2j*np.pi*f/(2*R)*np.arange(len(s))))).astype(np.complex64)
    s += (0.2*(rng.standard_normal(len(s)) + 1j*rng.standard_normal(len(s)))).astype(np.complex64)
    out = []
    for cut in (len(s), 7001):
        lock = rp.sync.ToneLock(-0.25, unit="baud", search=0.01, acquire=16384, win=4096)
        st, parts = None, []
        for i in range(0, len(s), cut):
            d = rp.Data(s[i:i + cut], Fs=2*R, sps=2, flush=i + cut >= len(s), stream=st)
            st = d.stream
            parts.append((d + lock).data)
        out.append(np.concatenate(parts))
        assert abs(st.states[lock].freq*2*R/(2*np.pi) - (f - R/4)) < 100
    assert len(out[0]) == len(s) and np.allclose(out[0], out[1], atol=1e-4)

def test_transmitting_takes_a_whole_number_of_samples():
    with pytest.raises(ValueError):
        rp.Data(np.ones(10, np.complex64), Fs=R, sps=1) + rp.wave.VSB(1.5)
