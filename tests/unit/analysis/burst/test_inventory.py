"""The burst inventory (rpps.analysis.burst.find): every burst of a capture, in time and frequency, and the same under any
cut into blocks"""
import sys

import numpy as np
import pytest

from rpps.analysis import burst, settings
from support.bursts import scene


def hits(inv, truth, kind):
    """(found, of) truth bursts of `kind` that an inventory has: over half its time, at its frequency"""
    T = [t for t in truth if t.kind == kind]
    found = sum(bool(((np.minimum(inv.t1, t.t1) - np.maximum(inv.t0, t.t0) > 0.5*(t.t1 - t.t0))
                      & (np.abs(inv.freq - t.freq) < t.width/2)).any()) for t in T)
    return found, len(T)

def noise(rng, n):
    return ((rng.standard_normal(n) + 1j*rng.standard_normal(n))*np.sqrt(0.5)).astype(np.complex64)

def test_the_scene_bursts_are_found():
    """Seeds 0 to 3 (0.3 s, 0 dB: 12 to 30 dB in a bin): at least 0.75 of each system's bursts are in the inventory. Measured
    over 300 seeds, in 75 sets of four: the worst set had hopper 0.87, QPSK 1.0, OOK 0.81 (as pulses joined; one seed alone 0.67),
    chirps 1.0, and 4 of the 75 OOK sets were under 0.85"""
    got = {"gfsk": [0, 0], "qpsk": [0, 0], "ook": [0, 0], "chirp": [0, 0]}
    for seed in range(4):
        x, Fs, truth = scene(np.random.default_rng(seed), seconds=0.3, snr_db=0.0)
        inv = burst.find(x, Fs).close_gaps(settings.burst.JOIN)
        for k in got:
            a, b = hits(inv, truth, k)
            got[k][0] += a
            got[k][1] += b
    assert all(a >= 0.75*b for a, b in got.values()), got

def test_any_cut_into_blocks_gives_the_same_bursts():
    x, Fs, _ = scene(np.random.default_rng(3), seconds=0.25, snr_db=0.0)
    whole = burst.find(x, Fs)
    rng = np.random.default_rng(0)
    for cuts in ([len(x)], [1, 0, 7, 1000, 99999], list(rng.integers(0, 70000, 40))):
        f, i = burst.BurstFinder(Fs), 0
        for n in cuts:
            f.step(x[i:i + int(n)])
            i += int(n)
        f.step(x[i:])
        f.close()
        got = f.inventory()
        assert len(got) == len(whole) and got.seconds == whole.seconds
        for k in ("t0", "t1", "freq", "width", "snr", "level", "artifact"):
            assert np.allclose(getattr(got, k)[np.argsort(got.t0, kind="stable")], getattr(whole, k)[np.argsort(whole.t0, kind="stable")]), k

def test_noise_alone_has_no_bursts():
    """1e-9 a cell, 4e6 cells a second: measured 0 over 10 seeds of 2 s"""
    for seed in range(3):
        assert len(burst.find(noise(np.random.default_rng(seed), 4_000_000), 4e6)) == 0

def test_a_burst_is_measured():
    """A tone-keyed burst of 3 ms at +250 kHz, 20 dB over the noise of a 31 kHz bin: its times to a frame, its frequency to
    a bin, its power in dBFS"""
    rng = np.random.default_rng(1)
    Fs, a, b = 2e6, 100_000, 106_000
    x = noise(rng, 400_000)
    amp = 10**(20/20)*np.sqrt(0.5*Fs/1e6/2)
    x[a:b] += np.exp(2j*np.pi*250e3*np.arange(b - a)/Fs).astype(np.complex64)*amp
    inv = burst.find(x, Fs, 100e6)
    assert len(inv) == 1
    assert abs(inv.t0[0] - a/Fs) < 3*inv.nfft/Fs and abs(inv.t1[0] - b/Fs) < 3*inv.nfft/Fs
    assert abs(inv.freq[0] - 250e3) < Fs/inv.nfft
    assert abs(inv.level[0] - 10*np.log10(amp**2 + 1)) < 1.0
    assert inv.mid[0] == pytest.approx(100e6 + inv.freq[0])

def test_a_long_burst_stays_one_burst():
    """A chirp train fills most of its bins for 180 ms: a floor taken from all frames would rise to it after a few segments
    (a burst of 25 ms), one from the quiet frames does not"""
    sys.path.insert(0, "tests")
    from support.bursts import chirps
    rng = np.random.default_rng(2)
    Fs = 1e6
    y, _ = chirps(rng, 9, 125e3, Fs, 36)
    x = noise(rng, int(Fs*0.4))
    x[20000:20000 + len(y)] += 3*np.repeat(y, 1)[:len(x) - 20000]
    inv = burst.find(x, Fs).close_gaps(settings.burst.JOIN)
    assert len(inv) == 1 and abs(inv.t1[0] - inv.t0[0] - len(y)/Fs) < 3e-3, inv.rows()

def test_the_radios_own_bursts_are_marked():
    """A tone at the center is the LO (CENTER), a burst at the band edge the anti-alias filter's (EDGE)"""
    rng = np.random.default_rng(4)
    Fs, n = 2e6, 400_000
    x = noise(rng, n)
    k = np.arange(10_000)
    x[100_000:110_000] += 4*np.exp(2j*np.pi*0.0*k).astype(np.complex64)
    x[200_000:210_000] += 4*np.exp(2j*np.pi*0.48*k).astype(np.complex64)
    x[300_000:310_000] += 4*np.exp(2j*np.pi*0.2*k).astype(np.complex64)
    inv = burst.find(x, Fs)
    art = [int(inv.artifact[np.argmin(np.abs(inv.freq - f))]) for f in (0.0, 0.48*Fs, 0.2*Fs)]
    assert art == [burst.inventory.CENTRE, burst.inventory.EDGE, 0], art

def test_a_carrier_that_stays_becomes_the_floor():
    """A carrier that comes on and stays is a burst for STUCK seconds, then its level is the bin's floor (a gain step, a
    station that stays on) and later bursts are measured against it"""
    rng = np.random.default_rng(5)
    Fs = 1e6
    x = noise(rng, int(Fs*3.0))
    k = np.arange(len(x))
    x += (3*np.exp(2j*np.pi*0.1*k)).astype(np.complex64)*(k > 0.2*Fs)
    inv = burst.find(x, Fs)
    assert len(inv) == 1 and abs(inv.t0[0] - 0.2) < 2e-3
    assert settings.burst.STUCK*0.9 < inv.t1[0] - inv.t0[0] < settings.burst.STUCK*1.5

def test_a_burst_in_the_first_segment_is_measured():
    """The first segment has no floor before it: a burst of under half of it is told from the quiet frames"""
    rng = np.random.default_rng(0)
    Fs = 2e6
    x = noise(rng, 400_000)
    x[2000:8000] += (3*np.exp(2j*np.pi*0.1*np.arange(6000))).astype(np.complex64)
    inv = burst.find(x, Fs)
    assert len(inv) == 1 and abs(inv.t0[0] - 1e-3) < 1e-4 and abs(inv.t1[0] - 4e-3) < 1e-4

def test_a_narrow_signal_gets_a_long_frame():
    from rpps.analysis.burst.inventory import frame_for
    assert frame_for(20e6, 100e3) is None
    n = frame_for(200e3, 100.0)
    assert n >= 2*200e3/100 and n & (n - 1) == 0
    rng = np.random.default_rng(1)
    Fs = 200e3
    x = noise(rng, int(Fs*3))
    x[int(0.5*Fs):int(1.5*Fs)] += (1.5*np.exp(2j*np.pi*20e3/Fs*np.arange(int(Fs)))).astype(np.complex64)
    inv = burst.find(x, Fs, nfft=n)
    assert len(inv) == 1 and abs(inv.freq[0] - 20e3) < 100 and abs(inv.t1[0] - inv.t0[0] - 1.0) < 0.1

def test_a_modulated_signal_at_the_centre_is_not_the_radios():
    """FSK some 3 bins wide at 0 Hz (a channel shifted there, or a transmitter on the tuning) is a signal: the LO is a
    tone, a bin wide"""
    rng = np.random.default_rng(6)
    Fs, sps = 1e6, 20
    x = noise(rng, 400_000)*0.06
    for a in range(20_000, 380_000, 30_000):
        bits = rng.integers(0, 2, 500)
        x[a:a + 500*sps] += np.exp(2j*np.pi*np.cumsum(np.repeat(2.0*bits - 1, sps)*25e3)/Fs).astype(np.complex64)
    inv = burst.find(x, Fs)
    on = np.abs(inv.freq) < 25e3
    assert on.sum() >= 10 and not (inv.artifact[on] == burst.inventory.CENTRE).any(), inv.rows()
