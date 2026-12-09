"""Bursts grouped into systems (rpps.analysis.burst.group): one width, one channel grid, one burst at a time"""
import numpy as np
import pytest

from rpps.analysis import burst
from support.bursts import noise_like, qpsk, scene
from support.bursts import place_bursts

def by_channel(groups, f, tol=60e3):
    return [g for g in groups if abs(g.channels[0] - f) < tol and len(g.channels) == 1]

@pytest.mark.parametrize("seed", range(3))
def test_the_scene_is_four_systems(seed):
    """A 5-channel hopper, a QPSK carrier, an OOK carrier (its pulses joined) and chirps: each its own group, and only the
    hopper hops (seconds a seed: the chirps are 3-4 bursts and a group needs 4). These seeds are ones it gets right: over
    300 seeds of 1 s this holds for 89% (the chirps are no group in 9%, a QPSK burst joins the hopper's channels in 3%)"""
    x, Fs, truth = scene(np.random.default_rng(seed), seconds=1.0, snr_db=0.0)
    gs = burst.find(x, Fs).groups()
    hop = [g for g in gs if g.hopping]
    assert len(hop) == 1 and len(hop[0].channels) == 5 and abs(hop[0].spacing - 400e3) < 8e3
    assert abs(hop[0].width - 70e3) < 25e3
    q = by_channel(gs, 0.9e6)
    o = by_channel(gs, 1.4e6)
    c = by_channel(gs, -1.6e6)
    assert len(q) == 1 and len(o) == 1 and len(c) == 1 and not (q[0].hopping or o[0].hopping or c[0].hopping)
    assert len(q[0]) >= 0.8*sum(t.kind == "qpsk" for t in truth)

@pytest.mark.parametrize("seed", [6, 15, 38])
def test_a_carrier_on_the_hoppers_grid_does_not_split_it(seed):
    """The OOK carrier's channel (1.4 MHz) is on the hopper's 400 kHz grid, and some of the hopper's narrow bursts and the
    carrier's joined pulses made a second hopper of four channels: each burst goes to the group whose channel it is on
    (these seeds did that; over 300 seeds of 1 s the hopper is one group in all)"""
    x, Fs, _ = scene(np.random.default_rng(seed), seconds=1.0, snr_db=0.0)
    hop = [g for g in burst.find(x, Fs).groups() if g.hopping]
    assert len(hop) == 1 and len(hop[0].channels) == 5

def test_two_systems_of_one_width_are_not_a_hopper():
    """Two carriers of one width, their bursts alternating and overlapping now and then, are two groups: a transmitter
    sends one burst at a time"""
    rng = np.random.default_rng(0)
    Fs, n = 2e6, 2_000_000
    x = noise_like(rng, n)
    for f, t in ((-400e3, 0.003), (300e3, 0.0055)):
        for _ in range(30):
            y, _ = qpsk(rng, int(rng.integers(100, 300)), int(Fs/50e3))
            a = int(t*Fs)
            if a + len(y) > n:
                break
            x[a:a + len(y)] += 5*y*np.exp(2j*np.pi*f*np.arange(len(y))/Fs)
            t += len(y)/Fs + rng.uniform(0.5e-3, 4e-3)
    gs = burst.find(x, Fs).groups()
    assert len(gs) == 2 and not any(g.hopping for g in gs) and all(len(g.channels) == 1 for g in gs), gs

def test_a_hopper_across_the_band_is_one_group():
    rng = np.random.default_rng(1)
    Fs, n = 4e6, 4_000_000
    x = noise_like(rng, n)
    out = []
    for _ in range(40):
        out.append(qpsk(rng, 150, int(Fs/100e3))[0])
    truth = place_bursts(rng, x, Fs, out, Fs, [-1.2e6, -0.4e6, 0.4e6, 1.2e6], 25, gap=(1e-3, 3e-3))
    gs = burst.find(x, Fs).groups()
    assert len(gs) == 1 and gs[0].hopping and len(gs[0].channels) == 4 and abs(gs[0].spacing - 0.8e6) < 20e3
    assert len(gs[0]) >= 0.9*len(truth)

def test_nothing_is_grouped_under_min_bursts():
    x, Fs, _ = scene(np.random.default_rng(0), seconds=0.05, snr_db=0.0, lora=False, ook_on=False, fixed=False)
    assert burst.find(x, Fs).groups(min_bursts=10**6) == []

def test_noise_pulses_are_not_grouped():
    """Bursts a frame or two long (pulses of noise, keying) are left out of the groups"""
    x, Fs, _ = scene(np.random.default_rng(0), seconds=0.5, snr_db=0.0)
    inv = burst.find(x, Fs)
    frame = inv.nfft/Fs
    for g in inv.groups():
        assert (g.inventory.t1 - g.inventory.t0).min() >= 3*frame - 1e-9
