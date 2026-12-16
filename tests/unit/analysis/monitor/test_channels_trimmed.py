"""trimmed: a channel without its quiet, the bursts kept whole"""
import numpy as np

from rpps.analysis.monitor.channels import trimmed

Fs = 1e6

def noise(n, rng, power=1.0):
    return np.sqrt(power/2)*(rng.standard_normal(n) + 1j*rng.standard_normal(n)).astype(np.complex64)

def bursts(rng, starts, length, total):
    y = noise(total, rng)
    for a in starts:
        y[a:a + length] += 4*np.exp(2j*np.pi*0.05*np.arange(length)).astype(np.complex64)
    return y

def test_the_quiet_between_bursts_is_cut_and_each_burst_kept():
    rng = np.random.default_rng(0)
    y = bursts(rng, (100_000, 400_000, 800_000), 10_000, 1_000_000)
    z = trimmed(y, Fs)
    assert len(z) < 0.15*len(y)
    for a in (100_000, 400_000, 800_000):
        burst = y[a:a + 10_000]
        assert any(np.array_equal(z[i:i + 10_000], burst) for i in range(len(z) - 9_999)) # (whole, and only moved)

def test_a_signal_on_most_of_the_time_is_whole():
    rng = np.random.default_rng(1)
    y = bursts(rng, (0, 300_000), 250_000, 600_000)
    assert trimmed(y, Fs) is y

def test_noise_alone_is_whole():
    y = noise(1 << 18, np.random.default_rng(2))
    assert len(trimmed(y, Fs)) == len(y)
