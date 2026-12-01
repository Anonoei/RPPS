"""rpps.sync.rolloff: the roll-off by the pulse's shape, among those a signal may have"""
import numpy as np
import pytest

from rpps.signal.filters import rrc_pulse
from rpps.sync.acquire import candidates
from rpps.sync.rolloff import fit_rolloff

BETAS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.35)
SPS = 5.3

def signal(rng, beta, mod="qpsk", symbols=8300, esn0=8.0, cfo=1e-4, channel=None):
    """RRC symbols at SPS samples each, offset by `cfo` cycles a sample, through a channel filter, in noise"""
    pts = candidates([mod])[mod]
    up, span = 8, 12
    u = np.zeros(symbols*up, complex)
    u[::up] = pts[rng.integers(0, len(pts), symbols)]
    w = np.convolve(u, rrc_pulse(np.arange(-span*up, span*up + 1)/up, beta), "same")
    t = np.arange(0, symbols*up - up, up/SPS) + 0.37
    x = np.interp(t, np.arange(len(w)), w.real) + 1j*np.interp(t, np.arange(len(w)), w.imag)
    x = x*np.exp(1j*(2*np.pi*cfo*np.arange(len(x)) + 0.7))
    var = np.mean(np.abs(x)**2)*SPS/10**(esn0/10)
    x = x + np.sqrt(var/2)*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    if channel == "edge": # a steep filter right at the signal's edge
        n = np.arange(101) - 50
        cut = (1 + beta)/2/SPS
        h = 2*cut*np.sinc(2*cut*n)*np.hamming(101)
        x = np.convolve(x, h/h.sum(), "same")
    elif channel == "echo": # ripple: a -17 dB echo 0.7 symbols late
        d = int(round(0.7*SPS))
        x[d:] += 0.14*np.exp(1j)*x[:-d].copy()
    return x.astype(np.complex64)

@pytest.mark.parametrize("channel", [None, "edge", "echo"])
@pytest.mark.parametrize("mod", ["qpsk", "8psk"])
def test_the_roll_off_sent_is_picked(channel, mod):
    for seed in range(3):
        for beta in BETAS:
            x = signal(np.random.default_rng(seed), beta, mod, esn0=8.0 if mod == "qpsk" else 12.0, channel=channel)
            assert fit_rolloff(x, SPS, 1.0, mod, BETAS) == beta, (seed, beta)

def test_a_carrier_offset_and_a_rate_a_little_off(rng):
    for beta in (0.05, 0.2, 0.35):
        x = signal(rng, beta, cfo=0.08/SPS)
        assert fit_rolloff(x, SPS, 1.0002, "qpsk", BETAS) == beta

def test_each_roll_off_has_one_filter_however_the_signal_is_sampled(rng):
    from rpps.sync import rolloff
    rolloff._bank.cache_clear()
    for symbols in (3000, 4000):
        assert fit_rolloff(signal(rng, 0.2, symbols=symbols), SPS, 1.0, "qpsk", BETAS) == 0.2
    assert rolloff._bank.cache_info().misses == len(BETAS)

def test_it_picks_among_the_ones_given(rng):
    x = signal(rng, 0.35)
    assert fit_rolloff(x, SPS, 1.0, "qpsk", [0.2, 0.35]) == 0.35
    assert fit_rolloff(x, SPS, 1.0, "qpsk", [0.2]) == 0.2

@pytest.mark.parametrize("args", [dict(mod=None), dict(baud=0.0), dict(betas=[]), dict(n=200), dict(n=0)])
def test_nothing_to_fit_gives_none(rng, args):
    x = signal(rng, 0.35, symbols=600)[:args.pop("n", None)]
    given = {"Fs": SPS, "baud": 1.0, "mod": "qpsk", "betas": [0.2, 0.35], **args}
    assert fit_rolloff(x, **given) is None

def test_silence_gives_none():
    assert fit_rolloff(np.zeros(20000, np.complex64), SPS, 1.0, "qpsk", [0.2, 0.35]) is None
