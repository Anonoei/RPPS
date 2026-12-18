"""rpps.sync.NoiseSquelch: an FM discriminator's noise silenced, a transmission kept whole, whatever the block cuts"""
import numpy as np
import pytest

import rpps as rp

SPS, DEV = 10, 0.25 # samples a symbol; radians a sample at a level of 1
PULSE = np.exp(-0.5*(np.arange(-2*SPS, 2*SPS + 1)/(np.sqrt(np.log(2))/np.pi*SPS))**2) # (Gaussian, BT 0.5)
PULSE /= PULSE.sum()

def discriminator(seed, snr_db=25.0):
    """Two bursts of 4FSK in a channel of noise (no carrier between them), through FMDemod: (output, [(start, end)]).
    The SNR is over the whole 48 kHz: the level above the band is -13 dB in a burst, +16 dB in the noise"""
    rng = np.random.default_rng(seed)
    x, spans = [np.zeros(3000, complex)], []
    for n in (400, 300):
        levels = np.repeat(rng.choice([-1.0, -1/3, 1/3, 1.0], n), SPS)
        levels = np.convolve(levels, PULSE, "same") # (shaped, as a radio's are: a rectangle's sidelobes are above the band)
        at = sum(map(len, x))
        x += [np.exp(1j*DEV*np.cumsum(levels)), np.zeros(2500, complex)]
        spans.append((at, at + n*SPS))
    x = np.concatenate(x)
    x = x + 10**(-snr_db/20)/np.sqrt(2)*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    y = rp.Data(x.astype(np.complex64), Fs=48000.0, sps=SPS) + rp.wave.FMDemod(1/DEV)
    return np.asarray(y.data), spans

def squelched(y, cuts):
    """The output, and the delay it says it adds [samples]"""
    out, stream, i, sq = [], None, 0, rp.sync.NoiseSquelch()
    for k, n in enumerate(cuts):
        d = rp.Data(y[i:i + n], Fs=48000.0, sps=SPS, stream=stream, flush=k == len(cuts) - 1)
        stream = d.stream
        o = d + sq
        out.append(np.asarray(o.data))
        i += n
    return np.concatenate(out), o.meta.delay*48000.0

@pytest.mark.parametrize("seed", range(4))
def test_noise_is_silenced_and_each_transmission_kept_whole(seed):
    y, spans = discriminator(seed)
    out, delay = squelched(y, [len(y)])
    lag = len(out) - len(y) # (the input delayed, the delay coming out at the end)
    assert lag > 0 and np.isclose(delay, lag)
    # Each burst passes from its first symbol's center to its last's, and noise a symbol from one does not (the edges
    # within 4 samples of the burst's, in 8 seeds)
    for a, b in spans:
        assert np.array_equal(out[a + SPS//2 + lag:b - SPS//2 + lag], y[a + SPS//2:b - SPS//2])
    keep = np.zeros(len(y), bool)
    for a, b in spans:
        keep[max(a - SPS, 0):b + SPS] = True
    assert not np.any(out[lag:][~keep])

def test_it_does_not_depend_on_the_block_cuts():
    y, _ = discriminator(7)
    ref, _ = squelched(y, [len(y)])
    for n in (1, 777, 4096):
        cuts = [n]*(len(y)//n) + ([len(y) % n] if len(y) % n else [])
        got, _ = squelched(y, cuts if n > 1 else [1]*2000 + [len(y) - 2000])
        assert np.array_equal(got, ref)

def test_a_click_is_silenced_where_the_carrier_comes_up_and_nowhere_else():
    """Inside a transmission a sample past the click level is the signal's, in noise or off frequency"""
    y, spans = discriminator(3)
    (a, b), _ = spans
    y = y.copy()
    edge, middle = a + 2*SPS, (a + b)//2
    y[edge] = y[middle] = 4.0
    out, delay = squelched(y, [len(y)])
    lag = len(out) - len(y)
    assert out[edge + lag] == 0 and out[middle + lag] == 4.0
