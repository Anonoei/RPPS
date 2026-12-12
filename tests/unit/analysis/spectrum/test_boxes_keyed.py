"""Pieces of one keyed signal are one box (rpps.analysis.survey.join.join_keyed)"""
import numpy as np
import pytest

from rpps.analysis.survey import find
from rpps.analysis.survey.join import join_keyed
from rpps.analysis.survey.types import Burst

Fs = 2.4e6

def fsk(rng, n, offset, deviation=17e3, baud=9600.0):
    """A burst of unshaped two-tone FSK: two lines, what is between them and their skirts"""
    bits = rng.integers(0, 2, int(n*baud/Fs) + 1)*2 - 1
    f = offset + deviation*bits[(np.arange(n)*baud/Fs).astype(int)]
    return np.exp(2j*np.pi*np.cumsum(f)/Fs)

def noise(rng, n):
    return (rng.standard_normal(n) + 1j*rng.standard_normal(n))*np.sqrt(0.5)

@pytest.mark.parametrize("seed", range(4))
def test_a_burst_of_two_tones_is_one_box(seed):
    rng = np.random.default_rng(seed)
    x = noise(rng, 1 << 19)
    n = int(0.02*Fs)
    x[100_000:100_000 + n] += 3*fsk(rng, n, 200e3)
    near = [s for s in find(x, Fs) if abs(s.mid - 200e3) < 150e3]
    assert len(near) == 1 and near[0].lo < 185e3 and near[0].hi > 215e3, [(s.lo, s.hi) for s in near]

def test_signals_on_at_other_times_stay_their_own():
    rng = np.random.default_rng(1)
    x = noise(rng, 1 << 19)
    n = int(0.02*Fs)
    x[50_000:50_000 + n] += 3*fsk(rng, n, 170e3)
    x[250_000:250_000 + n] += 3*fsk(rng, n, 250e3)
    assert len([s for s in find(x, Fs) if 100e3 < s.mid < 320e3]) == 2

def band(rng, n, offset, width):
    """A burst of noise `width` wide at unit power"""
    X = (rng.standard_normal(n) + 1j*rng.standard_normal(n))*(np.abs(np.fft.fftfreq(n, 1/Fs)) < width/2)
    x = np.fft.ifft(X)
    return x/np.std(x)*np.exp(2j*np.pi*offset*np.arange(n)/Fs)

@pytest.mark.parametrize("seed", range(3))
def test_a_strong_bursts_sidelobes_are_not_signals(seed):
    rng = np.random.default_rng(seed)
    x = noise(rng, 1 << 19)
    n = int(0.01*Fs)
    at = slice(100_000, 100_000 + n)
    x[at] += 17*band(rng, n, 300e3, 120e3)  # (about 37 dB in its band)
    for off in (180e3, 420e3):
        x[at] += 1.6*band(rng, n, off, 90e3) # (about 18 dB)
    near = [s for s in find(x, Fs) if 50e3 < s.mid < 550e3]
    assert len(near) == 1 and abs(near[0].mid - 300e3) < 20e3, near
    x[300_000:300_000 + n] += 1.6*band(rng, n, 440e3, 90e3) # (the same one at another time: a signal)
    assert any(abs(s.mid - 440e3) < 40e3 for s in find(x, Fs))

def box(lo, width, snr=12.0):
    s = Burst.__new__(Burst)
    s.lo, s.hi, s.mid, s.width, s.snr, s.holds, s.over = lo, lo + width, lo + width/2, width, snr, 0, None
    s.bursts = [(0.1, 0.101)]
    return s

def test_pieces_side_by_side_are_one():
    pieces = [box(f, 15e3) for f in (100e3, 120e3, 140e3, 160e3)]
    joined = join_keyed(pieces)
    assert len(joined) == 1 and (joined[0].lo, joined[0].hi) == (100e3, 175e3)

def test_what_is_not_one_signal_stays():
    scattered = [box(f, 8e3) for f in range(-1_000_000, 1_000_000, 100_000)] # (a click's: far apart)
    assert len(join_keyed(scattered)) == len(scattered)
    weak = [box(0.0, 50e3, 0.0), box(55e3, 50e3, -2.0)] # (switching together, barely over the noise)
    assert len(join_keyed(weak)) == 2
    wide = [box(0.0, 400e3), box(420e3, 400e3)] # (carriers, not a keyed radio's tones)
    assert len(join_keyed(wide)) == 2

def test_a_burst_cut_in_two_is_one_to_a_monitor():
    from rpps.analysis.survey.join import join_halves
    def box(lo, hi, snr=11.0, at=((0.0, 0.01),)):
        b = Burst((lo + hi)/2, hi - lo, 0.0, 1.0, snr, lo=lo, hi=hi)
        b.bursts = list(at)
        return b
    got = join_halves([box(-830e3, -715e3), box(-715e3, -571e3)])
    assert [(b.lo, b.hi) for b in got] == [(-830e3, -571e3)] and got[0].snr == pytest.approx(11.0)
    for other in (box(-715e3, -571e3, snr=17.0), box(-690e3, -571e3), box(-715e3, -571e3, at=((0.5, 0.51),)),
                  box(-715e3, -571e3, at=())):
        assert len(join_halves([box(-830e3, -715e3), other])) == 2, other
    # (pieces far under a burst on with them are about its skirts, not halves of one)
    assert len(join_halves([box(-830e3, -715e3), box(-715e3, -571e3), box(0.0, 200e3, snr=40.0)])) == 3


def test_the_tones_of_a_weak_fm_afsk_signal_are_one_box():
    """AX.25 on an FM channel at 8 dB a symbol, in a capture twice its audio rate: its tones stand apart over the floor, its
    skirts between them only over their sum. One box on it, where the tones alone are three (join_tones), over three seeds (those where the capture shows the tones 1 kHz apart)"""
    import numpy as np
    import rpps as rp
    from rpps.analysis import settings
    def survey(seed):
        rng = np.random.default_rng(seed)
        p = rp.profile.load("ax25/afsk1200", centre=0, sps=10)
        tx, s, waves = p.tx(), None, []
        for i in range(30):
            d = rp.Data(bytes(rng.integers(0, 256, 40).astype(np.uint8)), Fs=1200.0, sps=1, stream=s, flush=i == 29)
            s = d.stream
            o = tx(d)
            waves += [np.asarray(o.data), np.zeros(len(o.data)//4, np.complex64)]
        x, Fs = np.concatenate(waves), o.Fs
        audio = np.real(x*np.exp(2j*np.pi*1700/Fs*np.arange(len(x))))
        fm = np.exp(2j*np.pi*3000*np.cumsum(audio)/Fs)
        n = len(fm)
        up = np.zeros(2*n, complex)
        V = np.fft.fft(fm)
        h = n//2
        up[:h], up[2*n - (n - h):] = V[:h], V[h:]
        z = np.fft.ifft(up)*2*np.exp(2j*np.pi*3000/(2*Fs)*np.arange(2*n))
        sigma = np.sqrt(0.5*(2*Fs/1200.0)*10**(-0.8)*np.mean(np.abs(z[np.abs(z) > 0])**2)) # (8 dB a symbol over the capture)
        r = np.random.default_rng(seed + 50)
        z = z + sigma*(r.standard_normal(2*n) + 1j*r.standard_normal(2*n))
        return list(rp.analysis.survey(rp.source.Memory(z.astype(np.complex64), Fs=2*Fs))), 3000.0
    for seed in (0, 2, 4):
        sv, centre = survey(seed)
        assert any(abs(b.mid - centre) < 600 and b.width > 2000 for b in sv), (seed, [(round(b.mid), round(b.width), round(b.snr, 1)) for b in sv])
