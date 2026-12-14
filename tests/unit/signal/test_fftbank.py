"""rp.signal.FFTBank: many channels of a capture from one FFT a hop"""
import numpy as np
import pytest

import rpps as rp

FS = 100e6

def tones(n, freqs, amps):
    t = np.arange(n)
    return sum(a*np.exp(2j*np.pi*f*t/FS) for f, a in zip(freqs, amps)).astype(np.complex64)

def run(bank, x, cuts, active=None):
    outs, i = [[] for _ in range(len(bank))], 0
    for c in cuts:
        for k, y in enumerate(bank.step(x[i:i + c], active=active)):
            outs[k].append(y)
        i += c
    for k, y in enumerate(bank.flush(active=active)):
        outs[k].append(y)
    return [np.concatenate(o) for o in outs]

@pytest.mark.parametrize("n_cut", [None, 777, 16384])
def test_each_channel_is_its_signal_at_baseband_whatever_the_cut(n_cut):
    """A tone at each channel's centre (off the FFT's bin grid) comes out as DC at its amplitude with no phase steps
    between hops; a tone 400 kHz from a 200 kHz channel is gone; one sample out per D in, however the input is cut"""
    n = 1_500_000
    mids = [12.3456e6, -31.0001e6]
    x = tones(n, [mids[0], mids[0] + 400e3, mids[1]], [1.0, 0.5, 0.25])
    bank = rp.signal.FFTBank(FS, [(mids[0], 200e3), (mids[1], 50e3)])
    cuts = [n] if n_cut is None else [n_cut]*(n//n_cut) + [n % n_cut]
    y = run(bank, x, cuts)
    for k, (amp, D) in enumerate(zip((1.0, 0.25), bank.D)):
        assert len(y[k]) == -(-n//D)
        mid = y[k][len(y[k])//8:-len(y[k])//8]
        assert abs(np.mean(mid) - amp) < 1e-3*amp and np.std(mid) < 1e-3*amp
    ref = run(rp.signal.FFTBank(FS, [(mids[0], 200e3), (mids[1], 50e3)]), x, [n])
    for a, b in zip(y, ref): # To float rounding: the cut changes which hops share a batch, and the last bit can follow it (arm64)
        assert len(a) == len(b)
        assert np.max(np.abs(a - b)) < 1e-6, np.max(np.abs(a - b))

def test_rates_follow_the_widths():
    bank = rp.signal.FFTBank(FS, [(0.0, 20e3), (1e6, 1e6), (-3e6, 5e6)])
    assert all(fs >= 4*w for fs, w in zip(bank.Fs_out, (20e3, 1e6, 5e6)))
    assert all(fs < 8*w for fs, w in zip(bank.Fs_out, (20e3, 1e6, 5e6))) # D the largest power of two that keeps 4x
    assert bank.n >= 16*FS/(0.2*20e3) or bank.n == 2**21 # The narrowest skirt spans 16 bins (capped)

def test_inactive_channels_cost_nothing_and_give_nothing():
    x = tones(400_000, [1e6, 2e6], [1.0, 1.0])
    y = run(rp.signal.FFTBank(FS, [(1e6, 100e3), (2e6, 100e3)]), x, [400_000], active=[1])
    assert len(y[0]) == 0 and len(y[1]) > 0

def test_a_qpsk_channel_matches_the_per_signal_front():
    """The same signal through FFTBank and through its own channel front (rp.signal.channelize + select filter)"""
    rng = np.random.default_rng(3)
    sym = np.exp(1j*np.pi/4*(2*rng.integers(0, 4, 20000) + 1))
    w = (rp.Data(sym.astype(np.complex64), Fs=1e6, sps=1) + rp.wave.Shape(8, rp.signal.filters.load("pulse/rrc/0p35"))).data
    x = (np.asarray(w)*np.exp(2j*np.pi*1.7e6/8e6*np.arange(len(w)))).astype(np.complex64)
    sig = next(s for s in rp.analysis.survey(rp.source.Memory(x, Fs=8e6)) if abs(s.mid - 1.7e6) < 0.2e6)
    ch = sig.channel()
    old = np.asarray((rp.Data(x, Fs=8e6, flush=True) + ch.front).data)
    bank = rp.signal.FFTBank(8e6, [(sig.mid, sig.width)])
    new = run(bank, x, [len(x)])[0]
    assert bank.Fs_out[0] == ch.Fs
    d = int(round(ch.delay*ch.Fs))
    a, b = old[d + 2000:d + 100000], new[2000:100000]
    assert abs(np.vdot(a, b))/np.linalg.norm(a)/np.linalg.norm(b) > 0.99


def test_hops_batched_or_one_at_a_time_give_the_same_channels(rng, monkeypatch):
    """The bank transforms `BATCH` hops at once; a batch of one is the hop-by-hop result, and any cut of the input gives the same samples"""
    from rpps.signal import settings
    x = (rng.standard_normal(1 << 18) + 1j*rng.standard_normal(1 << 18)).astype(np.complex64)
    chans = [(-3e6, 1.2e6), (0.5e6, 0.9e6), (3.1e6, 1.5e6)]
    def run(batch, cut):
        monkeypatch.setattr(settings.fftbank, "BATCH", batch)
        bank = rp.signal.FFTBank(10e6, chans)
        parts = [[] for _ in chans]
        for i in range(0, len(x), cut):
            for k, o in enumerate(bank.step(x[i:i + cut])):
                parts[k].append(o)
        for k, o in enumerate(bank.flush()):
            parts[k].append(o)
        return [np.concatenate(p) for p in parts]
    ref = run(1, len(x))
    for batch, cut in ((128, len(x)), (7, 5000), (128, 1 << 14)):
        got = run(batch, cut)
        assert all(len(a) == len(b) and np.allclose(a, b, atol=1e-5) for a, b in zip(ref, got)), (batch, cut)

def test_a_channels_samples_are_the_same_whatever_else_the_bank_holds_at_one_length():
    """A narrow neighbour makes a bank longer (FFTBank.size): given that length, a bank without it cuts the same samples"""
    Fs, wide, narrow = 8e6, (1e6, 200e3), (-2e6, 10e3)
    r = np.random.default_rng(0).standard_normal((2, 2**17))
    x = (r[0] + 1j*r[1]).astype(np.complex64)
    both = rp.signal.FFTBank(Fs, [wide, narrow])
    alone = rp.signal.FFTBank(Fs, [wide], n=rp.signal.FFTBank.size(Fs, [wide[1], narrow[1]]))
    assert rp.signal.FFTBank(Fs, [wide]).n < both.n == alone.n
    a = np.concatenate((both.step(x)[0], both.flush()[0]))
    b = np.concatenate((alone.step(x)[0], alone.flush()[0]))
    assert np.array_equal(a, b)
