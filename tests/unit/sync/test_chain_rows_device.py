"""The operations over rows end to end on a GPU: samples of several channels to decoded bits (matched filter, timing,
carrier, demapper, puncture sync, Viterbi), against what was sent"""
import numpy as np
import pytest

import rpps as rp
from rpps.symbol.mapping import bit_rotations
from support.gpu import GPU, needs_gpu

SPS, FS = 4, 4e6

def _signal(rng, code, n, esn0, offset):
    """(bits sent, samples): coded, QPSK, root raised cosine, a carrier off, noise"""
    c = rp.symbol.load("psk/qpsk")
    bits = rng.integers(0, 2, n).astype(bool)
    coded = np.asarray(rp.Data(bits, flush=True)*code)
    symbols = np.asarray(c.modulate(coded[:len(coded)//2*2]))
    x = np.asarray(rp.Data(symbols, Fs=FS/SPS, sps=1, flush=True) + rp.wave.Shape(SPS, rp.signal.filters.load("pulse/rrc/0p35"))).astype(np.complex128)
    x /= np.sqrt(np.mean(np.abs(x)**2))
    x *= np.exp(1j*(2*np.pi*offset*np.arange(len(x)) + 1.1))
    noise = np.sqrt(SPS*10**(-esn0/10)/2)
    return bits, (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def _chain(x, code, block):
    """The decoded bits of each row of x, `block` samples a push"""
    rows, n = x.shape
    c, dec = rp.symbol.load("psk/qpsk"), code.decoder
    points, labels = np.asarray(c.points), c.labels().astype(bool)
    masks = (dec.patterns.astype(np.int64) @ (1 << np.arange(dec.den)))[dec._pat]
    puncture = np.ones((dec.den, 1), bool) if dec.puncture is None else dec.puncture
    invert = None if dec.invert is None else np.asarray(dec.invert)
    taps = np.asarray(rp.wave.Matched(rp.signal.filters.load("pulse/rrc/0p35")).new_state(rp.Data(x[0, :1], Fs=FS, sps=SPS).meta).taps)
    timing = GPU.timing_rows(rows, SPS, 8192, block=block)
    carrier = GPU.carrier_rows(rows, 4, np.pi, window=1024, incap=timing.cap)
    sync = GPU.puncture_rows(rows, dec.prev, masks, dec.prev_in, puncture, invert,
                             bit_rotations(c.points, c.mapping.arr, c.bits_per_symbol),
                             period=rp.code.coding.puncture_period(code), incap=carrier.cap*c.bits_per_symbol)
    viterbi = GPU.viterbi_rows(rows, dec.prev, masks, dec.prev_in, puncture, invert, incap=sync.F)
    history = np.zeros((rows, len(taps) - 1), np.complex64)
    got = [[] for _ in x]

    def take(symbols, flush):
        soft = GPU.demap_rows(carrier.push(symbols, flush), points, labels)
        for r, bits in enumerate(viterbi.push(sync.push(soft, flush), flush).numpy()):
            got[r].append(bits.astype(bool))
    for a in range(0, n, block):
        piece = x[:, a:a + block]
        take(timing.push(GPU.fir_rows(piece, taps, history)), False)
        history = np.concatenate((history, piece), axis=1)[:, -(len(taps) - 1):]
    take(timing.push(None), True)
    return [np.concatenate(g) for g in got]

def _errors(got, sent):
    """Bit errors of `got` against `sent`, past the start, where its first part is found in it; either sense (a code of
    odd generators does not tell a half turn: every bit then comes out inverted)"""
    probe, first = got[4000:4256], sent[4000 - 2000:4256 + 2000]
    differ = np.count_nonzero(np.lib.stride_tricks.sliding_window_view(first, 256) != probe, axis=1)
    inverted = differ.min() > 256 - differ.max()
    lag = int(np.argmax(differ) if inverted else np.argmin(differ)) - 2000
    n = min(len(got), len(sent) - lag) - 2000
    return np.count_nonzero((got[4000:n] ^ inverted) != sent[4000 + lag:n + lag]), n - 4000

@needs_gpu
@pytest.mark.parametrize("name", ("conv/k7_171_133/1_2", "conv/k7_171_133/3_4"))
@pytest.mark.parametrize("block", (16384, 65536))
def test_samples_to_bits(name, block):
    rng, code = np.random.default_rng(len(name)), rp.code.load(name)
    esn0 = 7.0 if name.endswith("1_2") else 10.0
    signals = [_signal(rng, code, 60_000, esn0 + extra, offset) for extra, offset in ((3, 1e-4), (0, -3e-4), (0, 0.0))]
    n = min(len(x) for _, x in signals)
    got = _chain(np.stack([x[:n] for _, x in signals]), code, block)
    for r, (sent, _) in enumerate(signals):
        wrong, of = _errors(got[r], sent)
        assert of > 40_000, (r, len(got[r]))
        assert wrong < 2e-3*of, (r, wrong, of)
