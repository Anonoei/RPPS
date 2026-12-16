"""OerderMeyr(out=2) feeding a T/2 equalizer: two samples a symbol on the tracked clock"""
import numpy as np
import pytest

import rpps as rp
from rpps.base import Data

SPS, N = 4, 60000


def _signal(echo=0.0, ppm=40.0, beta=0.25):
    rng = np.random.default_rng(7)
    a = rp.symbol.load("qpsk").points[rng.integers(0, 4, N)]
    t = np.arange(-24*16, 24*16 + 1)/16
    with np.errstate(all="ignore"):
        h = (np.sin(np.pi*t*(1 - beta)) + 4*beta*t*np.cos(np.pi*t*(1 + beta)))/(np.pi*t*(1 - (4*beta*t)**2))
    h[t == 0] = 1 - beta + 4*beta/np.pi
    for s in np.flatnonzero(~np.isfinite(h)):
        h[s] = (h[s - 1] + h[s + 1])/2
    up = np.zeros(16*len(a), complex)
    up[::16] = a
    both = np.convolve(h, h/16) # the pulse and its matched filter
    n = 1 << int(np.ceil(np.log2(len(up) + len(both))))
    fine = np.fft.ifft(np.fft.fft(up, n)*np.fft.fft(both, n))[:len(up) + len(both)] # 16 samples a symbol
    if echo: # an echo at a fraction of a symbol: what symbol-spaced taps cannot undo
        fine[11:] += echo*fine[:-11].copy()
    at = np.arange(64, len(fine) - 64, (16/SPS)*(1 + ppm*1e-6))
    x = np.interp(at, np.arange(len(fine)), fine.real) + 1j*np.interp(at, np.arange(len(fine)), fine.imag)
    x /= np.sqrt(np.mean(np.abs(x)**2))
    return (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)


def _run(x, chain, size=None):
    size = size or len(x)
    out, ctx, stream = [], {}, None
    for i in range(0, len(x), size):
        kw = {} if stream is None else {"ctx": ctx, "stream": stream}
        y = Data(x[i:i + size], Fs=float(SPS), sps=SPS, flush=i + size >= len(x), **kw)
        for stage in chain:
            y = y + stage
        ctx, stream = y.ctx, y.stream
        out.append(np.asarray(y.data))
    return np.concatenate(out)


def test_two_samples_a_symbol():
    x = _signal(ppm=0.0)
    one = _run(x, [rp.sync.time.OerderMeyr(min_symbols=4096)])
    two = _run(x, [rp.sync.time.OerderMeyr(min_symbols=4096, out=2)])
    assert abs(len(two) - 2*len(one)) <= 2
    n = min(len(one), len(two)//2)
    np.testing.assert_allclose(two[:2*n:2], one[:n], atol=1e-5) # the first of each pair is the symbol


@pytest.mark.parametrize("size", [3001, 20000])
def test_any_block_size(size):
    x = _signal()[:120000]
    om = lambda: [rp.sync.time.OerderMeyr(min_symbols=4096, out=2)]
    np.testing.assert_allclose(_run(x, om(), size), _run(x, om()), atol=1e-5)


@pytest.mark.parametrize("out", [1, 2])
def test_a_block_that_ends_with_a_window(out):
    """The last symbols of a window wait for samples from the next block: they are still read by their own window's timing"""
    x = _signal(ppm=300.0)[:160000]
    rng = np.random.default_rng(2) # (noise, so each window's estimate differs from the last)
    x = (x + 0.3*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    om = lambda: [rp.sync.time.OerderMeyr(min_symbols=4096, out=out, gate=0.0)]
    np.testing.assert_allclose(_run(x, om(), 4096*SPS), _run(x, om()), atol=1e-6)


def _evm(y):
    """Error vector against the nearest QPSK point, over the settled half, the best constant phase taken off"""
    y = y[len(y)//2:-512]
    y = y/np.sqrt(np.mean(np.abs(y)**2))
    y = y*np.exp(-1j*(np.angle(-np.mean(y**4))/4))
    p = rp.symbol.load("qpsk").points
    y = y*np.exp(1j*(np.angle(p[0]) - np.pi/4))
    return float(np.sqrt(np.mean(np.min(np.abs(y[:, None] - p[None, :])**2, axis=1))))


def test_behind_it_a_half_symbol_equalizer():
    x = _signal(echo=0.35)
    q = rp.symbol.load("qpsk")
    plain = _run(x, [rp.sync.time.OerderMeyr(min_symbols=4096)])
    equalized = _run(x, [rp.sync.time.OerderMeyr(min_symbols=4096, out=2), rp.sync.equalize.BlockLS(q, taps=15, sps=2, blind=True)])
    assert _evm(equalized) < 0.6*_evm(plain)


def test_out_is_whole():
    with pytest.raises(ValueError, match="samples given a symbol"):
        rp.sync.time.OerderMeyr(out=1.5)
