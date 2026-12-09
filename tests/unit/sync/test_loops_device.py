"""The block timing and carrier loops over rows on a GPU, their state kept between calls: the host stages' symbols,
however the stream is cut"""
import numpy as np
import pytest

import rpps as rp
from rpps.sync.phase import MPower
from rpps.sync.time import OerderMeyr
from support.gpu import GPU, needs_gpu

SPS, FS = 4, 4e6

def _shaped(rng, n, esn0, ppm=20.0):
    """QPSK at 4 samples a symbol, root raised cosine in and out, the clock off, noise"""
    s = np.exp(1j*(np.pi/2*rng.integers(0, 4, n//SPS + 64) + np.pi/4))
    t = np.arange(n)/(SPS*(1 + ppm*1e-6))
    x = np.zeros(n, np.complex128)
    for d in range(-8, 9):
        i = np.clip(np.floor(t).astype(int) + d, 0, len(s) - 1)
        k = t - i
        x += s[i]*np.sinc(k)*np.cos(np.pi*0.35*k)/(1 - (0.7*k)**2 + 1e-9)
    noise = np.sqrt(SPS*10**(-esn0/10)/2)
    return (x + noise*(rng.standard_normal(n) + 1j*rng.standard_normal(n))).astype(np.complex64)

def _host(stage, x, Fs, sps):
    return np.asarray(rp.Data(x, Fs=Fs, sps=sps, flush=True) + stage)

def _close(got, want, tol, skip=0):
    assert len(got) == len(want)
    if len(want) > skip:
        scale = np.sqrt(np.mean(np.abs(want)**2))
        assert np.max(np.abs(got[skip:] - want[skip:])) < tol*scale

def _timing(x, block):
    t = GPU.timing_rows(len(x), SPS, 8192, block=block)
    got = [[] for _ in x]
    for a in range(0, x.shape[1], block):
        for c, y in enumerate(t.push(x[:, a:a + block]).numpy()):
            got[c].append(y.copy())
    for c, y in enumerate(t.push(None).numpy()):
        got[c].append(y.copy())
    return [np.concatenate(g) for g in got]

@needs_gpu
@pytest.mark.parametrize("block", (97, 4096, 100_000))
def test_timing_as_the_host(block):
    rng = np.random.default_rng(1)
    x = np.stack([_shaped(rng, 100_000, e, p) for e, p in ((20, 20), (6, -50), (3, 0))])
    x[2, :30_000] *= 1e-3 # (nothing to time at first)
    got = _timing(x, block)
    for c in range(len(x)):
        _close(got[c], _host(OerderMeyr(SPS), x[c], FS, SPS), 2e-4)

@needs_gpu
@pytest.mark.parametrize("block", (97, 4096, 100_000))
def test_timing_where_a_signal_starts_and_ends_part_way_into_windows(block):
    """Zeros around a signal (a squelch's), its ends inside windows (8192 samples): the window it starts in is held, the
    loop starting on the next, and the one it ends in coasts; a burst within two windows starts on the stronger"""
    rng = np.random.default_rng(2)
    x = np.zeros((3, 100_000), np.complex64)
    x[0, 5000:70_000] = _shaped(rng, 65_000, 20)
    x[1, 12_000:60_500] = _shaped(rng, 48_500, 10, -30)
    x[2, 30_000:39_000] = _shaped(rng, 9000, 20)
    got = _timing(x, block)
    for c in range(len(x)):
        _close(got[c], _host(OerderMeyr(SPS), x[c], FS, SPS), 2e-4)

@needs_gpu
def test_timing_refuses():
    with pytest.raises(ValueError, match="samples a symbol"):
        GPU.timing_rows(1, 2.5, 8192)
    with pytest.raises(ValueError, match="at most"):
        GPU.timing_rows(1, 4, 8192, block=16).push(np.zeros((1, 17)))

def _symbols(rng, n, order, esn0, f=2e-4, quiet=0):
    s = np.exp(1j*(2*np.pi/order*rng.integers(0, order, n) + (np.pi/4 if order == 4 else 0)))
    s[:quiet] = 0
    x = s*np.exp(1j*(2*np.pi*f*np.arange(n) + 0.4))
    noise = np.sqrt(10**(-esn0/10)/2)
    return (x + noise*(rng.standard_normal(n) + 1j*rng.standard_normal(n))).astype(np.complex64)

def _carrier(x, order, offset, cuts):
    """x [rows, n] through the device loop in pieces of the sizes `cuts` gives, repeated"""
    rows, n = x.shape
    s = GPU.carrier_rows(rows, order, offset, window=1024, incap=max(cuts))
    got, a, i = [[] for _ in x], 0, 0
    while a < n:
        piece = x[:, a:a + cuts[i % len(cuts)]]
        a, i = a + piece.shape[1], i + 1
        out = s.push(GPU.rows_of(piece), flush=a >= n)
        for c, y in enumerate(out.numpy()):
            got[c].append(y.copy())
    return [np.concatenate(g) for g in got]

@needs_gpu
@pytest.mark.parametrize("order,offset", ((4, np.pi), (2, 0.0)))
@pytest.mark.parametrize("cuts", ((100_000,), (5000,), (777, 3000, 1, 12000)))
def test_carrier_as_the_host(order, offset, cuts):
    rng = np.random.default_rng(order)
    # clean, noisy (the long measurements), a quiet start, nothing at all
    x = np.stack((_symbols(rng, 60_000, order, 15), _symbols(rng, 60_000, order, 3 if order == 4 else 0, -1e-4),
                  _symbols(rng, 60_000, order, 12, 3e-4, quiet=9000), _symbols(rng, 60_000, order, -20)))
    got = _carrier(x, order, offset, cuts)
    for c in range(len(x)):
        _close(got[c], _host(MPower(order, offset, window=1e-3, min_symbols=1024), x[c], 1e6, 1), 5e-3)

@needs_gpu
@pytest.mark.parametrize("block", (5000, 65536))
def test_timing_into_carrier(block):
    """Symbols go from one loop to the next on the device, each row its own count"""
    rng = np.random.default_rng(5)
    x = np.stack([_shaped(rng, 150_000, 15, p) for p in (200, -200, 0)])
    t = GPU.timing_rows(3, SPS, 8192, block=block)
    s = GPU.carrier_rows(3, 4, np.pi, window=1024, incap=t.cap)
    got = [[] for _ in x]
    pieces = [x[:, a:a + block] for a in range(0, x.shape[1], block)] + [None]
    for piece in pieces:
        for c, y in enumerate(s.push(t.push(piece), flush=piece is None).numpy()):
            got[c].append(y.copy())
    for c in range(3):
        timed = rp.Data(x[c], Fs=FS, sps=SPS, flush=True) + OerderMeyr(SPS)
        want = np.asarray(timed + MPower(4, np.pi, window=1024/(FS/SPS), min_symbols=1024))
        _close(np.concatenate(got[c]), want, 5e-3)

@needs_gpu
@pytest.mark.parametrize("cuts", ((100_000,), (3000,)))
def test_carrier_lost_and_found_again(cuts):
    """A stretch of noise long enough to give up the lock, then a carrier somewhere else"""
    rng = np.random.default_rng(9)
    # (given up after four long measurements missed, some 65 thousand symbols; then found again)
    first, again = _symbols(rng, 30_000, 4, 15, 2e-4), _symbols(rng, 120_000, 4, 15, -3e-4)
    noise = _symbols(rng, 40_000, 4, -25)
    x = np.concatenate((first, noise, again))[None, :]
    host = MPower(4, np.pi, window=1e-3, min_symbols=1024)
    want = _host(host, x[0], 1e6, 1)
    got = _carrier(x, 4, np.pi, cuts)[0]
    _close(got, want, 5e-3)
    points = got[-20_000:]**4 # (locked again: every symbol's fourth power points one way, as the constellation's)
    assert np.abs(np.mean(points/np.abs(points))) > 0.7
