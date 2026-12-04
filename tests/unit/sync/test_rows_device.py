"""The matched filter over rows and the search for periodic units on a GPU, against the host's"""
import numpy as np
import pytest

import rpps as rp
from support.gpu import GPU, needs_gpu

@needs_gpu
@pytest.mark.parametrize("rows,n,taps", [(1, 1, 1), (3, 1000, 41), (2, 255, 257), (5, 4096, 8), (2, 0, 5)])
def test_fir_rows(rows, n, taps):
    rng = np.random.default_rng(n + taps)
    c = lambda *shape: (rng.standard_normal(shape) + 1j*rng.standard_normal(shape)).astype(np.complex64)
    x, h, past = c(rows, n), c(taps)/taps, c(rows, taps - 1)
    for history in (None, past):
        got = GPU.fir_rows(x, h, history).numpy()
        before = np.zeros((rows, taps - 1)) if history is None else history
        want = np.array([np.convolve(np.concatenate((before[r], x[r])).astype(np.complex128), h.astype(np.complex128))
                         [taps - 1:taps - 1 + n] if n else np.zeros(0) for r in range(rows)])
        assert got.shape == (rows, n)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-5)

@needs_gpu
def test_fir_rows_refuses():
    with pytest.raises(ValueError, match="taps"):
        GPU.fir_rows(np.zeros((1, 8)), np.ones(300))
    with pytest.raises(ValueError, match="history"):
        GPU.fir_rows(np.zeros((2, 8)), np.ones(3), np.zeros((2, 5)))

def _host(align, bits, windows):
    """(window, offset, flipped, first) as Align acquires: a period dropped after each window that fails"""
    P, J = align.span, align.acquire
    for w in range(windows):
        if (w + J + 1)*P > len(bits):
            break
        frac, off, flip, first = align._estimate(bits[w*P:(w + J + 1)*P].astype(bool))
        if frac >= align.threshold:
            return w, off, flip, first
    return -1, 0, False, 0

def _search(align, rows, windows):
    cap = max(len(r) for r in rows)
    bits = np.zeros((len(rows), cap), np.uint32)
    for i, r in enumerate(rows):
        bits[i, :len(r)] = r
    J = align.acquire
    got = GPU.periodic_search(bits, [len(r) for r in rows], align._allowed, align.span, align.unit, J,
                              int(np.ceil(align.threshold*J - 1e-9)), align.polarity, windows)
    return [(int(w), int(o), bool(f), int(p)) for w, o, f, p, _ in zip(*got)]

def _stream(rng, align, values, periods, junk, errors, flip):
    """`junk` random bits, then periods that start as `values` say, a fraction of bits wrong"""
    P, u = align.period*align.unit, align.unit
    body = rng.integers(0, 2, periods*P)
    for k in range(periods):
        v = values[k % len(values)]
        body[k*P:k*P + u] = [(v >> (u - 1 - b)) & 1 for b in range(u)]
    out = np.concatenate((rng.integers(0, 2, junk), body))
    out ^= rng.random(len(out)) < errors
    return out ^ int(flip)

# DVB's two: either sync byte at any period, and the pattern of eight; a short one with no polarity
ALIGNS = ((dict(period=204, markers=[0x47, 0xB8]), (0x47,)*7 + (0xB8,)),
          (dict(period=188, pattern=[0xB8] + [0x47]*7, start="pattern"), (0xB8,) + (0x47,)*7),
          (dict(period=9, markers=[0x5], unit=4, polarity=False, acquire=8), (0x5,)))

@needs_gpu
@pytest.mark.parametrize("make,values", ALIGNS)
def test_the_host_acquisition(make, values):
    align, rng = rp.sync.Align(**make), np.random.default_rng(len(values))
    P = align.span
    rows = [_stream(rng, align, values, 3*align.acquire, junk, errors, flip)
            for junk, errors, flip in ((0, 0, False), (7, 0, False), (P + 3, 0.002, True), (13*P + 5, 0, False),
                                       (5, 0.02, False), (11, 0.2, False))]
    rows.append(rng.integers(0, 2, 40*P))        # nothing there
    rows.append(rows[0][:align.acquire*P])       # a period short of a window
    rows.append(rows[0][:0])
    windows = 40
    assert _search(align, rows, windows) == [_host(align, r, windows) for r in rows]

@needs_gpu
@pytest.mark.parametrize("cuts", ((5000,), (7, 1, 900, 333)))
def test_a_filter_over_a_stream(cuts):
    """The history stays on the device: any cuts give the one call's samples"""
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((3, 5000)) + 1j*rng.standard_normal((3, 5000))).astype(np.complex64)
    taps = rng.standard_normal(33).astype(np.float32)
    want = GPU.fir_rows(x, taps).numpy()
    fir, got, a, i = GPU.fir_stream(3, taps), [], 0, 0
    while a < x.shape[1]:
        piece = x[:, a:a + cuts[i % len(cuts)]]
        a, i = a + piece.shape[1], i + 1
        got.append(fir.push(piece).numpy())
    np.testing.assert_allclose(np.concatenate(got, axis=1), want, rtol=0, atol=1e-5)
