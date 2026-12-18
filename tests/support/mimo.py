"""Multi-antenna test signals: channels, block-wise runs, theory"""
from math import comb

import numpy as np

import rpps as rp


def cn(rng, shape, var=1.0):
    """Complex gaussian of variance var"""
    return np.sqrt(var/2)*(rng.standard_normal(shape) + 1j*rng.standard_normal(shape))

def received(x, h, rng, n0):
    """(n, R) received for ports' symbols x (n, P) over h (n, R, P), noise variance n0; its channel in `csi`"""
    y = np.einsum("nrp,np->nr", h, x) + cn(rng, h.shape[:2], n0)
    d = rp.Data(y.astype(np.complex64), sps=1, flush=True)
    d.csi = h.astype(np.complex64)
    return d

def rayleigh_ber(snr, order):
    """BPSK (or Gray QPSK, per bit) over `order` branches of independent Rayleigh fading combined by maximum ratio, snr the
    mean Eb/N0 of one branch (linear)"""
    mu = np.sqrt(snr/(1 + snr))
    return ((1 - mu)/2)**order*sum(comb(order - 1 + k, k)*((1 + mu)/2)**k for k in range(order))

def cuts(n, rng, most=700):
    """Random block lengths (some 0) that add up to at least n"""
    sizes, total = [0], 0
    while total < n:
        sizes.append(int(rng.integers(0, most)))
        total += sizes[-1]
    return sizes

def in_blocks(x, sizes, run, csi=None, weights=None, **data):
    """`run(block)` over x cut into blocks of one stream, ctx and stream carried; (output, weights, csi, last output)"""
    out, w, h, ctx, stream, at = [], [], [], None, None, 0
    for n in sizes:
        d = rp.Data(x[at:at + n], ctx=ctx, stream=stream, flush=at + n >= len(x), **data)
        if csi is not None:
            d.csi = csi[at:at + n]
        if weights is not None:
            d.weights = weights[at:at + n]
        y = run(d)
        ctx, stream, at = y.ctx, d.stream, at + n
        out.append(np.asarray(y.data))
        w.append(y.weights)
        h.append(y.csi)
    join = lambda v: np.concatenate([a for a, o in zip(v, out) if len(o)]) if all(a is not None for a, o in zip(v, out) if len(o)) else None
    return np.concatenate([o for o in out if len(o)] or out[:1]), join(w), join(h), y
