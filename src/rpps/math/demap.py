"""Soft demapping of symbols to bit LLRs, for rows of symbols at once (one frame a row), on any array module `xp`

`rpps.symbol.Constellation.llr` is this on one row, and `rpps.symbol.kernels.Demap` on a batch of them: one implementation,
so a frame comes out the same alone or in a batch. Each row has its own noise level, estimated from its own symbols by EM over the
points (`mixture_variance` for the one-row case), and every sum over points keeps the nearest point's distance out of the
exponentials, so they stay in range.
"""
import numpy as np

from .. import _accel
from . import settings
from .. import _strings
_s = _strings.of(__name__)

def em_stride(L):
    """Noise stride"""
    return max(1, -(-int(L)//settings.demap.EM_SYMBOLS))

def mask_matrix(labels):
    """(points, 2*bits) float matrix of the bit values of each point: the zeros first, then the ones. `labels`: (points, bits) bool"""
    labels = np.asarray(labels, dtype=bool)
    return np.concatenate((~labels, labels), axis=1).astype(np.float64)

def weights_of(xp, weights, shape, check=True):
    """Per-symbol weights as (rows, L, 2), one per real dimension (I, Q): `weights` is (rows, L), one for both, or
    (rows, L, 2). Each is 0 (erased: says nothing) or more, and finite"""
    w = xp.asarray(weights, dtype=np.float64)
    if w.shape == shape:
        w = xp.broadcast_to(w[:, :, None], (*shape, 2))
    if w.shape != (*shape, 2):
        raise ValueError(_s.weights_or_not(shape=shape, shape_2=(*shape, 2), w_shape=w.shape))
    if check and w.size and not bool(((w >= 0) & (w < np.inf)).all()):
        raise ValueError(_s.weights_are_finite_and_0_or())
    return w

def distances(xp, y, points, weights=None):
    """Squared distances (rows, L, points) of the symbols (rows, L) from the points, and each symbol's nearest one.
    weights (rows, L, 2): each dimension's squared difference counted by its weight"""
    pts = xp.asarray(points)
    y = y.astype(np.complex128)
    dr, di = y.real[:, :, None] - pts.real[None, None, :], y.imag[:, :, None] - pts.imag[None, None, :]
    if weights is None:
        d2 = dr*dr + di*di
    else:
        d2 = weights[:, :, 0, None]*(dr*dr) + weights[:, :, 1, None]*(di*di)
    return d2, d2.min(axis=2)

def noise_variance(xp, d2, dmin, iters=8, floor=1e-12, tol=1e-10, dims=None):
    """Variance per real dimension of each row (rows,), by EM of one shared variance over equiprobable points: `iters`
    iterations, fewer when every row has stopped moving (a relative change under `tol`; EM converges geometrically, in
    about four at the SNR a decoder works at). dims: the real dimensions of each row that say something (rows,), 2 per
    symbol unless some are erased; with weighted distances the variance is that of a dimension of weight 1"""
    shifted = d2 - dmin[:, :, None]
    L = d2.shape[1]
    dims = xp.full(len(d2), 2.0*L) if dims is None else xp.maximum(dims, 1)
    var = dmin.sum(axis=1)/dims + floor
    for _ in range(iters):
        r = xp.exp(-shifted/(2*var[:, None, None]))
        new = xp.maximum(((r*d2).sum(axis=2)/r.sum(axis=2)).sum(axis=1)/dims, floor)
        done = bool((xp.abs(new - var) <= tol*var).all())
        var = new
        if done:
            break
    return var

def llr_rows(xp, y, points, labels, masks, noise_var=None, maxlog=False, iters=8, floor=1e-6, weights=None):
    """LLRs log(P(bit=0)/P(bit=1)), positive means 0, of symbols (rows, L): (rows, L*bits) float32, symbol after symbol.

    noise_var: complex noise variance E|n|^2, per row or one value; None: estimated from each row (from every `em_stride`-th
    symbol, floored at `floor`, per real dimension). labels: (points, bits) bool; masks: `mask_matrix(labels)`.

    weights: how reliable each symbol is, (rows, L), or each of its dimensions (I, Q), (rows, L, 2): the noise variance of
    a dimension of weight w is the row's (noise_var, or its estimate) over w. A channel's |H|^2 after zero forcing
    (y = r/H); 0 erases. None: all 1"""
    if weights is not None and noise_var is None: # (the noise is estimated over the weights: only their relative sizes say anything, and the floor is of unit weights, not of a channel gain)
        w = weights_of(xp, weights, np.shape(y), check=False)
        positive = w > 0
        mean = (w*positive).sum(axis=(1, 2))/xp.maximum(positive.sum(axis=(1, 2)), 1)
        weights = w/xp.where(mean > 0, mean, 1.0)[:, None, None]
    if xp is np and _accel.native is not None: # C++: a row at a time on several threads, only the exponentials that count
        nv = np.zeros(0) if noise_var is None else np.asarray(noise_var, dtype=np.float64).reshape(-1)
        args = (np.ascontiguousarray(y, dtype=np.complex128), np.asarray(points, dtype=np.complex128),
                np.asarray(labels, dtype=np.uint8), nv, bool(maxlog), int(iters), float(floor), 1e-10, settings.demap.EM_SYMBOLS)
        if weights is None:
            return _accel.native.demap_llr(*args)
        w = weights_of(np, weights, np.shape(y), check=False) # (the kernel checks the values as it reads them)
        return _accel.native.demap_llr(*args, weights=np.ascontiguousarray(w))
    return _llr_rows(xp, y, points, labels, masks, noise_var, maxlog, iters, floor, weights)

def _llr_rows(xp, y, points, labels, masks, noise_var=None, maxlog=False, iters=8, floor=1e-6, weights=None):
    """`llr_rows` in array operations (the reference for the C++ kernel, and what runs on another array module)"""
    n, L = y.shape
    bps = labels.shape[1]
    points, labels, masks = xp.asarray(points), xp.asarray(labels), xp.asarray(masks) # (no copy when they are there already)
    if weights is not None:
        weights = weights_of(xp, weights, y.shape)
    if L == 0:
        return xp.zeros((n, 0), dtype=np.float32)
    d2, dmin = distances(xp, y, points, weights)
    if noise_var is None:
        s = em_stride(L)
        dims = None if weights is None else (weights[:, ::s] > 0).sum(axis=(1, 2)).astype(np.float64)
        nv = 2*noise_variance(xp, d2[:, ::s], dmin[:, ::s], iters, floor, dims=dims)
    else:
        nv = xp.broadcast_to(xp.asarray(noise_var, dtype=np.float64), (n,))
    nv = xp.maximum(nv, 2*floor)
    if maxlog:
        logp = -d2/nv[:, None, None]
        out = xp.empty((n, L, bps), dtype=np.float32)
        for j in range(bps):
            one = labels[:, j]
            out[:, :, j] = logp[:, :, ~one].max(axis=2) - logp[:, :, one].max(axis=2)
        return out.reshape(n, L*bps)
    # Exact: the sums over the points of each bit value are one product with the masks, of exponentials that the nearest
    # point's shift keeps in range (the shift cancels in the ratio). Where a sum underflows (a symbol far from every point of
    # a bit value) the log-sum-exp is done the long way, so the result is the same at any noise level
    ex = xp.exp(-(d2 - dmin[:, :, None])/nv[:, None, None])
    S = ex @ masks                                                            # (rows, L, 2*bits): zeros then ones
    S0, S1 = S[:, :, :bps], S[:, :, bps:]
    tiny = 1e-250
    out = (xp.log(xp.maximum(S0, tiny)) - xp.log(xp.maximum(S1, tiny))).astype(np.float32)
    ii, jj, kk = xp.nonzero((S0 < tiny) | (S1 < tiny))
    if len(ii):
        lp = -d2[ii, jj, :]/nv[ii][:, None]                                    # (m, points)
        one = labels[:, kk].T                                                  # (m, points): which points carry a 1
        out[ii, jj, kk] = (_lse_where(xp, lp, ~one) - _lse_where(xp, lp, one)).astype(np.float32)
    return out.reshape(n, L*bps)

def _lse_where(xp, lp, mask):
    """log(sum(exp(lp)) over the points where mask), without overflow"""
    x = xp.where(mask, lp, -xp.inf)
    m = x.max(axis=1, keepdims=True)
    m = xp.where(xp.isfinite(m), m, 0.0)
    return (m + xp.log(xp.exp(x - m).sum(axis=1, keepdims=True)))[:, 0]
