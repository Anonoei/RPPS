"""Rolling statistics of a 1-D array"""
import numpy as np

from .. import _strings
from . import settings

_s = _strings.of(__name__)

def percentile_filter(x, percentile, size, mode="nearest"):
    """The `percentile` (0-100) of every window of `size` samples centered on each sample of `x` (a rolling median at 50)

    The rank is int(size*percentile/100), the lowest sample being rank 0 (as scipy.ndimage.percentile_filter). The window reaches
    size//2 samples back and (size - 1)//2 ahead. mode: how it is filled past the ends: "nearest" (repeat the edge sample),
    "reflect", "mirror", "wrap", or "constant" (zeros)
    """
    x = np.asarray(x)
    size = int(size)
    if x.ndim != 1:
        raise ValueError(_s.percentile_filter_takes_a_1_d())
    if size < 1:
        raise ValueError(_s.at_least(what="size", least=1, got=size))
    if not 0 <= percentile <= 100:
        raise ValueError(_s.percentile_must_be_within_0())
    if len(x) == 0:
        return x.copy()
    rank = min(int(size*percentile/100), size - 1)
    lo, hi = size//2, (size - 1)//2
    pad_mode = {"nearest": "edge", "reflect": "symmetric", "mirror": "reflect", "wrap": "wrap", "constant": "constant"}.get(mode)
    if pad_mode is None:
        raise ValueError(_s.one_of(what="mode", choices=('nearest', 'reflect', 'mirror', 'wrap', 'constant'), got=mode))
    xp = np.pad(x, (lo, hi), mode=pad_mode)
    win = np.lib.stride_tricks.sliding_window_view(xp, size)
    out = np.empty(len(x), dtype=x.dtype)
    step = max(settings.rolling.CHUNK//size, 1)
    for a in range(0, len(x), step):
        out[a:a + step] = np.partition(win[a:a + step], rank, axis=1)[:, rank]
    return out

def box_mean(x, k, axis=-1, dtype=np.float64, zeros=False):
    """The mean of the `k` points centered on each of x's along `axis`, by a running sum (the same length). Past the ends the
    mean is of the points there are (`zeros` False), or of k with zeros there (True: np.convolve with a box of k, "same",
    for odd k). dtype: what the running sums are held in (float32 for a large array: they then carry its rounding; the means come out in float64)"""
    x = np.asarray(x, dtype)
    k = int(k)
    if k <= 1:
        return x
    x = np.moveaxis(x, axis, -1)
    n = x.shape[-1]
    c = np.zeros(x.shape[:-1] + (n + 1,), dtype)
    c[..., 1:] = np.cumsum(x, axis=-1, dtype=dtype) # (no out=: numpy 2.3.0-2.3.4 leak it. tests/unit/policy/test_numpy_out.py)
    i = np.arange(n)
    lo = np.clip(i - k//2, 0, n)
    hi = np.clip(i - k//2 + k, 0, n)
    out = (c[..., hi] - c[..., lo])/(k if zeros else hi - lo)
    return np.moveaxis(out, -1, axis)
