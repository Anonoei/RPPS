"""FFTs: np.fft's, on pysdrlib's kernel where it takes the length

    from rpps.math.fft import fft, ifft, rfft
    X = fft(x)                      # as np.fft.fft(x, n=None, axis=-1, norm=None, out=None), and ifft as np.fft.ifft
    fft(y, out=X)                   # into an array held between calls

These are `pysdrlib.fft`'s (its kernel, its plans, its threads; its docstring says what lengths it takes), with the
threads bounded at RPPS_THREADS and each call's vector level at RPPS_SIMD (the program's own `pysdrlib.fft.set_simd`
and PYSDRLIB_SIMD are left alone), and numpy's where the kernel isn't there
(RPPS_NO_NATIVE). rpps calls these, not np.fft's.

`fft_hops` and `ifft_bins` are RPPS's own kernels (rpps._native), on the same transform."""
import os

import numpy as np
from pysdrlib import fft as _fft

from .. import _accel, _env
from .. import _batcher
from . import settings
from .. import _strings
_s = _strings.of(__name__)

_SET = None # the threads pysdrlib.fft was given

def _follow():
    """Bound pysdrlib.fft's threads at RPPS_THREADS (else the CPUs), as the kernels of rpps._native are, when that
    changed; -> the vector level of RPPS_SIMD, for the call's `simd=` (None: not capped)"""
    global _SET
    now = _env.get("RPPS_THREADS")
    if (now,) != _SET:
        _SET = (now,)
        _fft.set_threads(max(1, int(now or 0) or os.cpu_count() or 1))
    return _env.get("RPPS_SIMD") or None

def kernel_takes(n):
    """Whether transforms of n points run on the kernel"""
    return _accel.native is not None and _accel.native.fft_fits(n)

def _fits(out, shape, dtype):
    if out.shape != shape or out.dtype != dtype or not (out.flags.c_contiguous and out.flags.writeable):
        raise ValueError(_s.fft_out_must_be_a_writable(dtype=dtype, shape=shape, out_dtype=out.dtype, out_shape=out.shape))

def fast_length(n):
    """The longest length up to n whose only prime factors are 2, 3 and 5: numpy transforms it several times faster than
    a length with a large prime factor (65530 = 2 5 6553: 13x). A statistic that needs a long enough stretch, not every
    sample, cuts to it"""
    n = int(n)
    best, p2 = min(n, 1), 1
    while p2 <= n:
        p3 = p2
        while p3 <= n:
            p5 = p3
            while p5 <= n:
                best = max(best, p5)
                p5 *= 5
            p3 *= 3
        p2 *= 2
    return best

def padded_length(n):
    """The shortest length from n that the kernel takes (a multiple of 8 whose quotient has no prime factors but 2, 3 and
    5): what to zero-pad a transform to where any length of at least n serves, several times faster than one with a
    large prime factor"""
    m = max(1, -(-int(n)//8))
    while fast_length(m) != m:
        m += 1
    return 8*m

def zoom(x, m, k0, count):
    """Bins k0 .. k0 + count - 1 (modulo m) of the m-point DFT of 1-D x (len(x) <= m, zeros after it), as np.fft.fft(x, m)
    gives them: the chirp-z transform, three transforms of a fast length near len(x) + count. For a few bins of a long
    transform of an awkward length

    k0: an int, or a list of them: then one row of bins for each"""
    x = np.asarray(x, np.complex128)
    n, count, m = len(x), int(count), int(m)
    size = padded_length(n + count - 1)
    phase = lambda j: np.exp(-1j*np.pi/m*(j*j % (2*m))) # e^{-i pi j^2 / m}, the square taken modulo exactly
    j = np.arange(n, dtype=np.int64)
    chirp = phase(j)
    kernel = np.zeros(size, np.complex128)
    kernel[:count] = np.conj(phase(np.arange(count, dtype=np.int64)))
    kernel[size - n + 1:] = np.conj(phase(np.arange(n - 1, 0, -1, dtype=np.int64)))
    kernel = fft(kernel)
    out = []
    for first in np.atleast_1d(k0):
        turned = x*chirp*np.exp(-2j*np.pi/m*(j*(int(first) % m) % m))
        y = ifft(fft(turned, size)*kernel)[:count]
        out.append(y*phase(np.arange(count, dtype=np.int64)))
    return out[0] if np.ndim(k0) == 0 else np.array(out)

def autocorrelation(x, lags):
    """sum x[i] x[i + k] over what there is, for k = 0 .. lags-1, of real x (no mean taken off, not normalized). The
    transform is a power of 2 long: padding to twice len(x), where that has a large prime factor, takes 10x the time"""
    x = np.asarray(x)
    lags = min(int(lags), len(x))
    n = 1 << (len(x) + lags - 1).bit_length() if lags else 1
    return np.fft.irfft(np.abs(rfft(x, n))**2, n)[:lags]

def _together(name, asked, n, norm, gpu=None):
    """The transform `name` of the rows of every array of `asked`, made as one; each array's own given back"""
    x = asked[0] if len(asked) == 1 else np.concatenate(asked)
    y = None if gpu is None else _on_device(name, x, n, norm, gpu)
    if y is None:
        y = getattr(_fft, name)(x, n, -1, norm, simd=_env.get("RPPS_SIMD") or None)
    return [y] if len(asked) == 1 else np.split(y, np.cumsum([len(a) for a in asked])[:-1])

def _on_device(name, x, n, norm, gpu):
    """`_together` on the GPU: complex64 rows alone (it computes in float32), and enough of them to pay the way there"""
    n = x.shape[-1] if n is None else int(n)
    if name not in ("fft", "ifft") or x.dtype != np.complex64 or norm is not None or len(x)*n < settings.fft.GPU_MIN or n < settings.fft.GPU_MIN_N:
        return None
    if n != x.shape[-1]: # (np.fft's: cut, or zeros after)
        x = x[:, :n] if n < x.shape[-1] else np.pad(x, ((0, 0), (0, n - x.shape[-1])))
    return gpu.fft_rows(x, inverse=name == "ifft")

def _run(name, a, n, axis, norm, out):
    if _accel.native is None: # (the Python loops: numpy's)
        return _given(getattr(np.fft, name)(a, n, axis, norm), out)
    simd = _follow()
    if (batcher := _batcher.current()) is not None and out is None and isinstance(a, np.ndarray) and a.ndim in (1, 2) \
            and axis in (-1, a.ndim - 1) and a.size <= settings.fft.BATCHED:
        # (one of a task's: with the same transform of the other tasks, their rows after its own)
        y = batcher.call((name, a.shape[-1], a.dtype.char, n, norm), lambda asked: _together(name, asked, n, norm, batcher.gpu), np.atleast_2d(a))
        return y[0] if a.ndim == 1 else y
    return getattr(_fft, name)(a, n, axis, norm, out, simd=simd)

def fft(a, n=None, axis=-1, norm=None, out=None):
    """np.fft.fft"""
    return _run("fft", a, n, axis, norm, out)

def ifft(a, n=None, axis=-1, norm=None, out=None):
    """np.fft.ifft"""
    return _run("ifft", a, n, axis, norm, out)

def rfft(a, n=None, axis=-1, norm=None, out=None):
    """np.fft.rfft: the bins from 0 Hz to half the sample rate of real a, n // 2 + 1 of them"""
    return _run("rfft", a, n, axis, norm, out)

def _given(y, out):
    """y, or `out` holding it"""
    if out is None:
        return y
    _fits(out, y.shape, y.dtype)
    out[...] = y
    return out

def fft_hops(x, n, hop, rows, out=None):
    """fft of the rows x[r hop : r hop + n], r < rows, of complex64 samples. out: (rows, n) complex64 in C order, not
    overlapping x"""
    if kernel_takes(n):
        return _accel.native.fft_hops(x, n, hop, rows, out=out)
    if not rows:
        return _given(np.zeros((0, n), np.complex64), out)
    return _given(fft(np.lib.stride_tricks.sliding_window_view(x, n)[:(rows - 1)*hop + 1:hop]), out)

def ifft_bins(X, bins, mask, first, ramp, turn, out=None):
    """A channel of a filter bank from its hops' transforms X (rows, n): turn[r] ramp[j] y[r, first + j], j < len(ramp),
    with y the inverse transforms of X[:, bins]*mask. All complex64 but the bins and the mask (float32). out: (rows,
    len(ramp)) complex64 in C order, not overlapping X"""
    if kernel_takes(len(bins)):
        return _accel.native.ifft_bins(X, bins, mask, first, ramp, turn, out=out)
    y = ifft(X[:, bins]*mask)[:, first:first + len(ramp)]
    return _given((y*(ramp[None, :]*turn[:, None])).astype(np.complex64), out)
