"""FFTs: np.fft.fft and np.fft.ifft with a kernel behind them

    from rpps.math.fft import fft, ifft, rfft
    X = fft(x)                      # as np.fft.fft(x, n=None, axis=-1, norm=None, out=None), and ifft as np.fft.ifft
    fft(y, out=X)                   # into an array held between calls

The kernel (rpps._native: pysdrlib's FFT) takes 8 M points, M of no prime factors but 2, 3 and 5 (64, 96, 120, 8192, 8640...),
along any axis, in the precision of x: single stays single, anything else is double. `rfft` takes 16 M points of real
samples, in half the time of the complex transform. It spreads each transform over eight SIMD lanes and the transforms
over threads: several times numpy's rate. A transform's result doesn't depend on how many come at once, or on the CPU's
vector level. Other lengths are numpy's. rpps calls these, not np.fft's.

`out`: the result's array, of its exact shape and dtype. For a large batch transformed again and again it saves the
memory of a new result being mapped each call (on Windows a large part of the time)."""
import numpy as np

from .. import _accel

_SINGLE = (np.float32, np.complex64)
_DOUBLE = (np.float64, np.complex128, np.int64, np.int32, np.int16, np.int8, np.uint8, np.bool_)

def kernel_takes(n):
    """Whether transforms of n points run on the kernel"""
    return _accel.native is not None and _accel.native.fft_fits(n)

def _fits(out, shape, dtype):
    if out.shape != shape or out.dtype != dtype:
        raise ValueError(f"fft: out must be {dtype} of shape {shape}, not {out.dtype} of {out.shape}")

def _transform(a, n, axis, norm, inverse, out):
    x = np.asarray(a)
    t = x.dtype.type
    if x.ndim and x.size and (t in _SINGLE or t in _DOUBLE):
        length = x.shape[axis] if n is None else n
        if kernel_takes(length) and norm in (None, "backward", "ortho", "forward"):
            run = _accel.native.fft_rows if t in _SINGLE else _accel.native.fft_rows_d
            if axis != -1 and axis != x.ndim - 1:
                x = np.moveaxis(x, axis, -1)
            if x.shape[-1] != length: # (cut, or zeros after it)
                y = np.zeros(x.shape[:-1] + (length,), x.dtype)
                y[..., :min(length, x.shape[-1])] = x[..., :length]
                x = y
            dtype = np.dtype(np.complex64 if t in _SINGLE else np.complex128)
            x = np.ascontiguousarray(x, dtype)
            last = axis == -1 or axis == x.ndim - 1
            direct = None # (the kernel writes into `out` itself where it can)
            if out is not None:
                _fits(out, x.shape if last else np.moveaxis(x, -1, axis).shape, dtype)
                if last and out.flags.c_contiguous and out.flags.writeable:
                    direct = out.reshape(-1, length)
                    if np.shares_memory(out, x):
                        x = x.copy()
            y = run(x.reshape(-1, length), inverse, out=direct).reshape(x.shape)
            if norm in ("ortho", "forward"): # (the kernel's is "backward": 1/n on the way back)
                scale = np.sqrt(length) if norm == "ortho" else length
                y *= y.real.dtype.type(scale if inverse else 1/scale)
            if direct is not None:
                return out
            y = y if last else np.moveaxis(y, -1, axis)
            if out is None:
                return y
            out[...] = y
            return out
    return _given((np.fft.ifft if inverse else np.fft.fft)(a, n, axis, norm), out)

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

def autocorrelation(x, lags):
    """sum x[i] x[i + k] over what there is, for k = 0 .. lags-1, of real x (no mean taken off, not normalised). The
    transform is a power of 2 long: padding to twice len(x), where that has a large prime factor, takes 10x the time"""
    x = np.asarray(x)
    lags = min(int(lags), len(x))
    n = 1 << (len(x) + lags - 1).bit_length() if lags else 1
    return np.fft.irfft(np.abs(rfft(x, n))**2, n)[:lags]

def fft(a, n=None, axis=-1, norm=None, out=None):
    """np.fft.fft"""
    return _transform(a, n, axis, norm, False, out)

def ifft(a, n=None, axis=-1, norm=None, out=None):
    """np.fft.ifft"""
    return _transform(a, n, axis, norm, True, out)

def rfft(a, n=None, axis=-1, norm=None, out=None):
    """np.fft.rfft: the bins from 0 Hz to half the sample rate of real a, n // 2 + 1 of them. The kernel takes n of 16 M, M of
    no prime factors but 2, 3 and 5 (half the work of fft of the same samples); complex a, and other lengths, are numpy's"""
    x = np.asarray(a)
    t = x.dtype.type
    if x.ndim and x.size and (t is np.float32 or t in _DOUBLE and not x.dtype.kind == "c") and norm in (None, "backward", "ortho", "forward"):
        length = x.shape[axis] if n is None else n
        if _accel.native is not None and _accel.native.rfft_fits(length):
            single = t is np.float32
            if axis != -1 and axis != x.ndim - 1:
                x = np.moveaxis(x, axis, -1)
            if x.shape[-1] != length: # (cut, or zeros after it)
                y = np.zeros(x.shape[:-1] + (length,), x.dtype)
                y[..., :min(length, x.shape[-1])] = x[..., :length]
                x = y
            x = np.ascontiguousarray(x, np.float32 if single else np.float64)
            last = axis == -1 or axis == x.ndim - 1
            bins = length//2 + 1
            dtype = np.dtype(np.complex64 if single else np.complex128)
            direct = None
            if out is not None:
                _fits(out, x.shape[:-1] + (bins,) if last else np.moveaxis(np.empty(x.shape[:-1] + (bins,), bool), -1, axis).shape, dtype)
                if last and out.flags.c_contiguous and out.flags.writeable:
                    direct = out.reshape(-1, bins)
            run = _accel.native.rfft_rows if single else _accel.native.rfft_rows_d
            y = run(x.reshape(-1, length), out=direct).reshape(x.shape[:-1] + (bins,))
            if norm in ("ortho", "forward"): # (the kernel's is "backward": none on the way out)
                y *= y.real.dtype.type(1/np.sqrt(length) if norm == "ortho" else 1/length)
            if direct is not None:
                return out
            y = y if last else np.moveaxis(y, -1, axis)
            if out is None:
                return y
            out[...] = y
            return out
    return _given(np.fft.rfft(a, n, axis, norm), out)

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
