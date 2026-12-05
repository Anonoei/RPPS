"""FFT convolution for long filters"""
import numpy as np
from .. import settings

def fft_pays(nx, nh):
    """Is convolving nx samples with nh taps cheaper by FFT blocks than directly"""
    return not (nh < settings.convolve.DIRECT or nx < settings.convolve.MIN_SIGNAL or nh*8 > nx)

def convolve(x, h, mode="full"):
    """Convolution of the signal `x` with the filter `h` by overlap-add FFT blocks when that is cheaper than `np.convolve`

    mode: "full" (len(x) + len(h) - 1 samples), "same" (len(x), centred on the full output) or "valid" (len(x) - len(h) + 1, no edges)
    Real and complex inputs; the result is float32 / complex64 when both inputs are single precision, else double.
    """
    if mode not in ("full", "same", "valid"):
        raise ValueError(f"mode must be full, same or valid, not {mode!r}")
    x = np.asarray(x); h = np.asarray(h)
    if x.ndim != 1 or h.ndim != 1:
        raise ValueError("convolve takes 1-D signals")
    if len(x) < len(h) and mode == "valid": # Same as np.convolve: the shorter one is the filter
        x, h = h, x
    nx, nh = len(x), len(h)
    single = x.dtype in (np.float32, np.complex64) and h.dtype in (np.float32, np.complex64, np.float16)
    if not fft_pays(nx, nh):
        out = np.convolve(x, h, "full")
    else:
        cplx = np.iscomplexobj(x) or np.iscomplexobj(h)
        n = 1 << int(np.ceil(np.log2(8*nh)))        # FFT size: each block gives n - nh + 1 new samples
        step = n - nh + 1
        fwd, inv = (np.fft.fft, np.fft.ifft) if cplx else (np.fft.rfft, np.fft.irfft)
        kw = {} if cplx else {"n": n}
        dt = (np.complex64 if single else np.complex128) if cplx else (np.float32 if single else np.float64) # (numpy 2 keeps single precision through the FFT)
        H = fwd(h.astype(dt), n)
        nout = nx + nh - 1
        nb = -(-nout//step)
        # Overlap-save: the blocks are overlapping windows of the zero-padded signal (rows of a strided view, no copy), each
        # row's valid part (its last `step` samples) is the output of one stretch, so the output is the rows end to end
        xp = np.zeros((nb - 1)*step + n, dtype=dt)
        xp[nh - 1:nh - 1 + nx] = x
        win = np.lib.stride_tricks.sliding_window_view(xp, n)[::step][:nb]
        out = np.empty(nb*step, dtype=dt)
        group = max(1, settings.convolve.GROUP//n) # rows per FFT call: bounded memory
        for g in range(0, nb, group):
            y = inv(fwd(win[g:g + group], n, axis=1)*H, axis=1, **kw)
            out[g*step:(g + len(y))*step] = y[:, nh - 1:].reshape(-1)
        out = out[:nout]
    if mode == "same":
        s = (nh - 1)//2
        out = out[s:s + nx]
    elif mode == "valid":
        out = out[nh - 1:nx]
    dtype = (np.complex64 if np.iscomplexobj(out) else np.float32) if single else None
    return out.astype(dtype, copy=False) if dtype else out

def correlate(x, t):
    """sum_i x[n + i] conj(t[i]) at every n where the template t fits in x (len(x) - len(t) + 1 values, as
    np.correlate(x, t, "valid")), by FFT blocks when that is cheaper"""
    return convolve(x, np.conj(np.asarray(t)[::-1]), "valid")

def correlate_bank(x, templates):
    """`correlate(x, t)` for each row of `templates` (K, n), one at a time: complex64. The samples are transformed once for
    all of them, so many templates of one length cost about half what correlating each alone does"""
    x, t = np.asarray(x), np.asarray(templates)
    nx, nh = len(x), t.shape[1]
    if not fft_pays(nx, nh):
        for row in t:
            yield correlate(x, row).astype(np.complex64)
        return
    n = 1 << int(np.ceil(np.log2(8*nh))) # (overlap-save, as `convolve`)
    step = n - nh + 1
    nb = -(-(nx + nh - 1)//step)
    xp = np.zeros((nb - 1)*step + n, np.complex64)
    xp[nh - 1:nh - 1 + nx] = x
    X = np.fft.fft(np.lib.stride_tricks.sliding_window_view(xp, n)[::step][:nb], axis=1)
    group = max(1, settings.convolve.GROUP//n)
    for row in t:
        H = np.fft.fft(np.conj(row[::-1]).astype(np.complex64), n)
        out = np.empty(nb*step, np.complex64)
        for g in range(0, nb, group):
            y = np.fft.ifft(X[g:g + group]*H, axis=1)
            out[g*step:(g + len(y))*step] = y[:, nh - 1:].reshape(-1)
        yield out[nh - 1:nx]
