"""Spectra of a signal (`spectrogram`, `periodogram`) and spectral lines against their floor (`lines`)

Without a line, the power of a periodogram bin is exponential about its local mean, so a bin `r` times over the floor
happens with probability exp(-r); over K bins searched, the chance noise alone gives one that high is
P_fa = 1 - (1 - exp(-r))^K; the floor is itself estimated from about m bins, which makes the tail (1 + r/m)^-m instead.
A line is significant when P_fa is under `pfa`. The floor is the local median over ln 2 (robust to the lines).
"""
import functools

import numpy as np
from pysdrlib.fft import framed_psd

from .interp import parabolic_offset
from . import settings
from .fft import fft, rfft, kernel_takes
from .. import _strings
_s = _strings.of(__name__)

def bins_for(n, nfft):
    """`nfft`, or the power of two that leaves n samples at least 8 frames of it (16 bins at the least)"""
    return int(min(nfft, 2**int(np.log2(max(n//8, 16)))))

def periodogram(x, nfft, shift=True, real=False):
    """|FFT|^2 of Hann frames of x, nfft samples each and none overlapping, averaged over the whole ones (not normalized).
    shift: 0 Hz in the middle. real: x is real, and the bins are 0 to half the rate (`np.fft.rfftfreq`)"""
    x = np.asarray(x)
    k = len(x)//nfft
    if real:
        return np.mean(np.abs(rfft(x[:k*nfft].reshape(k, nfft)*np.hanning(nfft), axis=1))**2, axis=0)
    x = np.ascontiguousarray(x[:k*nfft], np.result_type(x.dtype, np.complex64))
    return framed_psd(x, nfft, window=np.hanning(nfft), shift=shift, output="sum", threads=1)/k

def spectrogram(x, Fs, nfft, overlap=0.5, hop=None, density=True):
    """P[t, f] (fftshifted, Hann window; power per Hz, or with `density` False |X|^2 as the transform gives it) and the
    hop (`hop` samples, or nfft*(1 - overlap))"""
    x = np.ascontiguousarray(x, dtype=np.complex64)
    hop = max(1, int(nfft*(1 - overlap))) if hop is None else int(hop)
    M = (len(x) - nfft)//hop + 1
    if M < 1:
        raise ValueError(_s.need_at_least_samples(nfft=nfft))
    win = _hann_win(nfft)
    # (in single precision where the kernel takes it; else in double: numpy's complex64 FFT is the slower)
    taper = win.astype(np.float32) if kernel_takes(nfft) else win
    frames = np.lib.stride_tricks.as_strided(x, (M, nfft), (x.strides[0]*hop, x.strides[0]))
    P, half = np.empty((M, nfft), np.float32), nfft//2
    step = max(1, settings.spectrogram.FFT_BINS//nfft) # (in batches: the products and transforms then stay in the cache)
    for i in range(0, M, step):
        X = fft(frames[i:i + step]*taper)
        p = X.real**2
        p += X.imag**2
        P[i:i + step, :half] = p[:, nfft - half:] # (fftshift)
        P[i:i + step, half:] = p[:, :nfft - half]
    if density:
        P *= np.float32(1/(np.sum(win**2)*Fs))
    return P, hop

@functools.lru_cache(maxsize=16)
def _hann_win(nfft):
    """The Hann window, float32 values held in double"""
    return np.hanning(nfft).astype(np.float32).astype(np.float64)

class Line:
    """A spectral line of a nonlinearity of the signal. kind: one of KINDS. freq: where it is (Hz; for x^M, M times the
    carrier offset). strength: its power over the local floor (linear). pfa: chance noise gives one that strong in the
    band searched. significant: pfa under the threshold asked for"""
    __slots__ = ("kind", "freq", "strength", "pfa", "significant")
    def __init__(self, kind, freq, strength, pfa, significant):
        self.kind, self.freq, self.strength, self.pfa, self.significant = kind, freq, strength, pfa, significant

    @property
    def db(self):
        return 10*np.log10(max(self.strength, 1e-30))

    def __str__(self):
        return f"{self.kind} line at {self.freq:.1f} Hz, {self.db:.1f} dB over the floor (P_fa {self.pfa:.1e})"

    __repr__ = __str__

def _floor(p, width):
    """Local mean of exponential bins: running median over `width` bins / ln 2"""
    width = max(5, int(width) | 1)
    if len(p) <= width:
        return np.full_like(p, np.median(p)/np.log(2))
    h = width//2
    pad = np.concatenate((p[h:0:-1], p, p[-2:-h-2:-1]))
    from numpy.lib.stride_tricks import sliding_window_view
    # Medians over a strided set of windows, interpolated: a full running median is slow for long spectra
    step = max(1, width//8)
    centers = np.arange(0, len(p), step)
    med = np.partition(sliding_window_view(pad, width)[centers], h, axis=1)[:, h] # (the median: width is odd)
    return np.interp(np.arange(len(p)), centers, med)/np.log(2)

def lines(z, Fs, lo, hi, pfa=1e-3, top=4, pad=2, width=None, exclude=None):
    """The strongest spectral lines of z (sampled at Fs) between lo and hi Hz

    Up to `top` Lines (negative frequencies allowed for a complex z), strongest first, each significant or not at `pfa`,
    and at least `exclude` Hz from a stronger one (default 4 bins)"""
    z = np.asarray(z)
    n = len(z)
    if n < 64:
        return []
    w = np.hanning(n)
    z = (z - np.mean(z))*w if np.isrealobj(z) else z*w
    N = pad*n
    P = np.abs(fft(z, N))**2/np.sum(w**2)
    f = np.fft.fftfreq(N, 1/Fs)
    order = np.argsort(f)
    P, f = P[order], f[order]
    width = width or 128*pad + 1
    fl = _floor(P, width)
    m = max(4.0, 0.43*width/pad) # Effective exponential samples behind a median floor (Hann: ~1.5 bins each)
    r = P/np.maximum(fl, 1e-300)
    band = (f >= lo) & (f <= hi)
    if not band.any():
        return []
    K = max(1, int(band.sum()//pad)) # independent bins searched
    idx = np.flatnonzero(band)
    exclude = 4*Fs/n if exclude is None else exclude
    out = []
    rb = r[idx].copy()
    for _ in range(top):
        j = int(np.argmax(rb))
        if rb[j] <= 0:
            break
        k = idx[j]
        d = parabolic_offset(*np.log(P[k-1:k+2] + 1e-300)) if 0 < k < N - 1 else 0.0
        fk = f[k] + min(max(d, -0.5), 0.5)*Fs/N # (a bin at the band's edge need be no peak: no vertex within it)
        s = float(r[k])
        q = np.exp(-m*np.log1p(s/m)) # One bin over s: (1 + s/m)^-m, the floor itself being an estimate
        p = float(-np.expm1(K*np.log1p(-min(q, 1 - 1e-16)))) # Any of K bins: 1 - (1 - q)^K
        out.append(Line(None, float(fk), s, p, p < pfa))
        rb[np.abs(f[idx] - f[k]) < exclude] = 0
    return out

@functools.lru_cache(maxsize=64)
def _window_terms(nfft, hop):
    """The Hann window's correlation between bins (lags 1..7) and between frames hop apart (lags 1, 2, ...)"""
    win = np.hanning(nfft)
    w2 = win**2
    e2 = w2.sum()
    rb = np.abs(fft(w2)[1:8])**2/e2**2
    lt = np.arange(1, int(np.ceil(nfft/hop)))
    rt = np.array([(win[j*hop:]*win[:nfft - j*hop]).sum()**2/e2**2 for j in lt])
    return rb, rt

@functools.lru_cache(maxsize=4096)
def _dof_cached(nfft, hop, M, k):
    rb, rt = _window_terms(nfft, hop)
    lags = np.arange(1, min(k, 8))
    cb = 1 + 2*np.sum((1 - lags/k)*rb[:len(lags)]) if len(lags) else 1.0
    lt = np.arange(1, min(M, len(rt) + 1))
    ct = 1 + 2*np.sum((1 - lt/M)*rt[:len(lt)]) if len(lt) else 1.0
    return k*M/(cb*ct)

def periodogram_dof(nfft, hop, M, k):
    """Degrees of freedom of the mean of k adjacent bins over M frames of a Hann periodogram (unit-mean exponential bins,
    correlated: neighbours through the window's spectrum, overlapping frames through its overlap)"""
    return _dof_cached(int(nfft), int(hop), int(max(M, 1)), int(max(k, 1)))
