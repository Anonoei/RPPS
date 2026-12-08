"""The spectrogram every step reads, the statistics of its means, and small operations on its masks"""
import functools
from dataclasses import dataclass, field

import numpy as np

from ....math.fft import kernel_takes

from ....math.mask import runs
from ... import settings
from ....math.fft import fft

@functools.lru_cache(maxsize=1024)
def _norm_isf(p):
    """z with P(N(0,1) > z) = p (Acklam's rational approximation, ~1e-9)"""
    p = float(np.clip(p, 1e-300, 1 - 1e-16))
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    q = min(p, 1 - p)
    if q < 0.02425:
        r = np.sqrt(-2*np.log(q))
        z = (((((c[0]*r + c[1])*r + c[2])*r + c[3])*r + c[4])*r + c[5])/((((d[0]*r + d[1])*r + d[2])*r + d[3])*r + 1)
    else:
        r = q - 0.5
        s = r*r
        z = (((((a[0]*s + a[1])*s + a[2])*s + a[3])*s + a[4])*s + a[5])*r/(((((b[0]*s + b[1])*s + b[2])*s + b[3])*s + b[4])*s + 1)
    return -z if p <= 0.5 else z # z above is the lower quantile of q

def _gamma_isf(p, n):
    """x with P(X > x) = p for X the mean of n unit exponentials (Gamma(n, 1/n)): Wilson-Hilferty"""
    v = 1/(9*float(n))
    return max(1 - v + _norm_isf(p)*np.sqrt(v), 1e-3)**3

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

def _dof(nfft, hop, M, k):
    """Degrees of freedom of the mean of k adjacent bins over M frames of a Hann periodogram (unit-mean exponential bins,
    correlated: neighbours through the window's spectrum, overlapping frames through its overlap)"""
    return _dof_cached(int(nfft), int(hop), int(max(M, 1)), int(max(k, 1)))

def _box(z, k):
    """Centred mean of k bins (same length; the ends average what they have)"""
    k = int(k)
    if k <= 1:
        return np.asarray(z, float)
    n = len(z)
    c = np.concatenate(([0.0], np.cumsum(z, dtype=np.float64)))
    i = np.arange(n)
    lo = np.clip(i - k//2, 0, n)
    hi = np.clip(i - k//2 + k, 0, n)
    return (c[hi] - c[lo])/(hi - lo)

def _close(m, gap=3):
    """A mask with its holes of up to `gap` points filled (where widths' detections meet they can leave a bin out)"""
    s, e = runs(~m)
    inner = (s > 0) & (e < len(m)) & (e - s <= gap)
    m = m.copy()
    for a, b in zip(s[inner], e[inner]):
        m[a:b] = True
    return m

def _paint(n, starts, stops, values=None):
    """A mask (and the most of `values` per bin) over n bins from spans that may overlap"""
    starts, stops = np.clip(starts, 0, n), np.clip(stops, 0, n)
    d = np.bincount(starts, minlength=n + 1) - np.bincount(stops, minlength=n + 1)
    m = np.cumsum(d[:n]) > 0
    if values is None:
        return m, None
    v = np.full(n, -np.inf, np.float32)
    lens = np.maximum(stops - starts, 0)
    if lens.sum():
        idx = np.repeat(starts - np.concatenate(([0], np.cumsum(lens)[:-1])), lens) + np.arange(lens.sum())
        np.maximum.at(v, idx, np.repeat(np.asarray(values, np.float32), lens))
    return m, v

def spectrogram(x, Fs, nfft, overlap=0.5):
    """P[t, f] (fftshifted, power per Hz) and the hop"""
    x = np.ascontiguousarray(x, dtype=np.complex64)
    hop = max(1, int(nfft*(1 - overlap)))
    M = (len(x) - nfft)//hop + 1
    if M < 1:
        raise ValueError(f"Need at least {nfft} samples")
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
    P *= np.float32(1/(np.sum(win**2)*Fs))
    return P, hop

@functools.lru_cache(maxsize=16)
def _hann_win(nfft):
    """The Hann window, float32 values held in double"""
    return np.hanning(nfft).astype(np.float32).astype(np.float64)

def _run_min(v, w):
    """Minimum over each window of 2w+1 centred on each point (the ends held at their value): van Herk / Gil-Werman, the
    minima of blocks of the window's length from each side, O(n) whatever the window"""
    n, W = len(v), 2*w + 1
    pad = np.concatenate((np.full(w, v[0]), v, np.full(w + (-(n + 2*w)) % W, v[-1])))
    blk = pad.reshape(-1, W)
    pre = np.minimum.accumulate(blk, axis=1).ravel()
    suf = np.minimum.accumulate(blk[:, ::-1], axis=1)[:, ::-1].ravel()
    i = np.arange(n)
    return np.minimum(suf[i], pre[i + W - 1])

def _nfft_for(N, frames=16):
    """The FFT size for N samples: a power of two N/frames or under (64 to 65536)"""
    return 1 << int(np.clip(np.floor(np.log2(max(N//frames, 64))), 6, 16))

@dataclass
class _Spectrum:
    """What every span's measurement reads: one capture, or the frames a Finder holds this step"""
    x: np.ndarray           # the samples (None: a Finder; bursts are then timed by the frames)
    Z: np.ndarray           # the mean spectrum over the floor
    A: np.ndarray           # the mean spectrum
    Pw: np.ndarray          # each frame over the floor (M, nfft)
    floor: np.ndarray
    det: object             # the _Detector
    score: np.ndarray       # per bin: dB over the threshold that marked it
    nfft: int
    hop: int
    M: int
    Fs: float
    cf: float
    cut: tuple              # the usable bins (a, b)
    drop_db: float
    min_bins: int
    min_across: int
    fine: dict = field(default_factory=dict) # {nfft: frames over the floor} of the shorter transforms bursts are timed on

    @property
    def bin_hz(self):
        return self.Fs/self.nfft

    @property
    def freq(self):
        return (np.arange(self.nfft) - self.nfft//2)*self.bin_hz

    @property
    def T(self):
        """The span the frames cover [s]"""
        return ((self.M - 1)*self.hop + self.nfft)/self.Fs

    def band(self, a, b):
        """Each frame's mean over bins a..b of the whitened frames"""
        return self.Pw[:, a:b].sum(axis=1, dtype=np.float64)/max(b - a, 1)
