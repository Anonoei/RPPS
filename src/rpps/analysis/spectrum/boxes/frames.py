"""The spectrogram every step reads, the statistics of its means, and small operations on its masks"""
import functools
from dataclasses import dataclass, field

import numpy as np

from ....math.fft import kernel_takes

from ....math.mask import runs
from ... import settings
from ....math.fft import fft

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

@functools.lru_cache(maxsize=1)
def _smooth():
    """The 5-smooth sizes (2^a 3^b 5^c) up to 2^18, sorted: FFTs of these are fast"""
    out, p2 = [], 1
    while p2 <= 1 << 18:
        p3 = p2
        while p3 <= 1 << 18:
            p5 = p3
            while p5 <= 1 << 18:
                out.append(p5)
                p5 *= 5
            p3 *= 3
        p2 *= 2
    return np.array(sorted(out))

def _nfft_at(Fs, bin_hz, N=None, frames=1):
    """The FFT size for bins of bin_hz at Fs: the 5-smooth size nearest Fs/bin_hz, settings.capture.MIN_BINS at least
    (a narrow capture is read finer), 64 to 2^18; at most N/frames, the 5-smooth size under it (a capture too short for
    that width is read coarser)"""
    from ... import settings
    sm = _smooth()
    n = int(sm[np.argmin(np.abs(sm - max(Fs/bin_hz, settings.capture.MIN_BINS)))])
    if N is not None:
        n = min(n, int(sm[sm <= max(64, N//frames)][-1]))
    return int(np.clip(n, 64, 1 << 18))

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

    @functools.cached_property
    def freq(self):
        return (np.arange(self.nfft) - self.nfft//2)*self.bin_hz

    @property
    def T(self):
        """The span the frames cover [s]"""
        return ((self.M - 1)*self.hop + self.nfft)/self.Fs

    def band(self, a, b):
        """Each frame's mean over bins a..b of the whitened frames"""
        return self.Pw[:, a:b].sum(axis=1, dtype=np.float64)/max(b - a, 1)
