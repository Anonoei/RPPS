"""Where two recordings of a signal differ in frequency (rpps.profile.compare): occupied bandwidth, and inside the
signal's band the stretches one has more power in and the lines one has and the other not

Only what is the signal's. What a transmit or receive chain adds is not a difference: a carrier offset is taken off first, a line at the capture's own 0 Hz is LO leakage, and what is outside the signal's band is a
spur or the noise floor. A conjugated copy (I and Q swapped) is said, and compared the right way round. Power spectra, each as a part of its own total, so the two need not carry the same data"""
import numpy as np
from pysdrlib import units

from . import settings


def _psd(x, n):
    """Welch's power spectrum of x in n bins, 0 Hz in the middle, summing to 1"""
    w = np.hanning(n + 1)[:n]
    hop = n//2
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    p = np.zeros(n)
    for i in range(0, len(frames), 256):
        p += (np.abs(np.fft.fft(frames[i:i + 256]*w, axis=1))**2).sum(axis=0)
    p = np.fft.fftshift(p)
    total = p.sum()
    return p/total if total > 0 else p

def _size(samples, most):
    return int(min(most, 1 << max(int(samples//4).bit_length() - 1, 4)))

def _db(p):
    return 10*np.log10(np.maximum(p, 1e-30))

def _shift(a, b):
    """(bins a is above b in frequency, how alike the two are there: a correlation, 1 the same shape)"""
    top = max(a.max(), b.max())
    u, v = (np.maximum(_db(q), _db(top) - settings.compare.RANGE_DB) for q in (a, b))
    u, v = u - u.mean(), v - v.mean()
    scale = np.sqrt(np.sum(u*u)*np.sum(v*v))
    if scale <= 0:
        return 0.0, 1.0
    c = np.real(np.fft.ifft(np.fft.fft(u)*np.conj(np.fft.fft(v))))/scale
    k = int(np.argmax(c))
    if c[0] >= c[k] - 1e-9:
        k = 0
    l, m, r = c[k - 1], c[k], c[(k + 1) % len(c)]
    frac = 0.5*(l - r)/(l - 2*m + r) if l - 2*m + r < 0 else 0.0
    n = len(c)
    return ((k + frac + n/2) % n) - n/2, float(m)

def _occupied(p):
    """(low, high) of the band holding all but 1% of the power over the noise floor, as parts of the sample rate"""
    floor = np.percentile(p, 10)
    if p.max() > 10*floor: # (a signal that fills its capture has no floor to take off)
        p = np.maximum(p - 2*floor, 0)
    c = np.cumsum(p/p.sum())
    lo, hi = np.searchsorted(c, (0.005, 0.995))
    return lo/len(p) - 0.5, (min(hi, len(p) - 1) + 1)/len(p) - 0.5

def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return list(zip(edges[::2], edges[1::2]))

def _sense(x, ref):
    """How alike the two's frequency goes, sample to sample, at their best lag: near 1 the same signal, near -1 the same
    conjugated (I and Q swapped), near 0 other data. A carrier offset is taken off with each one's mean"""
    n = min(len(x), len(ref), settings.compare.SEARCH)
    def turns(v):
        v = v[:n] - v[:n].mean()
        d = v[1:]*np.conj(v[:-1])
        u = np.imag(d*np.exp(-1j*np.angle(d.sum())))
        return u - u.mean()
    a, b = turns(x), turns(ref)
    scale = np.sqrt(np.dot(a, a)*np.dot(b, b))
    if scale <= 0:
        return 0.0
    size = 1 << int(2*n - 1).bit_length()
    c = np.fft.irfft(np.fft.rfft(a, size)*np.conj(np.fft.rfft(b, size)), size)
    return float(c[np.argmax(np.abs(c))]/scale)

class Spectrum:
    """What differs in frequency between x and ref. Frequencies are in Hz with a sample rate, else parts of it.
    occupied: ((low, high) of x, of ref), 99% of the power, both where x has the signal. bands: [(low, high, dB x has over
    ref)]. lines: [(frequency, dB over ref)], narrow ones. Both inside the reference's band
    shift, conjugate: what was taken off first, for `compare` to take off the samples too: x's carrier above ref's as
    a part of the sample rate (to a fraction of a bin), and whether x is conjugated"""
    def __init__(self, x, ref, Fs=None):
        c = settings.compare
        self.Fs = Fs
        rate = Fs or 1.0
        samples = min(len(x), len(ref))
        self.enough = samples >= 256
        self.shift, self.occupied, self.bands, self.lines, self.conjugate = 0.0, None, [], [], False
        if not self.enough:
            return
        if _sense(x, ref) < -c.UNLIKE:
            self.conjugate = True
            x = np.conj(x)
        fine = _size(samples, c.FINE_BINS)
        shift, alike = _shift(_psd(x, fine), _psd(ref, fine))
        if abs(shift) >= c.OFFSET_BINS and alike > c.ALIKE:
            self.shift = shift/fine
            ref = ref*np.exp(2j*np.pi*self.shift*np.arange(len(ref)))
        n = _size(samples, c.BINS)
        px, pr = _psd(x, n), _psd(ref, n)
        wide = [px.copy(), pr.copy()] # (what occupied bandwidth is read from: without the lines only one has)
        floor = max(px.max(), pr.max())*10**(-c.RANGE_DB/10)
        d = _db(np.maximum(px, floor)) - _db(np.maximum(pr, floor))
        at = lambda k: (k/n - 0.5)*rate
        for sign in (1, -1):
            for a, b in _runs(sign*d > c.BAND_DB):
                peak = a + int(np.argmax(sign*d[a:b]))
                if int(np.sum(sign*d[a:b] > sign*d[peak] - 6)) <= c.LINE_BINS: # (narrow at its top: a window spreads a strong line's foot)
                    if sign*d[peak] > c.LINE_DB:
                        self.lines.append((at(peak), float(d[peak])))
                        k = 0 if sign > 0 else 1
                        wide[k][a:b] = np.minimum(px[a:b], pr[a:b])
                else:
                    self.bands.append((at(a), at(b), float(np.median(d[a:b]))))
        (lo, hi), (rlo, rhi) = _occupied(wide[0]), _occupied(wide[1])
        self.occupied = ((lo*rate, hi*rate), (rlo*rate, rhi*rate))
        edge, leak = rate/n, c.LINE_BINS*rate/n
        self.bands = [(max(a, rlo*rate), min(b, rhi*rate), v) for a, b, v in self.bands
                      if min(b, rhi*rate) - max(a, rlo*rate) > c.LINE_BINS*edge]
        self.lines = [(q, v) for q, v in self.lines if rlo*rate < q < rhi*rate and not (v > 0 and abs(q) <= leak)]
        self.bands.sort(key=lambda v: -abs(v[2])*(v[1] - v[0]))
        self.lines.sort(key=lambda v: -abs(v[1]))

    def in_band(self, x):
        """x without what is well outside the reference's band: a spur or noise there is not an error of the signal.
        A signal that fills most of its capture has no outside"""
        if not self.enough or not len(x):
            return x
        rate = self.Fs or 1.0
        lo, hi = (v/rate for v in self.occupied[1])
        half, mid, edge = 0.625*(hi - lo), 0.5*(lo + hi), 0.125*(hi - lo)
        if half + edge > 0.45:
            return x
        d = np.abs(np.fft.fftfreq(len(x)) - mid)
        keep = 0.5 + 0.5*np.cos(np.pi*np.clip((d - half)/edge, 0, 1)) # (a soft edge: a wrong frame stays in its frame)
        return np.fft.ifft(np.fft.fft(x)*keep)

    def _f(self, f, signed=True):
        if self.Fs:
            s = units.format(abs(f), "Hz", precision=4)
        else:
            s = f"{100*abs(f):.3g}%"
        return ("-" if f < 0 else "+" if signed else "") + s

    def text(self):
        if not self.enough:
            return "spectrum: too few samples to compare"
        c = settings.compare
        lines = []
        if self.conjugate:
            lines.append("  the transmission is the reference conjugated: I and Q swapped, or the spectrum inverted")
        (lo, hi), (rlo, rhi) = self.occupied
        w, rw = hi - lo, rhi - rlo
        if rw > 0 and abs(w/rw - 1) > c.WIDTH:
            lines.append(f"  it occupies {self._f(w, False)}, the reference {self._f(rw, False)} ({100*(w/rw - 1):+.0f}%)")
        for a, b, v in self.bands[:c.BANDS]:
            lines.append(f"  {self._f(a)} to {self._f(b)}: {abs(v):.1f} dB {'more' if v > 0 else 'less'} than the reference")
        if len(self.bands) > c.BANDS:
            lines.append(f"  and {len(self.bands) - c.BANDS} more bands")
        for f, v in self.lines[:c.LINES]:
            lines.append(f"  a line at {self._f(f)}, {abs(v):.0f} dB {'over the reference' if v > 0 else 'under it: the reference has one there'}")
        if len(self.lines) > c.LINES:
            lines.append(f"  and {len(self.lines) - c.LINES} more lines")
        if not lines:
            return f"spectrum: the same, within {c.BAND_DB:g} dB"
        unit = "" if self.Fs else " (frequencies in % of the sample rate: give --fs for Hz)"
        return "\n".join([f"spectrum:{unit}"] + lines)
