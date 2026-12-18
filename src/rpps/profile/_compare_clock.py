"""The sample clock of one recording against another's (rpps.profile.compare): how far apart the two ends' clocks are and
the fraction of a sample one is late, taken off by resampling

The delay is measured in windows along the recordings, on how their frequency goes from sample to sample (which a carrier
offset, gain and phase leave alone), and a line fitted through the windows: its slope is the clocks', its intercept the
delay. Resampling and measuring again takes off what the first fit left."""
import numpy as np

from . import settings


def _turns(v):
    v = v - v.mean() # (LO leakage is no part of how the frequency goes)
    d = v[1:]*np.conj(v[:-1])
    return np.imag(d*np.exp(-1j*np.angle(d.sum())))

def _delay(u, v, reach):
    """(where in u the window v lies best, to a fraction of a sample, how alike they are there); u is `reach` longer either end"""
    v = v - v.mean()
    size = 1 << int(len(u) - 1).bit_length()
    c = np.fft.irfft(np.fft.rfft(u, size)*np.conj(np.fft.rfft(v, size)), size)[:2*reach + 1]
    k = int(np.argmax(c))
    part = u[k:k + len(v)] - u[k:k + len(v)].mean()
    scale = np.sqrt(np.dot(part, part)*np.dot(v, v))
    if scale <= 0 or k == 0 or k == 2*reach:
        return 0.0, 0.0
    l, m, r = c[k - 1], c[k], c[k + 1]
    frac = 0.5*(l - r)/(l - 2*m + r) if l - 2*m + r < 0 else 0.0
    return k - reach + frac, float(m/scale)

def _line(x, ref, lag):
    """(intercept, slope) of x's index less ref's along ref, from about `lag`; None where it can't be measured"""
    c = settings.compare
    u, v = _turns(x), _turns(ref)
    first, last = max(0, -lag), min(len(v), len(u) - lag)
    if last - first < 8192:
        return None
    count = min(c.CLOCK_WINDOWS, (last - first)//4096)
    width = min(8192, (last - first)//count)
    at, found = [], []
    reach, guess = c.CLOCK_REACH, float(lag)
    for start in np.linspace(first, last - width, count).astype(int):
        o = start + int(round(guess)) - reach
        if o < 0 or o + width + 2*reach > len(u):
            continue
        d, alike = _delay(u[o:o + width + 2*reach], v[start:start + width], reach)
        if alike > c.UNLIKE:
            here = int(round(guess)) + d
            at.append(start + width/2)
            found.append(here)
            guess = here # (the next window is looked for where this one was)
    if len(at) < 2:
        return None
    at, found = np.array(at), np.array(found)
    good = np.ones(len(at), bool)
    intercept = slope = None
    for _ in range(3):
        slope, intercept = np.polyfit(at[good], found[good], 1)
        off = np.abs(found - slope*at - intercept)
        kept = off <= max(5*np.median(off[good]), 1e-3)
        if kept.sum() < 2 or (kept == good).all():
            break
        good = kept
    return float(intercept), float(slope)

def _resample(x, start, step, count, taps=64):
    """x at start + step*m for m in 0 .. count-1, by a Kaiser-windowed sinc; zero outside x"""
    half = taps//2
    out = np.zeros(count, np.complex128)
    padded = np.concatenate((np.zeros(taps), x, np.zeros(taps + 1)))
    k = np.arange(-half + 1, half + 1)
    phases = 1024 # (the kernel at this many fractions of a sample, and between them by a straight line)
    d = (np.arange(phases + 2)/phases)[:, None] - k[None, :]
    table = np.sinc(d)*np.i0(9.0*np.sqrt(np.clip(1 - (d/half)**2, 0, 1)))/np.i0(9.0)
    for a in range(0, count, 1 << 14):
        t = start + step*np.arange(a, min(a + (1 << 14), count))
        whole = np.floor(t).astype(np.int64)
        row = (t - whole)*phases
        low = row.astype(np.int64)
        part = (row - low)[:, None]
        w = table[low]*(1 - part) + table[low + 1]*part
        idx = whole[:, None] + k[None, :] + taps
        inside = (idx >= 0).all(axis=1) & (idx < len(padded)).all(axis=1)
        out[a:a + len(t)][inside] = (padded[idx[inside]]*w[inside]).sum(axis=1)
    return out

def _alike(x, ref, lag):
    """how alike the two are along their length, by windows of how their frequency goes"""
    u, v = _turns(x), _turns(ref)
    first, last = max(0, -lag) + 1, min(len(v), len(u) - lag) - 1
    total = 0.0
    for start in np.linspace(first, max(first, last - 8192), 16).astype(int):
        a, b = u[start + lag:min(start + 8192, last) + lag], v[start:min(start + 8192, last)]
        scale = np.sqrt(np.dot(a, a)*np.dot(b, b))
        total += np.dot(a, b)/scale if scale > 0 else 0.0
    return total/16

def onto(x, ref, lag):
    """(x on ref's sample clock, still `lag` samples late, or None where it is on it already or it can't be told)"""
    fit = _line(x, ref, lag)
    if fit is None:
        return None
    b, e = fit
    least = settings.compare.CLOCK_LEAST
    if abs(e)*len(ref) < least and abs(b - round(b)) < least:
        return None
    for _ in range(2): # (what the first fit left, measured on the result)
        L = int(round(b))
        count = L + int((len(x) - 1 - b)/(1 + e)) + 1
        y = _resample(x, b - (1 + e)*L, 1 + e, max(count, 0))
        left = _line(y, ref, L)
        if left is None:
            break
        db, de = left[0] - L, left[1]
        b, e = b + (1 + e)*db, (1 + e)*(1 + de) - 1
    L = int(round(b))
    count = L + int((len(x) - 1 - b)/(1 + e)) + 1
    y = _resample(x, b - (1 + e)*L, 1 + e, max(count, 0))
    return y if _alike(y, ref, L) > _alike(x, ref, int(round(fit[0]))) else None
