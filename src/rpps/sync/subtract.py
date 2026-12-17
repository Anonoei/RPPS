"""Decode and subtract (successive interference cancellation): take a decoded signal back out of the samples, so what it
covered can be decoded

A frame that decoded is known: encode it again, modulate it as it was sent, and `cancel` it. Where it is, its frequency,
its complex amplitude (and how that drifts) are estimated by least squares against that reference; what is left is the
residual. `successive` runs the loop: decode the strongest, subtract, decode what is left.

    ref = (rp.Data(bits) * code * constellation + rp.wave.PulseShape(pulse, sps)).data    # whatever sent it
    c = rp.sync.cancel(samples, ref, start=guess, search=8, cfo=f, cfo_span=0.001, window=512)
    c.residual                                                                             # decode this next
"""
from dataclasses import dataclass

import numpy as np

from .. import _strings
from ..math.fft import fft, ifft
from . import settings

_s = _strings.of(__name__)

@dataclass
class Cancelled:
    """What `cancel` found and left"""
    residual: np.ndarray # The samples without the signal (a copy; the same dtype)
    start: float         # Where reference[0] lies, in samples
    cfo: float           # Frequency over the reference's, cycles per sample
    gain: complex        # Complex amplitude over the reference's (the mean of `gains`), its phase at reference[0]
    gains: np.ndarray    # The amplitude of each sample of the overlap (`span`)
    span: tuple          # (first, past last) sample it was taken from
    removed: float       # Part of the energy in `span` that went

def cancel(samples, reference, start=0, search=0, cfo=0.0, cfo_span=0.0, window=None, refine=True):
    """Estimate how `reference` (complex samples at the samples' rate: the decoded frame sent again) lies in `samples`
    and subtract it

    start: the sample reference[0] is near; search: how many samples either way to look (an integer correlation first)
    cfo: its frequency offset in cycles per sample, near; cfo_span: how far either way to look (0: `cfo` is where the
        fine estimate starts)
    window: None for one complex amplitude over the whole frame, else the length in samples of a Hann window the
        amplitude is fitted over, sample by sample: it follows fading, drift and phase noise slower than the window, and
        takes with it about 2.5/window of any white noise there
    refine: fit the delay to a fraction of a sample and the frequency (Newton's method on the correlation; the reference
        should have 2 or more samples per symbol). False: start and cfo are taken as found

    Fitted over the part of the frame inside the samples, which may be cut at either end. Returns `Cancelled`.
    With one amplitude, what is left of the signal is about 2 (whatever else is there under it) / (its symbols): QPSK
    over 4000 symbols, 33 dB under the noise and interference, whether it stood 10 or 30 dB over them.
    """
    y = np.asarray(samples)
    if not np.iscomplexobj(y):
        raise ValueError(_s.cancel_complex_samples())
    r = np.asarray(reference).astype(np.complex128).reshape(-1)
    y = y.reshape(-1)
    L = len(r)
    total = float(np.vdot(r, r).real)
    if not L or not total > 0:
        raise ValueError(_s.cancel_an_empty_reference())
    start, cfo, search = float(start), float(cfo), int(search)
    if search or cfo_span:
        start, cfo = _coarse(y, r, total, int(round(start)), search, cfo, float(cfo_span))
    whole = int(np.floor(start))
    frac = start - whole
    # The reference delayed by frac, on the grid of samples from whole - settings.subtract.PAD
    M = 1 << int(np.ceil(np.log2(L + 2*settings.subtract.PAD)))
    spectrum = fft(np.concatenate((np.zeros(settings.subtract.PAD), r, np.zeros(M - L - settings.subtract.PAD))))
    k = np.fft.fftfreq(M)
    def delayed(d, derivative=0):
        S = spectrum*np.exp(-2j*np.pi*k*d)
        return ifft(S*(-2j*np.pi*k)**derivative)
    first = whole - settings.subtract.PAD
    a, b = max(0, first), min(len(y), first + L + 2*settings.subtract.PAD)
    if b - a <= 0:
        raise ValueError(_s.cancel_a_reference_at_lies_outside(start=start, len_y=len(y)))
    cut = slice(a - first, b - first)
    seg = y[a:b].astype(np.complex128)
    n = np.arange(a, b) - start # Time from reference[0]
    inside = float(np.sum(np.abs(delayed(frac)[cut])**2))
    if inside < settings.subtract.MIN_OVERLAP*total:
        raise ValueError(_s.cancel_under_of_the_reference_at(settings_subtract_min_overlap=settings.subtract.MIN_OVERLAP, start=start))
    if refine:
        mid = n - n.mean()
        d = frac
        for _ in range(settings.subtract.ITERATIONS):
            # Frequency: the maximum of |sum y conj(r) e^(-j w t)|^2
            z = seg*np.conj(delayed(d)[cut])*np.exp(-2j*np.pi*cfo*n)
            s0, s1, s2 = z.sum(), (z*(-2j*np.pi*mid)).sum(), (z*(-2j*np.pi*mid)**2).sum()
            step = _newton(s0, s1, s2, 0.5/L)
            cfo += step
            # Delay: the same, over the reference's shift
            e = seg*np.exp(-2j*np.pi*cfo*n)
            s0, s1, s2 = (np.vdot(delayed(d, i)[cut], e) for i in range(3))
            move = _newton(s0, s1, s2, 0.25)
            d = float(np.clip(d + move, frac - 1.0, frac + 1.0))
            if abs(move) < 1e-7 and abs(step) < 1e-9/L:
                break
        start += d - frac
        frac = d
        n = np.arange(a, b) - start
    model = delayed(frac)[cut]*np.exp(2j*np.pi*cfo*n)
    num = seg*np.conj(model)
    den = np.abs(model)**2
    if window is None or int(window) >= len(seg):
        gains = np.full(len(seg), num.sum()/den.sum())
    else:
        w = max(1, int(window))
        h = np.hanning(w + 2)[1:-1]
        top = _smooth(num, h)
        bottom = _smooth(den.astype(np.complex128), h).real
        floor = 1e-6*h.sum()*total/L # Past the frame's ends the reference is nothing: so is what is taken there
        gains = np.where(bottom > floor, top/np.maximum(bottom, floor), 0.0)
    taken = gains*model
    residual = y.copy()
    residual[a:b] = (seg - taken).astype(residual.dtype)
    before = float(np.sum(np.abs(seg)**2))
    removed = 0.0 if before == 0 else 1.0 - float(np.sum(np.abs(seg - taken)**2))/before
    weight = den.sum()
    return Cancelled(residual, start, cfo, complex((gains*den).sum()/weight), gains, (a, b), removed)

def successive(samples, find, limit=32, min_removed=0.0):
    """Decode and subtract until nothing more is found

    find(residual) -> None, or (item, reference, how): one signal decoded from the residual, the samples it was sent as,
    and `cancel`'s arguments for it ({"start": ..., "search": ...}). It is subtracted and `find` runs on what is left,
    up to `limit` times; a signal whose subtraction removes no more than `min_removed` of the energy under it ends the
    loop (a decode that is not there would be found again). Returns ([(item, Canceled)], residual)
    """
    out, residual = [], np.asarray(samples)
    while len(out) < limit:
        hit = find(residual)
        if hit is None:
            break
        item, reference, how = hit
        c = cancel(residual, reference, **how)
        if c.removed <= min_removed:
            break
        residual = c.residual
        out.append((item, c))
    return out, residual

def _smooth(x, h):
    """x convolved with the window h, the part aligned with x (by FFT)"""
    N = 1 << int(np.ceil(np.log2(len(x) + len(h))))
    full = ifft(fft(x, N)*fft(h, N))
    a = (len(h) - 1)//2
    return full[a:a + len(x)]

def _newton(s0, s1, s2, most):
    """The step to the maximum of |s0|^2, given its first and second derivatives s1, s2, at most `most`"""
    g = 2.0*float((s1*np.conj(s0)).real)
    h = 2.0*float(abs(s1)**2 + (s2*np.conj(s0)).real)
    if not h < 0: # Not near a maximum: uphill by a bounded step
        return float(np.sign(g))*most/4
    return float(np.clip(-g/h, -most, most))

def _coarse(y, r, total, start, search, cfo, span):
    """The integer start within `search` and the frequency within `span` of the largest correlation, each lag's
    normalized by the reference energy inside the samples"""
    L = len(r)
    N = 1 << int(np.ceil(np.log2(4*L))) if span else 0
    bins = f = None
    if span:
        f = np.fft.fftfreq(N)
        bins = np.nonzero(np.abs((f - cfo + 0.5) % 1.0 - 0.5) <= span + 0.5/N)[0]
    energy = np.concatenate(([0.0], np.cumsum(np.abs(r)**2)))
    turn = np.exp(-2j*np.pi*cfo*np.arange(L))
    best, found = -1.0, (float(start), cfo)
    for lag in range(start - search, start + search + 1):
        a, b = max(0, -lag), min(L, len(y) - lag) # The part of the reference inside
        if b <= a or energy[b] - energy[a] < settings.subtract.MIN_OVERLAP*total:
            continue
        z = y[lag + a:lag + b]*np.conj(r[a:b])
        if span:
            padded = np.zeros(N, dtype=np.complex128)
            padded[a:b] = z
            power = np.abs(fft(padded)[bins])**2
            i = int(np.argmax(power))
            value, freq = float(power[i]), float(f[bins[i]])
        else:
            value, freq = float(np.abs(np.dot(z, turn[a:b]))**2), cfo
        value /= energy[b] - energy[a]
        if value > best:
            best, found = value, (float(lag), freq)
    return found
