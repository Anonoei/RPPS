"""Boxes' edges fitted again on a finer spectrum of the capture"""
import copy

import numpy as np
from ....math.fft import fft

def refit_boxes(source, sigs, samples=2**21, nfft=2**18, drop=10.0, q=95, move=0.08, widths=(0.8, 1.3)):
    """The survey's boxes fitted to their signals in a fine spectrum of the capture: `samples` read once (source.peek),
    the `q`th percentile over time of an `nfft`-bin spectrum (bursts and TDD carriers at their full level), each box's
    edges where it falls `drop` dB under the box's top (at most halfway down to the floor around it, a weak carrier's),
    walking out from its strongest point; a box under 6 dB over that floor keeps the survey's. The survey's own spectrum is
    short and coarse: it places some boxes off their signal (wider, narrower, beside it). A fit that runs out of the
    span looked at (1.5 box widths each side: the signal is part of something wider) or changes the width more than 3x
    keeps the survey's box; so does one that moves the centre under `move` of the width with the width within `widths`
    times (the two measure a carrier differently: occupied power, edges). Returns the boxes, refitted ones as copies
    (`refit` set). Checked by hand on recorded signals: boxes off their one signal mostly move onto it, well placed ones
    seldom move far, and a box's width comes to the carrier's -10 dB width, whatever share of its power the survey's box
    held"""
    if not sigs or not hasattr(source, "peek"):
        return list(sigs)
    try:
        x = np.asarray(source.peek(samples))
    except Exception:
        return list(sigs)
    n = 1 << int(np.log2(max(16, min(nfft, len(x)//4))))
    if len(x) < 4*n or n < 4096:
        return list(sigs)
    Fs = float(source.Fs)
    seg = x[:len(x)//n*n].reshape(-1, n)[:16]
    w = np.hanning(n).astype(np.float32)
    P = np.empty((len(seg), n), np.float32)
    for j, v in enumerate(seg):
        P[j] = np.fft.fftshift(np.abs(fft(v*w))**2)
    pk = 10*np.log10(np.percentile(P, q, axis=0) + 1e-30)
    del P
    f = np.fft.fftshift(np.fft.fftfreq(n, 1/Fs))
    out = []
    for s in sigs:
        if getattr(s, "holds", 0) or not getattr(s, "width", None) or getattr(s, "merged", None):
            out.append(s)
            continue
        span = np.flatnonzero(np.abs(f - s.mid) <= 1.5*s.width)
        inb = np.flatnonzero(np.abs(f - s.mid) <= s.width/2)
        if len(inb) < 8:
            out.append(s)
            continue
        k = max(1, len(span)//200)
        p = np.convolve(pk[span], np.ones(k)/k, mode="same")
        fs = f[span]
        box = (np.abs(fs - s.mid) <= s.width/2)
        top_i = int(np.flatnonzero(box)[np.argmax(p[box])])
        # Down `drop` dB, but not into the floor (the span's lowest): a weak carrier's edges are halfway down to it
        hi90, floor = np.percentile(p[box], 90), np.percentile(p, 10)
        if hi90 - floor < 6.0: # (too weak over the floor to place its edges)
            out.append(s)
            continue
        thr = max(hi90 - drop, floor + 0.5*(hi90 - floor))
        a = top_i
        while a > 0 and p[a - 1] > thr:
            a -= 1
        b = top_i
        while b < len(p) - 1 and p[b + 1] > thr:
            b += 1
        mid, width = 0.5*(fs[a] + fs[b]), fs[b] - fs[a]
        rest = box.copy()
        rest[a:b + 1] = False
        # More in the box than this signal (carriers side by side: the notch split's to cut, not this to drop)
        others = np.count_nonzero(p[rest] > thr) > 0.1*np.count_nonzero(box)
        wide = width > 2*s.width and abs(mid - s.mid) > 0.2*s.width # (widened far and moved: into a neighbour)
        if others or wide or a == 0 or b == len(p) - 1 or not (s.width/3 <= width <= 3*s.width) or \
           (abs(mid - s.mid) < move*s.width and widths[0] <= width/s.width <= widths[1]):
            out.append(s)
            continue
        r = copy.copy(s)
        r.mid, r.width = float(mid), float(width)
        r.lo, r.hi = r.mid - r.width/2, r.mid + r.width/2
        r.refit = (s.mid, s.width)
        out.append(r)
    return out

def centre_band(x, Fs, mid, bw, bins=256, over=6.0, spectra=None):
    """(where the band holding `mid` is centred, from mid [Hz], within +-bw/2; its width [Hz]): the run of a spectrum's
    bins (`bins` across 2 bw about mid) over the floor by `over` dB that holds mid, or the strongest bin near it; (0.0,
    None) with none. A box the survey made of a line inside a wide signal (an LTE carrier's) is off its centre by up to
    half the signal. spectra: a dict x's spectra are kept in, for the signals of one capture to share"""
    n = 1 << int(np.ceil(np.log2(max(64, bins*Fs/(2*bw)))))
    m = len(x)//n
    if m < 4:
        return 0.0, None
    spectra = {} if spectra is None else spectra
    if (n, m) not in spectra:
        seg = np.asarray(x[:m*n]).reshape(m, n)*np.hanning(n)
        spectra[n, m] = np.fft.fftshift(np.mean(np.abs(fft(seg, axis=1))**2, axis=0))
    P = spectra[n, m]
    f = np.fft.fftshift(np.fft.fftfreq(n, 1/Fs)) - mid
    near = np.abs(f) <= bw
    if near.sum() < 8:
        return 0.0, None
    db = 10*np.log10(P[near] + 1e-30)
    fn = f[near]
    on = db > np.percentile(10*np.log10(P + 1e-30), 10) + over
    k = int(np.argmin(np.abs(fn)))
    if not on[k]:
        cand = np.flatnonzero(on & (np.abs(fn) <= bw/2))
        if not len(cand):
            return 0.0, None
        k = int(cand[np.argmax(db[cand])])
    a = b = k
    while a > 0 and on[a - 1]:
        a -= 1
    while b < len(on) - 1 and on[b + 1]:
        b += 1
    c = 0.5*(fn[a] + fn[b])
    return float(np.clip(c, -bw/2, bw/2)), float(min(fn[b] - fn[a] + (fn[1] - fn[0]), bw))
