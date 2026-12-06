"""One box cut into the carriers it holds: by the notches of its own spectrum, or by the symbol rate its lines show"""
import copy

import numpy as np

from .capture import survey
from ....math.fft import fft

def carriers_in(sig, samples, Fs, depth=4.0, q=95, bins=400, min_frac=1/40, ripple=4.0, edge=15.0):
    """The carriers in box `sig` that a fine spectrum of `samples` (its channel: centred on it, at `Fs`) shows apart: the box's
    `q`th-percentile spectrum over time (bursts and TDD carriers at their full level, not averaged down) at `bins`
    bins across it, cut at each valley `depth` dB under the lower of the peaks either side (`ripple` times the
    spectrum's own ripple when that is more: a noisy estimate's dips aren't notches), within where it is less than
    `edge` dB under its top (the channel filter's skirts aren't valleys); each piece the span of its bins over
    halfway from its top to the valleys bounding it, pieces under `min_frac` of the box dropped. Signals of the
    capture, two or more, else [] (the survey's own spectrum is too coarse and too short to see notches between
    carriers a few tens of kHz apart). Under 8 rows over the percentile (a short capture, bursts): [] (a spectrum
    that rough has notches on its noise). Checked by hand on recorded signals: it splits most boxes that hold several
    signals, and seldom one that holds one"""
    if not len(samples) or not sig.width:
        return []
    x = samples
    n = 1 << int(np.ceil(np.log2(max(16, bins*Fs/sig.width))))
    if len(x) < 8*n:
        return []
    seg = x[:len(x)//n*n].reshape(-1, n)[:256]
    if len(seg)*(1 - q/100) < 8: # (the percentile from a row or two: a bin's spread is +-5 dB, notches on noise)
        return []
    P = np.abs(np.fft.fftshift(fft(seg*np.hanning(n), axis=1), axes=1))**2
    f = np.fft.fftshift(np.fft.fftfreq(n, 1/Fs))
    inb = np.abs(f) <= sig.width/2 # (the channel is centred on the box)
    raw = 10*np.log10(np.percentile(P[:, inb], q, axis=0) + 1e-30)
    fb = f[inb]
    k = max(1, len(raw)//80)
    p = np.convolve(raw, np.ones(k)/k, mode="same")
    core = np.flatnonzero(p > np.percentile(p, 95) - edge)
    if len(core) < 8:
        return []
    i0 = core[0]
    v = p[i0:core[-1] + 1]
    wide = np.convolve(raw, np.ones(4*k)/(4*k), mode="same")[i0:core[-1] + 1]
    need = max(depth, ripple*1.4826*np.median(np.abs(v - wide)))
    cuts = []
    for i in range(1, len(v) - 1):
        if not (v[i] <= v[i - 1] and v[i] < v[i + 1]):
            continue
        l = i # Out each way while no lower: the highest passed is that side's peak
        while l > 0 and v[l - 1] >= v[i]:
            l -= 1
        r = i
        while r < len(v) - 1 and v[r + 1] >= v[i]:
            r += 1
        if min(v[l:i + 1].max(), v[i:r + 1].max()) - v[i] >= need:
            cuts.append(i)
    bounds = [0] + cuts + [len(v) - 1]
    least, df = max(3, int(len(p)*min_frac)), fb[1] - fb[0]
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < least:
            continue
        t = 0.5*(v[a:b + 1].max() + max(v[a], v[b]))
        on = a + np.flatnonzero(v[a:b + 1] >= t)
        if on[-1] - on[0] + 1 < least: # (a spike: a tone or a spur on the slope, not a carrier)
            continue
        lo, hi = fb[i0 + on[0]] - df/2, fb[i0 + on[-1]] + df/2
        s = copy.copy(sig)
        s.mid, s.width = sig.mid + 0.5*(lo + hi), hi - lo
        s.lo, s.hi = s.mid - s.width/2, s.mid + s.width/2
        s.refit = None # (the box was fitted, not each carrier in it)
        out.append(s)
    return out if len(out) >= 2 else []

def split_at_rate(sig, samples, Fs, baud, beta=0.35, fill=0.6):
    """When the cyclic spectrum's rate needs well under the box (its (1 + beta) x baud under `fill` of the width: carriers
    side by side the survey took for one, or one carrier in a box wider than it): the carriers in it, from a survey of
    `samples` (the box's channel, at `Fs`), as Signals of the capture (each at most (1 + beta) x baud wide); [] otherwise,
    and when more pieces than carriers at this rate fit in the box are found"""
    if not len(samples) or (1 + beta)*baud >= fill*sig.width or getattr(sig, "merged", None):
        return [] # (a box join_boxes made: one spread signal, its rate far under its width by what it is)
    from ....source import Memory
    try:
        subs = survey(Memory(samples, Fs=Fs), baud=False)
    except Exception:
        return []
    # Each piece of the finer survey wide enough to carry this rate is a carrier candidate, but one wider than the box
    # (the box itself, found again), and one centred inside a wider piece kept already (a lump of that carrier's
    # spectrum; a piece spanning most of the box hides nothing, it can be the box around carriers side by side)
    keep = []
    for g in sorted(subs, key=lambda g: -g.width):
        lo, hi = g.mid - g.width/2, g.mid + g.width/2
        if abs(g.mid) > sig.width/2 or g.width < 0.6*baud or g.width > sig.width:
            continue
        if any(abs(g.mid - 0.5*(a + b)) < (b - a)/4 for a, b in keep if b - a < 0.8*sig.width):
            continue
        keep.append((lo, hi))
    if len(keep) > max(1, int(sig.width/((1 + beta)*baud*0.8))):
        return [] # More pieces than carriers at this rate fit in the box: not carriers side by side
    out = []
    for lo, hi in keep:
        s = copy.copy(sig)
        s.mid, s.width = sig.mid + 0.5*(lo + hi), min(hi - lo, (1 + beta)*baud)
        s.lo, s.hi = s.mid - s.width/2, s.mid + s.width/2
        out.append(s)
    return out
