"""A demodulated signal sliced by hand: a threshold, the first decision instant and the samples a bit, as bits

    s = rp.analysis.modulation.slicer.slice(x, sps)          # x: real (an FM, AM or phase demodulator's output)
    s.bits, s.threshold, s.offset                            # the estimates, where none was given
    rp.analysis.modulation.slicer.slice(x, 8.33, offset=3.5, threshold=0.2)   # or all three said

The two-level case of a keyed signal (FSK, OOK, BPSK as a sign), the way a person reads one off a plot: the bit is whether
the signal is above the threshold where its bit is decided. `threshold` is Otsu's: the level that best splits the values
into two groups. `offset` is where the eye is most open: the instant (in samples, between them where the rate is not
whole) whose decisions lie farthest from the threshold on average. Steps that do the same on receive: `signal level`
(the threshold made zero), `sync timing` method `fixed` (sps, offset), `symbol constellation` ("bpsk").

The estimates are for a plot to start from, and for a bit rate known roughly to be corrected: they are not a blind
detector (rpps.analysis.spectrum.cyclic and modulation.fsk are).
"""
from dataclasses import dataclass

import numpy as np

from ... import _strings
from .. import settings

_s = _strings.of(__name__)

MODES = ("amplitude", "frequency", "phase", "differential") # what a complex signal is read as: |x|, its instantaneous
# frequency [Hz], its phase [rad], the cosine of its change over a bit (DPSK: +1 the same phase as a bit before, -1 the opposite)

def _changes(x, sps):
    """x times the conjugate of x a bit (sps samples) before, between samples: as many as x has, the first bit's zero"""
    n = len(x)
    z = np.zeros(n, np.complex128)
    k = int(np.ceil(sps))
    if n > k:
        t = np.arange(k, n) - sps
        before = np.interp(t, np.arange(n), x.real) + 1j*np.interp(t, np.arange(n), x.imag)
        z[k:] = x[k:]*np.conj(before)
    return z

def bias(x, sps):
    """The turn [rad] a bit that `differential` sees on every change: the carrier's offset from the center over a bit,
    from the changes squared (which a flip of the phase, 0 or pi, does not change)"""
    z = _changes(np.asarray(x, np.complex128), float(sps))
    return float(np.angle(np.sum(z**2))/2) if np.any(z) else 0.0

def trace(x, mode, Fs=1.0, sps=None):
    """Signal x as the real trace `mode` says (MODES; a real x is its own, "real"): as many values as x has (the
    frequency's first is its second; `differential` is of a bit of `sps` samples)"""
    x = np.asarray(x)
    if mode == "real" or not np.iscomplexobj(x):
        return np.real(x).astype(np.float64)
    if mode == "amplitude":
        return np.abs(x).astype(np.float64)
    if mode == "phase":
        return np.unwrap(np.angle(x)).astype(np.float64)
    if mode == "differential":
        if not sps or sps < 1:
            raise ValueError(_s.differential_how_many_samples_a_bit())
        z = _changes(x.astype(np.complex128), float(sps))
        return (z*np.exp(-1j*bias(x, sps))).real/np.maximum(np.abs(z), 1e-30)
    if mode == "frequency":
        if len(x) < 2:
            return np.zeros(len(x))
        f = np.angle(x[1:]*np.conj(x[:-1]))*(Fs/(2*np.pi))
        return np.concatenate((f[:1], f)).astype(np.float64)
    raise ValueError(_s.mode_one_of(mode=mode, join_modes=', '.join(MODES)))

def best(x, sps, Fs=1.0):
    """Which of amplitude and frequency complex x is keyed in: the one whose bits open the eye the most"""
    out = {}
    for mode in ("amplitude", "frequency"):
        try:
            out[mode] = slice(trace(x, mode, Fs), sps).opening
        except ValueError:
            out[mode] = 0.0
    return max(out, key=out.get)

def index(levels, sps, Fs):
    """The modulation index h of FSK whose frequency trace (`trace` "frequency", Hz) is `levels`: the tones' distance
    over the bit rate, from the means of the values above and below the threshold"""
    levels = np.asarray(levels, np.float64)
    t = threshold(levels)
    lo, hi = levels[levels <= t], levels[levels > t]
    if not len(lo) or not len(hi):
        raise ValueError(_s.the_frequency_has_one_level_only())
    return float((hi.mean() - lo.mean())/(Fs/sps))

def steps(sps, offset, level=0.0, turn=None):
    """The receive steps that read the bits `slice` decides from the real signal of a layer, a bit a `sps` samples,
    the first decided at `offset`, high above `level`: the level made zero, the signal read at those instants, and a
    high value a one. turn: of the complex samples themselves (the `differential` trace), the signal read at those
    instants, each symbol against the one before, turned back by `turn` [rad] (`bias`), the bit a 1 where the phase held"""
    out = [{"signal": "level", "level": round(float(level), 9)}] if level and turn is None else []
    out.append({"sync": "timing", "method": "fixed", "sps": round(float(sps), 9), "offset_samples": round(float(offset), 6)})
    if turn is not None:
        out += [{"symbol": "differential", "lag": 1}, {"code": "scramble", "phases": [round(float(np.degrees(-turn)), 6)]}]
    return out + [{"symbol": "constellation", "name": "bpsk", "mapping": "R180"}]

@dataclass
class Sliced:
    """`slice`: bits (uint8), at (the instants they were decided at, in samples), threshold, offset, sps, opening (the
    mean distance of the decisions from the threshold, in the signal's own spread: 0 is noise, 1 two clean levels)"""
    bits: np.ndarray
    at: np.ndarray
    threshold: float
    offset: float
    sps: float
    opening: float

def threshold(x):
    """The level that splits real values x into two groups best (Otsu's), over the span between their 1st and 99th
    percentiles; the middle of that span where they are all one value"""
    x = np.asarray(x, np.float64).ravel()
    x = x[np.isfinite(x)]
    if not len(x):
        return 0.0
    lo, hi = np.percentile(x, [1, 99])
    if not hi > lo:
        return float(lo)
    n = settings.slicer.BINS
    hist, edges = np.histogram(np.clip(x, lo, hi), n, (lo, hi))
    p = hist/hist.sum()
    w0 = np.cumsum(p)
    m = np.cumsum(p*(edges[:-1] + edges[1:])/2)
    between = (m[-1]*w0 - m)**2/np.maximum(w0*(1 - w0), 1e-12)
    # (several equal best: the middle of them, so that two clean levels are split halfway)
    best = np.flatnonzero(between >= between.max()*(1 - 1e-9))
    return float(edges[best[len(best)//2] + 1])

def _at(x, t):
    """x read at the instants t (between samples linearly)"""
    return np.interp(t, np.arange(len(x)), x)

def edges(x, sps, level):
    """The instant [samples, below sps] half a bit after where the signal crosses `level` most often, over all of x: the
    center of a bit read from its edges, which a signal with square bits (no eye to open) gives too. -> (instant,
    share of the crossings that agree: 1 all on one phase, 0 spread), or None under settings.slicer.CROSSINGS"""
    x = np.asarray(x, np.float64)
    above = x > level
    i = np.flatnonzero(above[1:] != above[:-1])
    if len(i) < settings.slicer.CROSSINGS:
        return None
    t = i + (level - x[i])/(x[i + 1] - x[i]) # (between samples, where it crosses)
    z = np.exp(2j*np.pi*t/sps).mean()
    return float((np.angle(z)*sps/(2*np.pi) + sps/2) % sps), float(abs(z))

def eye(x, sps, level):
    """The first instant [samples, below sps] where the signal is farthest from `level` on average, over the first
    settings.slicer.SYMBOLS bits: -> (instant, the mean distance there). Where there is no eye to see (every instant
    as far), the edges say (`edges`), else the middle"""
    x = np.asarray(x, np.float64)
    count = int(min(settings.slicer.SYMBOLS, max(1, (len(x) - 1)//sps - 1)))
    grid = np.linspace(0, sps, max(2, int(settings.slicer.PHASES)), endpoint=False)
    k = np.arange(count)*sps
    far = np.array([np.abs(_at(x, p + k) - level).mean() for p in grid])
    e = edges(x, sps, level) # (all of x: edges that agree say where a bit is, as sharp as they are)
    if e is not None and e[1] >= settings.slicer.SHARP:
        return e[0], float(np.abs(_at(x, e[0] + k) - level).mean())
    if far.max() - far.min() < settings.slicer.FLAT*far.max(): # (no eye to see: every instant is as good, the edges say)
        return (float(sps/2) if e is None or e[1] < settings.slicer.AGREE else e[0]), float(far.max())
    # (the middle of the open part of the eye, going round: the first of several near the best is on its edge)
    open_ = far >= far.min() + settings.slicer.OPEN*(far.max() - far.min())
    around = np.roll(open_, len(far)//2 - int(np.argmax(far)))
    best = (int(np.median(np.flatnonzero(around))) - len(far)//2 + int(np.argmax(far))) % len(far)
    return float(grid[best]), float(far[best])

def slice(x, sps, offset=None, level=None):
    """The bits of real signal x at `sps` samples a bit; offset (the first decision instant) and the threshold (`level`)
    are found where not given. ValueError for a rate under 1 sample a bit or a signal shorter than it"""
    x = np.real(np.asarray(x)).astype(np.float64).ravel()
    sps = float(sps)
    if not sps >= 1.0:
        raise ValueError(_s.samples_a_bit_a_bit_takes(sps=sps))
    if len(x) < sps:
        raise ValueError(_s.the_signal_is_shorter_than_one())
    level = threshold(x) if level is None else float(level)
    spread = float(np.percentile(x, 99) - np.percentile(x, 1)) or 1.0
    start, far = eye(x, sps, level) if offset is None else (float(offset), None)
    count = int((len(x) - 1 - start)//sps) + 1
    at = start + np.arange(max(0, count))*sps
    values = _at(x, at)
    if far is None:
        far = float(np.abs(values - level).mean()) if len(values) else 0.0
    return Sliced((values > level).astype(np.uint8), at, level, start, sps, 2*far/spread)
