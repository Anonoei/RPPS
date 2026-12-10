"""Step 4: when a span is on, and its bursts"""
import numpy as np

from ....math.mask import runs
from ....math.prob import gamma_isf
from ....math.spectral import periodogram_dof
from ... import settings
from .frames import spectrogram

def _on(c, a, b, local, fine=True):
    """Step 4: the frames a span is on (None: continuous, or too weak a frame to tell), its bursts [(t0, t1)] and duty.
    The frames say which to average (a span whose frames vary over settings.read.BURSTY times a continuous signal's is timed on the shorter frames too); the bursts' times come from frames r times shorter (r as large as leaves the span
    32 bins wide: about 16 degrees of freedom a frame), gated the same way with one-frame gaps closed, when the span stands
    out of the noise in them too (fine=False, or no samples in c (a Finder): the frames' times)"""
    hi, lo = c.det.thresholds(b - a, 1)
    band = c.band(a, b)/_mean(local, a, b)
    on, bursts, duty = None, None, 1.0
    T = c.T
    # (frames that vary far more than a continuous signal's do, by their band power over its noise's: bursts, however weak
    # on the whole; a steady span is told from noise by a frame alone only when its mean is well over the threshold. A
    # weak span a Finder holds is gated only on BURST_FRAMES' worth: its frames end in the tail of a burst that has gone)
    spread = float(band.var()/max(band.mean()**2, 1e-30)*periodogram_dof(c.nfft, c.hop, 1, b - a)/2)
    weak = band.mean() < 2*hi
    if not weak or spread > settings.read.BURSTY:
        g = _gate(band, hi, lo)
        if g.any() and not g.all() and not (weak and c.x is None and g.sum() < settings.read.BURST_FRAMES):
            on, bursts, duty = g, [(p*c.hop/c.Fs, min(T, ((q - 1)*c.hop + c.nfft)/c.Fs)) for p, q in zip(*runs(g))], float(g.mean())
    r = 1 << int(np.clip(np.floor(np.log2(max((b - a)/32, 1))), 0, np.log2(max(c.nfft//16, 1))))
    if r > 1 and fine and c.x is not None and (bursts is not None or spread > settings.read.BURSTY):
        nt = c.nfft//r
        if nt not in c.fine:
            Pt, _ = spectrogram(c.x, c.Fs, nt, 0.0)
            ft = c.floor[:c.nfft//r*r].reshape(-1, r).mean(axis=1)
            c.fine[nt] = Pt/ft[None, :].astype(np.float32)
        Zt = c.fine[nt]
        ta, tb = a//r, max(a//r + 1, -(-b//r))
        hi_t, lo_t = (gamma_isf(c.det.p_hi, periodogram_dof(nt, nt, 1, tb - ta)), gamma_isf(c.det.p_lo, periodogram_dof(nt, nt, 1, tb - ta)))
        bt = Zt[:, ta:tb].mean(axis=1)/_mean(local, a, b)
        on_t = _gate(bt, hi_t, lo_t)
        gap = np.flatnonzero(~on_t[1:-1] & on_t[:-2] & on_t[2:]) + 1 # (a frame's dip inside a burst)
        on_t[gap] = True
        if on_t.any() and not on_t.all() and bt[on_t].mean() > 2*hi_t:
            bursts = [(p*nt/c.Fs, min(T, q*nt/c.Fs)) for p, q in zip(*runs(on_t))]
            duty = float(on_t.mean())
    return on, bursts, duty

def _gate(band, hi, lo):
    """Frames on: runs over `lo` that reach `hi` (hysteresis)"""
    seed, grow = band > hi, band > lo
    cs = np.concatenate(([0], np.cumsum(seed)))
    on = np.zeros(len(band), bool)
    for p, q in zip(*runs(grow)):
        if cs[q] > cs[p]:
            on[p:q] = True
    return on

def _mean(local, a, b):
    """A local floor's level over bins a..b (local: 1, or a level per bin)"""
    return float(local) if np.isscalar(local) else float(np.mean(local[a:b]))
