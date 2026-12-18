"""Step 2: the noise floor as a function of frequency, fitted to a spectrogram"""
import numpy as np

from ... import _strings
from ...math.mask import runs
from ...math.prob import gamma_isf
from ...math.rolling import box_mean
from ...math.spectral import periodogram_dof
from .detect import _Detector
from .frames import _paint, _run_min

_s = _strings.of(__name__)

class _Floor:
    """The noise floor per bin, fitted block by block over the usable bins a..b (the module's step 2)"""

    def __init__(self, A, a, b, nblocks, dof=None):
        self.A, self.a, self.b, self.dof = A, a, b, dof
        self.prev = None # (the floor the last pass gave)
        self.nb = int(max(2, min(nblocks, (b - a)//8)))
        self.edges = a + np.linspace(0, b - a, self.nb + 1).astype(int)
        self.centers = 0.5*(self.edges[:-1] + self.edges[1:] - 1)
        self.bs = int(self.edges[1] - self.edges[0])

    def _spread(self, lv):
        """Block levels (dB, NaN: unknown) to a floor per bin: interpolated between block centers, constant past the
        first and last"""
        ok = np.isfinite(lv)
        if not ok.any(): # (no block with noise left: the floor it had; the spectrum's median sits in a row of carriers)
            return self.prev if self.prev is not None else np.full(len(self.A), np.median(self.A[self.a:self.b]))
        return 10**(np.interp(np.arange(len(self.A)), self.centers[ok], lv[ok])/10)

    def first(self):
        """Each block's 2nd percentile, then a line through the blocks fitted again without those
        standing 1.5 dB over it (FCME with a slope: a tilt stays in the floor, a plateau even wider than half the band
        drops out; a curve would bend over a plateau in the middle of the band. The passband's curvature and ripple are
        the block fit's to follow)"""
        # (unsmoothed, a low percentile: in a row of carriers side by side the floor shows only in the notches between
        # them, a bin or two wide, which any smoothing fills; the refit from the noise bins takes out the low bias)
        s = 10*np.log10(self.A + 1e-30)
        lv = np.percentile(self._blocks(s), 2, axis=1)
        # (kept: a block with no noise left to fit is held to its notches, the least of its 4-bin means: a notch is a few
        # bins of ~1000, under any percentile; the offset the noise blocks show takes the bias out)
        self.low = np.min(self._blocks(10*np.log10(box_mean(self.A, 4) + 1e-30)), axis=1)
        u = np.linspace(-1, 1, self.nb)
        keep = np.ones(self.nb, bool)
        fit = None
        for _ in range(12):
            fit = np.polyval(np.polyfit(u[keep], lv[keep], 1 if keep.sum() >= 4 else 0), u)
            new = lv - fit < 1.5
            if new.sum() < max(3, self.nb//5): # (at least the lowest fifth)
                new = lv <= np.sort(lv - fit)[min(self.nb, max(3, self.nb//5)) - 1] + fit # (two blocks at least)
            if (new == keep).all():
                break
            keep = new
        fl = self._spread(np.where(keep, lv, fit))
        # (a block's 2nd percentile of noise is this far under its mean: left there, noise itself stands 1.5 dB over the
        # guess and the refit finds no block of noise)
        return fl if self.dof is None else fl/gamma_isf(0.98, self.dof)

    def _blocks(self, v):
        """v's blocks as rows (each block's first `bs` bins: the blocks differ by a bin at most)"""
        return v[self.edges[:-1, None] + np.arange(self.bs)[None, :]]

    def fit(self, noise):
        """Each block's mean over the bins marked noise (NaN where under a fifth of it is)"""
        m = self._blocks(noise)
        cnt = m.sum(axis=1)
        tot = (self._blocks(self.A)*m).sum(axis=1)
        ok = cnt >= max(4, 0.2*self.bs)
        lv = np.where(ok, 10*np.log10(np.where(ok, tot/np.maximum(cnt, 1), 1.0) + 1e-30), np.nan)
        # A block with too little noise left (a row of carriers fills it): its neighbors' level, or its notches' (the
        # floor shows between carriers side by side) when lower, at the offset the blocks with noise show between the two
        if ok.any() and getattr(self, "low", None) is not None:
            off = float(np.median(lv[ok] - self.low[ok]))
            notch = self.low + off
            if (~ok).any():
                interp = np.interp(self.centers, self.centers[ok], lv[ok])
                lv = np.where(ok, lv, np.minimum(interp, notch))
            lv = np.where(ok & (notch < lv - 2.0), notch, lv)
        return self._spread(lv)

def _rolloff(A, cut, bs):
    """The usable bins a..b: past the receiver's roll-off at each end, where the spectrum's lower envelope (its least
    over a block: the floor between carriers, which carriers don't lift) is more than 1.5 dB under that envelope's level a
    few blocks in"""
    n = len(A)
    s = 10*np.log10(box_mean(A, max(1, bs//4)) + 1e-30)
    env = _run_min(s, max(1, bs//2))
    a, b = cut, n - cut
    span = max(4*bs, 8)
    if a + span < b:
        ref = np.median(env[a + bs:a + span])
        up = np.flatnonzero(env[a:a + span] >= ref - 1.5)
        a = a + (int(up[0]) if len(up) else 0)
    if b - span > a:
        ref = np.median(env[b - span:b - bs])
        up = np.flatnonzero(env[b - span:b][::-1] >= ref - 1.5)
        b = b - (int(up[0]) if len(up) else 0)
    return a, b

class FloorFit:
    """The noise floor fitted to a spectrogram (find's step 2): floor per bin (power per Hz), the usable bins a..b (past
    the receiver's roll-off), the floor's own error sys (natural log) and busy: the bins clearly signal (left out of the
    fit, before it was widened)"""
    __slots__ = ("floor", "a", "b", "sys", "busy")

    def __init__(self, floor, a, b, sys, busy):
        self.floor, self.a, self.b, self.sys, self.busy = floor, a, b, sys, busy

def fit_floor(P, hop, edge=0.005, blocks=64, sys_db=None):
    """find's step 2 on a spectrogram P[t, f]: the FloorFit"""
    M, nfft = P.shape
    A = P.mean(axis=0, dtype=np.float64)
    if not np.isfinite(A).all():
        raise ValueError(_s.find_the_samples_are_not_all())
    cut = int(np.ceil(max(edge, 0.0)*nfft))
    fl = _Floor(A, cut, nfft - cut, blocks)
    a_use, b_use = _rolloff(A, cut, fl.bs)
    fl = _Floor(A, a_use, b_use, blocks, periodogram_dof(nfft, hop, M, 1))
    floor = fl.first()
    # Only what is clearly signal is cut out of the fit: narrow lines and carriers (the finest widths), and levels
    # 1.5 dB over the floor over an eighth of a block (0.1 dB of scatter). What the coarse widths find at a fraction of
    # a dB is as likely the floor's own misfit, which cutting out would freeze (the fit can't correct what it can't see)
    fine = _Detector(nfft, hop, M, 1e-2, 16)
    busy = lone = occ = None
    for _ in range(3):
        Z = A/floor
        occ, _, _ = fine.detect(Z, M)
        occ |= 10*np.log10(box_mean(Z, max(1, fl.bs//8)) + 1e-30) > 1.5
        busy = occ
        # Widen each cut with its signal: the floor beside a wide hump is fitted past its flanks, not up them
        s0, s1 = runs(occ)
        grow = np.clip((s1 - s0)//2, fl.bs//8, 2*fl.bs) # (at most two blocks: past that the passband's ripple misleads)
        occ = _paint(nfft, s0 - grow, s1 + grow)[0]
        lone = Z > gamma_isf(1e-3, periodogram_dof(nfft, hop, M, 1)) # lines a box mean leaves
        fl.prev = floor
        floor = fl.fit(~occ & ~lone)
    sys = (sys_db or 0.0)/4.343
    if sys_db is None: # what the noise bins scatter beyond chance, over a quarter block
        Z = A/floor
        noise = ~occ & ~lone
        noise[:a_use] = noise[b_use:] = False
        kr = max(1, fl.bs//4)
        r = 10*np.log10(box_mean(Z, kr) + 1e-30)[noise]
        if len(r) > 8*kr:
            emp = 1.4826*np.median(np.abs(r - np.median(r)))
            sys = np.sqrt(max(0.0, emp**2 - (4.343/np.sqrt(periodogram_dof(nfft, hop, M, kr)))**2))/4.343
    return FloorFit(floor, a_use, b_use, float(sys), busy)
