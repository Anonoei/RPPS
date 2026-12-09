"""Step 3: occupied bins of a whitened spectrum at a false-alarm rate"""
import numpy as np

from ....math.mask import runs
from ....math.prob import gamma_isf, norm_isf
from ....math.spectral import periodogram_dof
from .frames import _paint

class _Detector:
    """Thresholds and detection on a whitened spectrum (the module's step 3)"""

    def __init__(self, nfft, hop, M, pfa, kmax, n_groups=0, sys_db=0.0, p_lo=1e-2):
        self.nfft, self.hop, self.M = nfft, hop, M
        self.levels = int(np.log2(max(1, kmax))) + 1
        tests = sum(2*nfft/(1 << L) for L in range(self.levels))*(1 + n_groups)
        self.p_hi = pfa/max(tests, 1.0)
        self.p_lo = p_lo
        self.sys = sys_db/4.343 # natural-log spread of the floor's own error
        self._t, self._th = {}, {}

    def thresholds(self, k, m, rows=1):
        """(high, low) for a mean of k bins of m frames; rows: groups tested together, their most compared, so the low
        threshold is at p_lo/rows (the most of many rows is over p_lo's in some row of every window: a seed would grow
        over the whole band). The high one counts every row already (n_groups)"""
        key = (k, m, rows)
        t = self._t.get(key)
        if t is None:
            t = self._t[key] = self._thresholds(k, m, rows)
        return t

    def _thresholds(self, k, m, rows):
        n = periodogram_dof(self.nfft, self.hop, m, k)
        p_lo = self.p_lo/rows
        hi = gamma_isf(self.p_hi, n)*np.exp(norm_isf(self.p_hi)*self.sys)
        lo = gamma_isf(p_lo, n)*np.exp(norm_isf(p_lo)*self.sys)
        return float(hi), float(lo)

    POOL, POOL_FROM = 16, 64 # widths of POOL_FROM bins and more are tested on means of POOL bins

    def detect(self, Z, m, local=1.0):
        """Occupied bins of the whitened spectrum Z (a mean of m frames; its noise at `local`): at each width k = 2^L,
        finest first, the means of k bins at a stride of k/2, seeded over the high threshold and grown over the low one;
        a run of windows marks the bins from its first window's centre - k/4 to its last's + k/4. What a width marks is
        set back to the noise (excised, as CLEAN does) before the next: a wider width finds only what the narrower ones
        could not, not a strong narrow signal again with its surroundings.

        A 2-D Z is rows (groups of frames) tested together: each width's windows over every row, and the most of them
        over the rows tested (the thresholds count every row's windows); what it marks is excised from every row.
        Windows of k bins are pairs of blocks of k/2 (each width's blocks pairs of the last's; an excision sums again
        only the blocks it touched), and from POOL_FROM bins on everything runs on means of POOL bins: their windows and
        marks fall on multiples of POOL bins, so this is exact, at a POOL-th of the work.
        Returns (mask, score: dB over the high threshold, the most over widths; the narrowest width that marked each
        bin), each over Z's bins. The C++ kernel when built (rpps._native.occupied_bins), else _detect_py, the reference
        it mirrors"""
        from .... import _accel
        if _accel.native is None:
            return self._detect_py(Z, m, local)
        Zx = np.array(np.atleast_2d(Z), np.float64)
        Zx /= local
        R, n = Zx.shape
        th = self._th.get((n, m, R))
        if th is None: # (each width's high thresholds, and low: kept, a stream asks again for every group of frames)
            t = np.array([self.thresholds(1 << L, m, R) for L in range(self.levels) if (1 << L) <= n], np.float64)
            th = self._th[(n, m, R)] = np.ascontiguousarray(t.reshape(-1, 2).T)
        return _accel.native.occupied_bins(Zx, th[0], th[1], self.POOL, self.POOL_FROM)

    def _detect_py(self, Z, m, local=1.0):
        """detect's loop in numpy (the reference the kernel is tested against)"""
        Zx = np.array(np.atleast_2d(Z), np.float64)
        Zx /= local
        R, n = Zx.shape
        top = 1 << (self.levels - 1)
        while top > n:
            top >>= 1
        n_pad = -(-n//max(top, self.POOL))*max(top, self.POOL) # (blocks of every width fit; the padding is noise)
        if n_pad > n:
            Zx = np.concatenate((Zx, np.ones((R, n_pad - n))), axis=1)
        res = [] # (resolution, occ, score, kmin) of the bin and pooled stages
        pool = 1
        occ, score, kmin = np.zeros(n_pad, bool), np.full(n_pad, -np.inf, np.float32), np.full(n_pad, np.inf)
        B = None # block sums of Zx, blocks of h = k/2
        for L in range(self.levels):
            k = 1 << L
            if k > n:
                break
            if pool == 1 and k >= self.POOL_FROM:
                res.append((1, occ, score, kmin))
                pool = self.POOL
                Zx = Zx.reshape(R, n_pad//pool, pool).mean(axis=2)
                occ, score, kmin = np.zeros(n_pad//pool, bool), np.full(n_pad//pool, -np.inf, np.float32), np.full(n_pad//pool, np.inf)
                B = None
            ncur = Zx.shape[1]
            kw = k//pool
            n_win = n - k + 1 if k == 1 else (n - k)//(k//2) + 1 # windows inside the real bins
            if k == 1:
                Y = Zx[:, :n_win]
            else:
                h = kw//2
                if B is None:
                    B = Zx.reshape(R, ncur//h, h).sum(axis=2)
                elif B.shape[1] != ncur//h:
                    B = B.reshape(R, -1, 2).sum(axis=2)
                Y = (B[:, :n_win] + B[:, 1:n_win + 1])/kw
            if R > 1:
                Y = Y.max(axis=0)
            else:
                Y = Y[0]
            hi, lo = self.thresholds(k, m, R)
            seed = Y > hi
            if not seed.any():
                continue
            gs, ge = runs(Y > lo)
            cs = np.concatenate(([0], np.cumsum(seed)))
            keep = cs[ge] > cs[gs]
            gs, ge = gs[keep], ge[keep]
            # Each run's most: reduceat runs on to the next run's start, but the gap between is under the low
            # threshold and the run reaches over the high one
            best = 10*np.log10(np.maximum(np.maximum.reduceat(Y, gs), 1e-30)/hi).astype(np.float32)
            if k == 1:
                a0, b0 = gs, ge
            else: # (in bins, then in this resolution's units: multiples of POOL from POOL_FROM on)
                a0 = (gs*(k//2) + k//4)//pool
                b0 = ((ge - 1)*(k//2) + k - k//4)//pool
            m_k, v_k = _paint(ncur, a0, b0, best)
            occ |= m_k
            np.maximum(score, v_k, out=score)
            kmin[m_k] = np.minimum(kmin[m_k], k)
            Zx[:, m_k] = 1.0
            if k > 1: # the blocks the excision touched, summed again
                bc = np.unique(np.flatnonzero(m_k)//h)
                B[:, bc] = Zx.reshape(R, ncur//h, h)[:, bc].sum(axis=2)
            else:
                B = None # (the first blocks are taken from Zx at width 2)
        res.append((pool, occ, score, kmin))
        out_o, out_s, out_k = np.zeros(n_pad, bool), np.full(n_pad, -np.inf, np.float32), np.full(n_pad, np.inf)
        for pool, o, sc, km in res:
            if pool > 1:
                o, sc, km = (np.repeat(v, pool) for v in (o, sc, km))
            out_o |= o
            np.maximum(out_s, sc, out=out_s)
            np.minimum(out_k, km, out=out_k)
        return out_o[:n], out_s[:n], out_k[:n]

    def passes(self, z, m, local=1.0):
        """Whether the mean of these bins (a box: its own width) is over the high threshold"""
        hi, _ = self.thresholds(len(z), m)
        return float(np.mean(z))/local > hi
