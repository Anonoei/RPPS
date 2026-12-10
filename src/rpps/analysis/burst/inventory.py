"""Every burst of a capture, in time and frequency: an inventory read in one pass over as much of it as wanted

    inv = rp.analysis.burst.find(src, seconds=60)        # a source (rp.source.File, SigMF, Device) or an array (Fs=)
    print(inv)                                           # "4211 bursts in 60.0 s (12 the radio's own) ..."
    inv.t0, inv.t1, inv.freq, inv.width, inv.snr, inv.level   # one value a burst (s, Hz from the centre, dB, dBFS)
    real = inv[inv.artifact == 0]                        # without the radio's own (its LO at the centre, the band edges)

    f = rp.analysis.burst.BurstFinder(Fs, cf=cf)         # the same as a stream: f.step(block) gives the bursts closed by
    for block in src(65536): done = f.step(block.data)   # it (an Inventory), f.close() the rest

The capture is cut into frames of `nfft` samples at fixed positions (no overlap, a Hann window): a short-time spectrum
whose frames are shorter than the shortest burst wanted and whose bins are narrower than the narrowest. Each bin's noise
level is a low percentile of its frames over a segment of `SEGMENT` frames, the median of the last `HISTORY` segments'
(a bin a burst fills most of a segment keeps the level the segments before had), so the power over it is a unit-mean
exponential where there is only noise. That ratio, averaged over `BINS` neighbouring bins, is tested at two levels with
the degrees of freedom of the Hann bins (rpps.math.spectral.periodogram_dof): a cell over the low one is part of a
burst, a burst needs one cell over the high one (`PFA` false alarms a cell: at 20 MS/s, 1e-9 is one false burst every
50 s). A burst is a connected region of such cells (neighbouring bins in one frame, overlapping or touching bins from one
frame to the next: a chirp's diagonal stays one burst), found from the runs of each frame by union-find, no loop over
frames in Python; a burst open at a segment's end is carried into the next.

A steady signal sets its bins' level and is not a burst: the survey (rp.analysis.survey) lists those. A burst on the
capture's centre no wider than a tone (the receiver's LO leaking through; a modulated signal there is not) or within `EDGE` of a band edge (the
anti-alias filter's roll-off) is marked an artifact, not dropped; so is a burst of a few frames that starts or ends beside
one `SPLATTER_DB` stronger (that one's keying spreading over the band).

Decisions depend on the frames and segments only, which sit at fixed positions of the stream: any cut into blocks gives
the same bursts. This finder stands beside the others (the survey's boxes and their burst times, sync.Burst's gate on
one channel, spectrum.waveform.on_off, spectrum.hopping.track): it is the one that reads a whole capture at once, at
every frequency.
"""
import numpy as np

from ..._sentinel import SENTINEL
from ...math.fft import fft
from ...math.prob import gamma_isf
from ...math.spectral import periodogram_dof
from .. import settings

CENTRE, EDGE, SPLATTER = 1, 2, 3 # Inventory.artifact: the receiver's LO at the centre, a band edge, another burst's keying
_HANN_VAR = 1/3 # bins^2: the power-weighted variance of a tone in a Hann periodogram (its neighbours a quarter of its bin)

_FIELDS = ("t0", "t1", "freq", "width", "snr", "level", "cells", "artifact")

def frame_for(Fs, width):
    """The frame length [samples] a signal of `width` Hz wants, as long as 1/width (a power of two), or None where the
    default frame's bins (about 1/FRAME wide) already resolve it: Sigfox's 100 Hz is seen in frames of tens of ms"""
    s = settings.burst
    default = _nfft(Fs)
    want = 1 << int(np.ceil(np.log2(max(2.0*Fs/max(width, 1.0), 2))))
    return None if want <= default*4 else int(min(want, s.MAX_LONG_NFFT))

class Inventory:
    """Bursts found (see the module): one value a burst in t0, t1 (s from the stream's start), freq (Hz from the
    centre), width (Hz), snr (dB, the burst's cells over the noise), level (dBFS, the burst's power), cells (frames x
    bins it covers), artifact (0, CENTRE, EDGE, SPLATTER). Fs, cf, nfft; seconds: how much of the stream was read"""
    def __init__(self, Fs, cf=0.0, nfft=0, seconds=0.0, **cols):
        self.Fs, self.cf, self.nfft, self.seconds = float(Fs), float(cf), int(nfft), float(seconds)
        n = len(cols.get("t0", ()))
        for k in _FIELDS:
            dt = np.uint8 if k == "artifact" else np.int64 if k == "cells" else np.float64
            setattr(self, k, np.asarray(cols.get(k, np.zeros(n)), dtype=dt))

    def __len__(self):
        return len(self.t0)

    def __getitem__(self, which):
        return Inventory(self.Fs, self.cf, self.nfft, self.seconds, **{k: getattr(self, k)[which] for k in _FIELDS})

    @classmethod
    def joined(cls, parts, Fs, cf, nfft, seconds):
        cols = {k: np.concatenate([getattr(p, k) for p in parts]) if parts else np.zeros(0) for k in _FIELDS}
        order = np.argsort(cols["t0"], kind="stable")
        return cls(Fs, cf, nfft, seconds, **{k: v[order] for k, v in cols.items()})

    @property
    def duration(self):
        return self.t1 - self.t0

    @property
    def mid(self):
        """Absolute centre frequencies, Hz"""
        return self.cf + self.freq

    def groups(self, **kw):
        """The bursts as systems (rpps.analysis.burst.group)"""
        from .grouping import group
        return group(self, **kw)

    def close_gaps(self, gap):
        """The bursts with those on one frequency (their bands overlapping, or a bin apart) and less than `gap` seconds
        apart made one: an on-off keyed packet's pulses, a packet with a fade in it, a chirp's sweeps (each wrap of
        the band parts them). Artifacts stay as they are"""
        if not len(self):
            return self
        df = self.Fs/self.nfft if self.nfft else 1.0
        o = np.argsort(self.t0, kind="stable")
        keep = []
        last = {} # frequency bin -> index into keep of the latest burst whose band covers it
        rows = {k: getattr(self, k)[o].copy() for k in _FIELDS}
        def band(f, w):
            return range(int(np.floor((f - w/2)/df)) - 1, int(np.ceil((f + w/2)/df)) + 2)
        for i in range(len(o)):
            if rows["artifact"][i]:
                keep.append(i)
                continue
            f, w = rows["freq"][i], rows["width"][i]
            j = None
            for kk in band(f, w):
                c = last.get(kk)
                if c is None or c == j:
                    continue
                cj = keep[c]
                if rows["t1"][cj] >= rows["t0"][i] - gap and abs(rows["freq"][cj] - f) <= (w + rows["width"][cj])/2 + df:
                    j = c
                    break
            if j is None:
                keep.append(i)
                for kk in band(f, w):
                    last[kk] = len(keep) - 1
                continue
            a = keep[j]
            ca, ci = rows["cells"][a], rows["cells"][i]
            lo = min(rows["freq"][a] - rows["width"][a]/2, f - w/2)
            hi = max(rows["freq"][a] + rows["width"][a]/2, f + w/2)
            for key in ("freq", "width", "snr"):
                rows[key][a] = (rows[key][a]*ca + rows[key][i]*ci)/(ca + ci)
            da, di = rows["t1"][a] - rows["t0"][a], rows["t1"][i] - rows["t0"][i]
            rows["level"][a] = 10*np.log10((10**(rows["level"][a]/10)*da + 10**(rows["level"][i]/10)*di)/(da + di))
            rows["t1"][a] = max(rows["t1"][a], rows["t1"][i])
            rows["cells"][a] = ca + ci
            for kk in band((lo + hi)/2, hi - lo):
                last[kk] = j
        idx = np.array(keep, int)
        return Inventory(self.Fs, self.cf, self.nfft, self.seconds, **{k: v[idx] for k, v in rows.items()})

    def rows(self):
        """A dict a burst (t0, t1, freq as absolute Hz, width, snr, level, artifact)"""
        return [{"t0": float(a), "t1": float(b), "freq": float(self.cf + f), "width": float(w), "snr": float(s),
                 "level": float(l), "artifact": int(r)}
                for a, b, f, w, s, l, r in zip(self.t0, self.t1, self.freq, self.width, self.snr, self.level, self.artifact)]

    def __str__(self):
        from pysdrlib import units
        own = int(np.count_nonzero(self.artifact))
        head = (f"{len(self)} bursts in {self.seconds:.1f} s" + (f" ({own} the radio's own)" if own else "") +
                f", {units.format(self.Fs/self.nfft, 'Hz', precision=3, prefix='k') if self.nfft else '-'} bins, "
                f"{self.nfft/self.Fs*1e6 if self.nfft else 0:.1f} us frames")
        real = self.artifact == 0
        if not real.any():
            return head
        d = self.duration[real]*1e3
        return (head + f"; lengths {np.median(d):.3f} ms median ({np.percentile(d, 90):.3f} at 90%), widths "
                f"{units.format(float(np.median(self.width[real])), 'Hz', precision=3, prefix='k')} median, SNR "
                f"{np.median(self.snr[real]):.1f} dB median")

    __repr__ = __str__

def _nfft(Fs):
    """Frames of about settings.burst.FRAME seconds, a power of two"""
    s = settings.burst
    n = 1 << int(round(np.log2(max(Fs*s.FRAME, 1))))
    return int(np.clip(n, s.MIN_NFFT, s.MAX_NFFT))

def _runs(mask):
    """(row, start, stop) of the True runs along each row of a 2-D mask, sorted by row then start"""
    r, c = mask.shape
    pad = np.zeros((r, c + 2), np.int8)
    pad[:, 1:-1] = mask
    d = np.diff(pad, axis=1)
    rs, ss = np.nonzero(d == 1)
    _, es = np.nonzero(d == -1)
    return rs, ss, es

def _components(n, u, v):
    """Labels (the smallest node of each) of the graph of n nodes with edges u-v: hooking and pointer jumping, as
    Shiloach-Vishkin (O(log n) rounds of array operations)"""
    L = np.arange(n)
    if not len(u):
        return L
    while True:
        a, b = L[u], L[v]
        if np.array_equal(a, b):
            return L
        np.minimum.at(L, np.maximum(a, b), np.minimum(a, b))
        while True:
            L2 = L[L]
            if np.array_equal(L2, L):
                break
            L = L2

def _links(rows, starts, stops, rows2, starts2, stops2, touch=1):
    """Edges (i, j): run i of rows `rows` overlaps or touches (within `touch` bins) run j, j in the row after i's.
    Both sets sorted by row then start"""
    if not len(rows) or not len(rows2):
        return np.zeros(0, int), np.zeros(0, int)
    W = int(max(stops.max(), stops2.max())) + 2*touch + 2
    key_end = rows.astype(np.int64)*W + stops # increasing: sorted by row then start, and runs of a row don't overlap
    want = (rows2.astype(np.int64) - 1)*W + starts2 - touch # run i in row r2-1 with stop > start2 - touch
    i = np.searchsorted(key_end, want, side="right")
    us, vs = [], []
    j = np.arange(len(rows2))
    while len(j):
        ok = i < len(rows)
        j, i = j[ok], i[ok]
        ok = (rows[i] == rows2[j] - 1) & (starts[i] < stops2[j] + touch)
        j, i = j[ok], i[ok]
        us.append(i)
        vs.append(j)
        i = i + 1
    return np.concatenate(us), np.concatenate(vs)

class BurstFinder:
    """The bursts of a stream (see the module). Fs, cf: the stream's; nfft: frame length (default from
    settings.burst.FRAME); pfa: false alarms a cell for a burst's strongest; the rest from settings.burst"""
    def __init__(self, Fs, cf=0.0, nfft=SENTINEL, pfa=SENTINEL):
        s = settings.burst
        self.Fs, self.cf = float(Fs), float(cf)
        self.nfft = _nfft(Fs) if nfft is SENTINEL else int(nfft)
        self.pfa = s.PFA if pfa is SENTINEL else float(pfa)
        n = self.nfft
        self._win = np.hanning(n).astype(np.float32)
        self._norm = float(n*np.sum(self._win.astype(np.float64)**2)) # |X|^2 summed over bins / this = mean |x|^2
        k = s.BINS
        dof = periodogram_dof(n, n, 1, k)
        self._hi, self._lo = gamma_isf(self.pfa, dof), gamma_isf(s.PFA_LO, dof)
        self._q = s.QUANTILE
        self._qscale = -np.log(1 - s.QUANTILE/100) # an exponential's quantile over its mean
        self._tail = np.zeros(0, np.complex64)
        self._pending = [] # frames' powers (fftshifted) not yet decided
        self._frame = 0 # stream frame index of the first pending frame
        self._levels = [] # the last segments' noise levels a bin
        self._busy = None # segments in a row a bin has had too few quiet frames for a level of its own
        self._stuck = max(1, int(round(s.STUCK*self.Fs/(n*s.SEGMENT))))
        self._open = None # bursts still open at the last decided frame: their sums and their last row's runs
        self._done = []
        self._read = 0

    @property
    def seconds(self):
        return self._read/self.Fs

    def step(self, x):
        """Feed samples; the bursts closed since the last call (an Inventory)"""
        x = np.asarray(x, dtype=np.complex64).ravel()
        self._read += len(x)
        n = self.nfft
        x = np.concatenate((self._tail, x)) if len(self._tail) else x
        m = len(x)//n
        self._tail = x[m*n:].copy()
        if m:
            X = fft(x[:m*n].reshape(m, n)*self._win, axis=1)
            P = (X.real**2 + X.imag**2).astype(np.float32)
            self._pending.append(np.fft.fftshift(P, axes=1))
        seg = settings.burst.SEGMENT
        have = sum(len(p) for p in self._pending)
        out = []
        if have >= seg:
            P = np.concatenate(self._pending)
            k = have//seg*seg
            for a in range(0, k, seg):
                out.append(self._segment(P[a:a + seg]))
            self._pending = [P[k:]] if k < have else []
        return self._take(out)

    def close(self):
        """The bursts still open or pending, decided now (the stream has ended)"""
        out = []
        if self._pending:
            P = np.concatenate(self._pending)
            self._pending = []
            if len(P):
                out.append(self._segment(P))
        out.append(self._closed(self._open, final=True))
        self._open = None
        return self._take(out)

    def _take(self, parts):
        parts = [p for p in parts if p is not None and len(p["t0"])]
        inv = Inventory.joined([Inventory(self.Fs, self.cf, self.nfft, self.seconds, **p) for p in parts], self.Fs,
                               self.cf, self.nfft, self.seconds)
        self._done.append(inv)
        return inv

    def inventory(self):
        """Every burst decided so far"""
        inv = Inventory.joined(self._done, self.Fs, self.cf, self.nfft, self.seconds)
        self._splatter(inv)
        return inv

    def _splatter(self, inv):
        """Mark (Inventory.artifact) the short bursts that start or end within a frame of a burst SPLATTER_DB stronger: a
        strong burst's keying spreads over the band for a frame or two, and it reads as bursts of its own"""
        s = settings.burst
        if not len(inv):
            return
        f = self.nfft/self.Fs
        n = int(np.ceil(inv.seconds/f)) + 3
        short = (inv.t1 - inv.t0) <= s.SPLATTER_FRAMES*f + 1e-12
        for edge in (inv.t0, inv.t1):
            at = np.clip(np.round(edge/f).astype(np.int64) + 1, 1, n - 2)
            top = np.full(n, -np.inf)
            np.maximum.at(top, at[~short], inv.level[~short])
            near = np.maximum(np.maximum(top[at - 1], top[at]), top[at + 1])
            inv.artifact[short & (inv.artifact == 0) & (near >= inv.level + s.SPLATTER_DB)] = SPLATTER

    def _box(self, Z):
        """The mean of BINS bins, centred (the ends average what they have)"""
        k = settings.burst.BINS
        if k <= 1:
            return Z
        c = np.zeros((len(Z), Z.shape[1] + 1), np.float32)
        np.cumsum(Z, axis=1, out=c[:, 1:])
        nb = Z.shape[1]
        lo = np.clip(np.arange(nb) - k//2, 0, nb)
        hi = np.clip(np.arange(nb) - k//2 + k, 0, nb)
        return (c[:, hi] - c[:, lo])/(hi - lo)

    def _floor(self, P):
        """The noise level a bin for a segment P: the low percentile of its quiet frames (under the low threshold over
        the level before: a burst longer than the segment does not raise it), into the history, its median. A bin with
        under MIN_QUIET of its frames quiet keeps its level, for STUCK seconds at most (then the level moved: a gain
        step, a carrier come on to stay)"""
        s = settings.burst
        n = len(P)
        first = not self._levels
        if first: # (nothing before to tell the quiet frames by: the level of all of them, then of those it leaves quiet)
            prev = np.maximum(np.percentile(P, self._q, axis=0)/self._qscale, 1e-30).astype(np.float32)
            self._busy = np.zeros(P.shape[1], np.int64)
        else:
            prev = np.maximum(np.median(np.array(self._levels), axis=0), 1e-30).astype(np.float32)
        loud = self._box(P/prev) > self._lo
        quiet = n - loud.sum(axis=0)
        Q = np.where(loud, np.inf, P)
        Q.sort(axis=0)
        at = np.clip(np.floor(self._q/100*(quiet - 1)).astype(np.int64), 0, n - 1)
        lvl = np.take_along_axis(Q, at[None, :], axis=0)[0]/self._qscale
        few = quiet < s.MIN_QUIET*n
        self._busy = np.where(few, self._busy + 1, 0)
        late = few & (self._busy > self._stuck)
        if late.any(): # (stuck long enough: the level is what the segment says)
            lvl[late] = np.percentile(P[:, late], self._q, axis=0)/self._qscale
        lvl = np.where(few & ~late, prev, lvl)
        if first:
            self._levels = [lvl]
            return np.maximum(lvl, 1e-30).astype(np.float32)
        self._levels = (self._levels + [lvl])[-s.HISTORY:]
        return np.maximum(np.median(np.array(self._levels), axis=0), 1e-30).astype(np.float32)

    def _segment(self, P):
        """Decide a segment of frames P (frames x bins, fftshifted powers): the bursts it closes (columns), the open ones
        carried"""
        s = settings.burst
        mu = self._floor(P)
        Z = P/mu
        Zs = self._box(Z)
        rows, starts, stops = _runs(Zs > self._lo)
        f0 = self._frame
        self._frame += len(P)
        # Each run's sums: the excess power over the noise (for the level and the centroid), the ratio (the SNR), cells
        ex = np.maximum(P - mu, 0)
        nb = P.shape[1]
        cE = np.zeros((len(P), nb + 1), np.float64)
        np.cumsum(ex, axis=1, out=cE[:, 1:])
        cB = np.zeros((len(P), nb + 1), np.float64)
        np.cumsum(ex*np.arange(nb, dtype=np.float32), axis=1, out=cB[:, 1:])
        b2 = np.arange(nb, dtype=np.float64)**2
        cB2 = np.zeros((len(P), nb + 1), np.float64)
        np.cumsum(ex*b2, axis=1, out=cB2[:, 1:])
        cZ = np.zeros((len(P), nb + 1), np.float64)
        np.cumsum(Z, axis=1, out=cZ[:, 1:])
        E = cE[rows, stops] - cE[rows, starts]
        B = cB[rows, stops] - cB[rows, starts]
        B2 = cB2[rows, stops] - cB2[rows, starts]
        Zsum = cZ[rows, stops] - cZ[rows, starts]
        cells = (stops - starts).astype(np.int64)
        flat = Zs.ravel()
        if len(rows):
            idx = np.empty(2*len(rows), np.int64)
            idx[0::2] = rows*nb + starts
            idx[1::2] = rows*nb + stops
            peak = np.maximum.reduceat(np.append(flat, 0), np.minimum(idx, len(flat)))[0::2]
        else:
            peak = np.zeros(0, np.float32)
        # Nodes: the bursts carried open (first), then this segment's runs; edges between runs of consecutive frames
        # that overlap or touch, and from a carried burst to runs of this segment's first frame its last frame's touch
        op = self._open
        no = 0 if op is None else len(op["E"])
        u, v = _links(rows, starts, stops, rows, starts, stops)
        u, v = u + no, v + no
        if no:
            lr, ls, le, lid = op["last"] # (row -1: the frame before this segment's first)
            cu, cv = _links(lr, ls, le, rows, starts, stops)
            u, v = np.concatenate((lid[cu], u)), np.concatenate((cv + no, v))
        N = no + len(rows)
        if not N:
            self._open = None
            return None
        L = _components(N, u, v)
        _, lab = np.unique(L, return_inverse=True)
        G = int(lab.max()) + 1
        def node(key, run): # (a value a node: the carried bursts', then the runs')
            return np.concatenate((op[key], run)).astype(float) if no else np.asarray(run, float)
        r0, r1 = node("r0", f0 + rows), node("r1", f0 + rows)
        b0, b1 = node("b0", starts), node("b1", stops)
        sums = {k_: node(k_, v_) for k_, v_ in (("E", E), ("B", B), ("B2", B2), ("Z", Zsum), ("cells", cells), ("peak", peak))}
        g = {"r0": np.full(G, np.inf), "r1": np.full(G, -np.inf), "b0": np.full(G, np.inf), "b1": np.full(G, -np.inf),
             "peak": np.zeros(G)}
        np.minimum.at(g["r0"], lab, r0)
        np.maximum.at(g["r1"], lab, r1)
        np.minimum.at(g["b0"], lab, b0)
        np.maximum.at(g["b1"], lab, b1)
        np.maximum.at(g["peak"], lab, sums["peak"])
        for k_ in ("E", "B", "B2", "Z", "cells"):
            g[k_] = np.bincount(lab, weights=sums[k_], minlength=G)
        # Open: a burst with a run in this segment's last frame; the rest are closed
        last = f0 + len(P) - 1
        is_open = g["r1"] >= last
        runs_last = (rows == len(P) - 1)
        self._open = None
        if is_open.any():
            keep = np.flatnonzero(is_open)
            new = -np.ones(G, int)
            new[keep] = np.arange(len(keep))
            rl = np.flatnonzero(runs_last)
            self._open = {k_: g[k_][keep] for k_ in g}
            self._open["last"] = (np.full(len(rl), -1), starts[rl], stops[rl], new[lab[no + rl]])
        closed = {k_: g[k_][~is_open] for k_ in g}
        return self._closed(closed)

    def _closed(self, g, final=False):
        """Columns of the bursts g (component sums) that pass: one cell over the high level, MIN_CELLS cells"""
        if g is None or not len(g["E"]):
            return None
        s = settings.burst
        ok = (g["peak"] > self._hi) & (g["cells"] >= s.MIN_CELLS)
        g = {k: v[ok] for k, v in g.items() if k != "last"}
        if not len(g["E"]):
            return None
        n, Fs = self.nfft, self.Fs
        df = Fs/n
        frames = g["r1"] - g["r0"] + 1
        centre = g["B"]/np.maximum(g["E"], 1e-30)
        # The width: of the flat spectrum with the same spread of power over the bins (sqrt(12) x the power-weighted
        # standard deviation), the Hann window's own spread taken out; no wider than the cells it covers. (The cells'
        # extent alone follows a strong burst's skirts down to the noise)
        var = np.maximum(g["B2"]/np.maximum(g["E"], 1e-30) - centre**2 - _HANN_VAR, 1/12)
        extent = np.maximum(g["b1"] - g["b0"] - (s.BINS - 1), 1)
        width = np.minimum(np.sqrt(12*var), extent)*df
        freq = (centre - n//2)*df
        snr = 10*np.log10(np.maximum(g["Z"]/np.maximum(g["cells"], 1) - 1, 1e-3))
        level = 10*np.log10(np.maximum(g["E"]/frames/self._norm, 1e-30))
        art = np.zeros(len(freq), np.uint8)
        art[(np.abs(freq) <= s.CENTRE_BINS*df) & (width <= s.CENTRE_WIDTH*df)] = CENTRE
        art[np.abs(freq) + width/2 > (0.5 - s.EDGE)*Fs] = EDGE
        return {"t0": g["r0"]*n/Fs, "t1": (g["r1"] + 1)*n/Fs, "freq": freq, "width": width, "snr": snr, "level": level,
                "cells": g["cells"], "artifact": art}

def find(source, Fs=None, cf=None, seconds=None, block=1 << 20, **kw):
    """The bursts of a source (rp.source.File, SigMF, Device: its Fs and cf) or an array of samples (Fs, cf given):
    an Inventory of the first `seconds` (all of a file). kw: BurstFinder's"""
    if isinstance(source, np.ndarray) or isinstance(source, (list, tuple)):
        x = np.asarray(source)
        if Fs is None:
            raise ValueError("find: an array needs Fs")
        if seconds is not None:
            x = x[:int(seconds*Fs)]
        f = BurstFinder(Fs, cf or 0.0, **kw)
        for a in range(0, len(x), block):
            f.step(x[a:a + block])
        f.close()
        return f.inventory()
    Fs = Fs or source.Fs
    cf = cf if cf is not None else float(getattr(source, "cf", 0.0) or 0.0)
    f = BurstFinder(Fs, cf, **kw)
    want = None if seconds is None else int(seconds*Fs)
    for b in source(block):
        x = np.asarray(getattr(b, "data", b))
        if want is not None:
            x = x[:max(0, want - f._read)]
        if len(x):
            f.step(x)
        if want is not None and f._read >= want:
            break
    f.close()
    return f.inventory()
