r"""Pattern search over delay, frequency and drift: find every place a known pattern lies in a signal

    found = x + rp.sync.PatternSearch("pattern/ft8", freq=100)        # a list: one block per signal found, each its own
    for b in found:                                                   # stream, moved to 0 Hz, from the pattern's data
        b.ctx["detection"]                                            # {"time", "freq", "metric", "snr", ...}
    hits = rp.sync.search(x, {"prn7": pattern}, Fs=2.046e6, freq=5e3)  # the detections alone

The pattern (rpps.sequence.Pattern: a definition, or built) is segments of known waveforms on a time-frequency grid:
Costas arrays of tones, up and down chirps, spreading code periods, a preamble.

## The statistic

Segment k (waveform w_k at offset a_k, weight v_k) correlated at delay d and frequency f, over the noise's share of it:

$$T_k(d, f) = \frac{|\sum_n x[d + a_k + n]\, w_k^*[n]\, e^{-j 2\pi f n}|^2}{N_k(f)}, \qquad
M = \frac{\sum_k v_k T_k}{\sum_k v_k}$$

Segments add without their phases. $N_k(f)$ is the median over the window's delays (over ln 2: its mean in noise),
the lower quartile of it taken over neighboring frequencies (so it follows colored noise), at most 4 times that of all
frequencies (so a strong signal's own energy cannot hide it). In noise alone T_k is exponential and M is Gamma distributed, so the threshold follows from `pfa`, the chance a
window of noise gives a detection at all: Q(shape, shape M) = pfa / cells, cells every delay, frequency, drift and
pattern tried, shape (sum v)^2 / sum v^2 (the segments, when their weights are equal). Peaks that pass are ranked,
and sidelobes told, by the same sum over one noise level for all frequencies: the correlation's power.

Two guards against what is not noise: in a pattern of 3 or more segments, each counts toward a detection at most so
much that a quarter of them (2 at least) must carry it (a burst of power, or a strong signal matching a few segments
elsewhere, is not the pattern), and each frequency is judged against its own level over the window's
delays (a steady tone raises M at every delay, and its spread with it: what is left above the level, over
sqrt(1 + 2 excess), is tested as noise would be).

A delay and a frequency that trade against each other (a chirp's ridge) are told apart by a pattern that slopes both
ways: up and down chirps, whose ridges cross at one point.

## The search

FFTs of one window of candidate starts at a time, at absolute stream positions (the output does not depend on how the
stream is cut). Each distinct waveform is correlated at every frequency by moving its spectrum along the window's: a bin
step apart (default a third of one over the longest segment). A narrow waveform (a tone pattern) is correlated over its
own band only, on a delay grid just fine enough for it, which costs that much less. Peaks are then refined on the
samples (delay to a fraction of a sample, frequency and drift between the grid's; a waveform that fills the band is
moved by fractions of a sample to find it), and detections closer than the
pattern's guard keep the strongest: within `guard` time and frequency, a weaker one under `ratio` of the stronger one's
excess is a sidelobe of it (defaults: the pattern's span, its band, 0.8; two signals closer than that and farther apart
in strength need one taken out first: rp.sync.successive). References are not compared with each other, and a strong
signal also passes the threshold where only part of the pattern matches it: keep the strongest, or what a check passes.

Limits: the delay grid of a waveform that fills the band is whole samples (up to 4 dB less metric half a sample off:
oversample, or allow for it in the signal's level); the memory of a window grows with frequencies x delays; delays
before the stream's first sample and patterns cut by its end are not searched.

## Output

One block per detection (rp.sync.Burst's form: `Data` of a new stream, flushed, placed at its absolute position), so
what follows runs on each: a profile's {"sync": "find_pattern"} step builds its later steps anew for every one
(rpps.profile.burst). The block is the pattern's data spans (the whole frame without any, or `length` samples), moved
to 0 Hz (drift taken off too), shifted to the fraction of a sample, the first segment's phase taken off (`derotate`) and
scaled to the signal's amplitude 1 (`normalize`). `ctx["detection"]`: name, time [s from the stream's first sample],
start (samples, fraction and all), freq [Hz], drift [Hz/s], metric (M: about 1 + the signal's energy to noise in a
segment), threshold, snr [dB, a sample], gain, and the pattern's fields.

Continuous spreading codes: rp.sync.PatternTrack finds one with this search and then follows it.

References: R. Frank, S. Reible, IEEE Trans. Sonics and Ultrasonics, 1977 (ambiguity of chirps); S. Franke, B.
Somerville, J. Taylor, QEX July/August 2020 (FT8's search); K. Borre et al., A Software-Defined GPS and Galileo
Receiver, 2007 (the parallel code phase search).
"""
import functools
from types import SimpleNamespace

import numpy as np

from .. import _strings
from ..base.meta import Stream
from ..base.rpps import Pipe
from ..base.types import Category, Rep
from ..math.fft import fft, ifft
from ..math.interp import parabolic_offset
from ..math.prob import igamc
from ..sequence.pattern import Pattern
from . import settings
from .burst import BurstTx

_s = _strings.of(__name__)


class PatternHit(SimpleNamespace):
    """One detection: name, start (samples from the stream's first), time [s], freq [Hz], drift [Hz/s], metric,
    threshold, snr [dB per sample], gain (amplitude), phase [rad], fields (the pattern's)"""


@functools.lru_cache(maxsize=256) # (a tracker asks the same every window)
def gamma_threshold(shape, p):
    """The mean of `shape` unit exponentials' x with Q(shape, shape x) = p: what noise alone exceeds with probability p"""
    lo, hi = 1.0, 2.0
    while igamc(shape, shape*hi) > p:
        lo, hi = hi, 2*hi
    for _ in range(60):
        mid = (lo + hi)/2
        lo, hi = (mid, hi) if igamc(shape, shape*mid) > p else (lo, mid)
    return hi

def _gamma_median(shape):
    lo, hi = 0.0, 4.0
    for _ in range(60):
        mid = (lo + hi)/2
        lo, hi = (mid, hi) if igamc(shape, shape*mid) > 0.5 else (lo, mid)
    return hi

def _pow2(n):
    return 1 << int(np.ceil(np.log2(max(n, 2))))

def _band(spectrum):
    """(first bin, bins) of the shortest circular run of bins with settings.pattern_search.ENERGY of the spectrum's
    energy"""
    p = np.abs(spectrum)**2
    N = len(p)
    c = np.concatenate(([0.0], np.cumsum(np.concatenate((p, p)))))
    ends = np.searchsorted(c, c[:N] + settings.pattern_search.ENERGY*c[N])
    width = np.minimum(ends - np.arange(N), N)
    lo = int(np.argmin(width))
    return lo, int(width[lo])

def _running_level(x, width, q=25):
    """The q-th percentile of the `width` items around each (fewer at the ends: the window slid inside)"""
    n = len(x)
    width = min(width, n)
    if width >= n:
        return np.full(n, np.percentile(x, q))
    level = np.percentile(np.lib.stride_tricks.sliding_window_view(x, width), q, axis=1)
    return level[np.clip(np.arange(n) - width//2, 0, len(level) - 1)]


class _Ref:
    """One pattern prepared for windows of a sample rate (see _Searcher)"""


class _Searcher:
    """The search of windows of samples, without the stream: patterns {name: (Pattern, fields)} at a sample rate.
    freq: (low, high) in cycles a sample, step; drift: (most, step) in cycles a sample squared"""
    def __init__(self, patterns, freq, step, drift, pfa, window, limit, guard):
        self.pfa, self.limit = float(pfa), int(limit)
        periods = {p.period for p, _ in patterns.values()}
        if len(periods) > 1:
            raise ValueError(_s.patternsearch_patterns_searched_together_repeat_with())
        self.period = periods.pop()
        self.span = max(p.span for p, _ in patterns.values())
        longest = max(len(w) for p, _ in patterns.values() for w in p.waves)
        want = window if window is not None else self.span if self.period else max(self.span, 4*longest, 256)
        want = max(int(want), self.period or 1)
        guess = _pow2(want + self.span + 128)
        self.refs = []
        occupied = []
        for name, (p, fields) in patterns.items():
            r = _Ref()
            r.name, r.pattern, r.fields = name, p, fields
            r.bands = [_band(fft(w, guess)) for w in p.waves]
            self.refs.append(r)
            occupied += [b for _, b in r.bands]
        self.M = min(guess, _pow2(2*max(occupied)))
        self.stride = guess//self.M # Delay grid, samples
        self.pad = settings.pattern_search.PADDING
        self.margin = self.stride*((self.stride + self.pad)//self.stride + 1)
        self.N = _pow2(want + self.span + 2*self.margin + self.stride)
        grow = self.N//guess
        self.M *= grow # (the same grid on the longer transform)
        self.window = self.stride*((want + self.stride - 1)//self.stride) # Candidate starts of one window apart
        self.candidates = self.period or self.window
        self.J = (self.candidates + self.stride - 1)//self.stride
        N = self.N
        step = step if step is not None else 1/(3*longest)
        self.mstep = max(1, int(step*N))
        lo, hi = freq
        first, last = int(np.floor(lo*N/self.mstep + 0.5)), int(np.floor(hi*N/self.mstep + 0.5))
        self.bins = self.mstep*np.arange(first, last + 1)
        most, dstep = drift
        if most > 0:
            dstep = dstep if dstep is not None else 2/(3*longest*self.span)
            k = int(np.ceil(most/dstep))
            self.drifts = np.linspace(-most, most, 2*k + 1)
            self.drift_step = most/k
        else:
            self.drifts, self.drift_step = np.zeros(1), 0.0
        for r in self.refs:
            p = r.pattern
            r.S = [fft(w, N) for w in p.waves]
            r.bands = [_band(S) for S in r.S]
            r.E = np.array([np.sum(np.abs(w)**2) for w in p.waves])
            r.weights = np.array([v for _, _, v in p.segments])
            r.W = float(r.weights.sum())
            r.shape = r.W**2/float(np.sum(r.weights**2))
            cells = len(self.bins)*self.J*len(self.drifts)*len(self.refs)
            r.threshold = gamma_threshold(r.shape, self.pfa/cells)
            r.median = _gamma_median(r.shape)
            # The whole pattern's band (cycles a sample) and the guard around a detection
            edges = [((lo + N//2) % N - N//2, b) for lo, b in r.bands]
            r.width = (max(a + b for a, b in edges) - min(a for a, _ in edges))/N
            g = {**p.guard, **guard}
            r.guard_t = g.get("time", self.period or p.span)
            r.guard_f = g.get("freq", max(r.width, 4/longest))
            r.ratio = g.get("ratio", 0.8)
            r.near_t = max(2*self.stride, 2/max(r.width, 1/N))
            r.near_f = max(1.5/longest, self.mstep/N)
            # Frequency bins each waveform is correlated at: the grid, moved by the drift at each of its segments
            q = max(1, self.mstep//2) # (shifts on half the grid's step, so drifts share rows)
            r.shifts = q*np.array([[int(np.rint(rho*(at + len(p.waves[u])/2)*N/q)) for at, u, _ in p.segments]
                                   for rho in self.drifts])
            r.rows = [self._rows(r, u, self.bins) for u in range(len(p.waves))]

    @staticmethod
    def _rows(r, u, bins):
        """The frequency rows waveform u is correlated at for the grid's frequencies `bins`"""
        return np.unique(np.concatenate([bins + s for k, (_, v, _) in enumerate(r.pattern.segments) if v == u
                                         for s in np.unique(r.shifts[:, k])]))

    def _correlate(self, X, r, u, valid, rows, columns, medians=True):
        """|c|^2 of waveform u at the frequency rows `rows` and the first `columns` delays of the grid (those read: a long
        pattern's transform has many times as many), and each row's noise in it (its median over the `valid` delays, as
        a mean; None unless `medians`). columns 0: the noise alone, nothing kept"""
        N, M = self.N, self.M
        lo, width = r.bands[u]
        if M >= N:
            lo, width = 0, N
        elif width > M:
            width = M
        k = (lo + np.arange(width)) % N
        out = np.empty((len(rows), columns), np.float32)
        S = (np.conj(r.S[u][k])*(M/N)).astype(np.complex64)
        # The samples' spectrum from every start, as views of it written twice (X[(k + m) % N] for each row m)
        moved = np.lib.stride_tricks.sliding_window_view(np.concatenate((X, X)), width)
        D = L = count = middle = turn = None
        if medians:
            # The noise is read at every D-th valid delay, D a power of two: those alone come of the spectrum folded
            # down to M/D points and transformed, a fraction of the work of every delay
            at = np.flatnonzero(valid) # (one run of them)
            D = 1 << (max(1, len(at)//settings.pattern_search.MEDIAN).bit_length() - 1)
            first, count, L = int(at[0]), len(range(0, len(at), D)), M//D
            turn = np.exp(2j*np.pi*(np.arange(M)*first % M)/M).astype(np.complex64)
            middle = []
        chunk = max(1, settings.pattern_search.CHUNK//M)
        for i in range(0, len(rows), chunk):
            m = rows[i:i + chunk]
            part = moved[(lo + m) % N]*S
            if width == M and lo == 0:
                Q = part
            else:
                Q = np.zeros((len(m), M), np.complex64)
                Q[:, k % M] = part
            if medians:
                c = ifft((Q*turn).reshape(len(m), D, L).sum(axis=1), axis=1)[:, :count]
                middle.append(np.median(c.real**2 + c.imag**2, axis=1)/(D*D))
            if columns:
                c = ifft(Q, axis=1)[:, :columns]
                out[i:i + len(m)] = c.real**2 + c.imag**2
        return out, np.concatenate(middle)/np.log(2) if medians else None

    def _levels(self, r, medians):
        """The noise of each waveform's rows from their medians, and of each waveform over all frequencies: one level a
        sample for all waveforms (the least any shows: a pattern's own signal raises some)"""
        quiet = min(float(np.percentile(m, 25))/E for m, E in zip(medians, r.E))
        quiet = max(quiet, max(float(m.max())/E for m, E in zip(medians, r.E))*1e-9, 1e-30)
        spread = int(np.clip(2*int(np.ceil(2*r.width*self.N/self.mstep)) + 1, 9, 301))
        noise = [np.clip(_running_level(m, spread), 1e-3*quiet*E, settings.pattern_search.LOCAL*quiet*E)
                 for m, E in zip(medians, r.E)]
        return noise, quiet*r.E

    def scan(self, seg, first, count, end):
        """The peaks of one window: seg holds the samples from `margin` before the window's start, zeros where there are
        none; candidate starts `first` to `count` samples into the window; end: the samples seg has, from the window's
        start. Gives [PatternHit-like dicts], strongest first, positions from the window's start"""
        S, M0 = self.stride, self.margin//self.stride
        X = fft(seg, self.N).astype(np.complex64)
        j0, j1 = (first + S - 1)//S, min(self.J, (count + S - 1)//S)
        found = []
        for r in self.refs:
            p = r.pattern
            usable = min(j1, (end - p.span)//S + 1) # Starts whose whole pattern is in the samples
            if usable <= j0:
                continue
            J = usable - j0
            valid, columns = [], []
            for u, w in enumerate(p.waves):
                ats = [at for at, v, _ in p.segments if v == u]
                lags = np.arange(self.M)*S - self.margin
                ok = (lags >= max(first, min(ats))) & (lags <= min(count + max(ats), end - len(w)))
                if ok.sum() < 8:
                    ok = (lags >= first) & (lags <= max(end - len(w), first + 8*S))
                read = M0 + usable + max((int(np.rint(at/S)) for at in ats), default=0)
                valid.append(ok)
                columns.append(min(max(read, int(np.flatnonzero(ok).max(initial=-1)) + 1), self.M))
            # The frequencies are searched a block at a time where the correlations of all of them would not fit
            # settings.pattern_search.GRID (the noise then found first, the correlations made twice)
            whole = sum(len(r.rows[u])*c for u, c in enumerate(columns)) <= settings.pattern_search.GRID
            block = len(self.bins) if whole else max(1, settings.pattern_search.GRID//sum(columns))
            raw = [self._correlate(X, r, u, valid[u], r.rows[u], columns[u] if whole else 0) for u in range(len(p.waves))]
            noise, overall = self._levels(r, [m for _, m in raw])
            K = len(p.segments) # A detection needs a quarter of the segments (2 of 3 or more) at the threshold's level
            cap = r.threshold*r.W/max(2, (K + 3)//4) if K >= 3 else np.inf
            cells = [] # Those that passed: (frequency, delay, power, metric, drift)
            for start in range(0, len(self.bins), block):
                bins = self.bins[start:start + block]
                T, rows_of, level_at = [], [], []
                for u in range(len(p.waves)):
                    rows = r.rows[u] if whole else self._rows(r, u, bins)
                    power = raw[u][0] if whole else self._correlate(X, r, u, valid[u], rows, columns[u], False)[0]
                    level = noise[u] if whole else noise[u][np.searchsorted(r.rows[u], rows)]
                    power /= level[:, None].astype(np.float32)
                    T.append(power)
                    rows_of.append(rows)
                    level_at.append(level)
                if whole:
                    raw = None # (T holds the correlations now)
                value = metric = passed = best = capped = ok = power = total = None
                for d, rho in enumerate(self.drifts):
                    total = np.zeros((len(bins), J), np.float32)
                    power = np.zeros_like(total) # Over one noise level at every frequency: what peaks are ranked by
                    capped = total if np.isinf(cap) else total.copy()
                    for k, (at, u, v) in enumerate(p.segments):
                        off = M0 + j0 + int(np.rint(at/S))
                        at_rows = np.searchsorted(rows_of[u], bins + r.shifts[d, k])
                        same = len(at_rows) == len(T[u]) and not r.shifts[d, k] # (every frequency, where it is)
                        weight = (level_at[u][at_rows]/overall[u]).astype(np.float32)
                        for a in range(0, len(bins), settings.pattern_search.ROWS): # (a few frequencies at a time: no copy of it all)
                            b = min(a + settings.pattern_search.ROWS, len(bins))
                            part = (T[u][a:b, off:off + J] if same else T[u][at_rows[a:b], off:off + J])*np.float32(v)
                            total[a:b] += part
                            power[a:b] += part*weight[a:b, None]
                            if capped is not total:
                                capped[a:b] += np.minimum(part, np.float32(cap))
                    total /= r.W
                    power /= r.W
                    if capped is not total:
                        capped /= r.W
                    ok = np.empty(total.shape, bool)
                    for a in range(0, len(total), settings.pattern_search.ROWS): # (a few frequencies at a time, as above)
                        b = a + settings.pattern_search.ROWS
                        ok[a:b] = (self._level(total[a:b], r) >= r.threshold) & (capped[a:b] >= r.threshold)
                    if value is None:
                        value, metric, passed, best = power, total, ok, np.zeros(power.shape, np.int16)
                    else:
                        more = power > value
                        value, metric = np.where(more, power, value), np.where(more, total, metric)
                        best = np.where(more, d, best)
                        passed |= ok
                del T # (the correlations are done with: the peaks are looked for among the cells that passed)
                m, j = np.nonzero(passed)
                cells.append((m + start, j, value[m, j], metric[m, j], best[m, j]))
                del value, metric, passed, best, total, power, capped, ok
            found += self._peaks(r, *(np.concatenate(c) for c in zip(*cells)), j0, overall)
        return sorted(found, key=lambda h: -h["power"])[:self.limit]

    def _level(self, M, r):
        """Each frequency judged against its own level over the delays (see the module)"""
        if M.shape[1] < 16:
            return M
        centre = np.median(M[:, ::max(1, M.shape[1]//settings.pattern_search.MEDIAN)], axis=1, keepdims=True)
        wide = np.sqrt(1 + 2*np.maximum(centre - r.median, 0))
        return r.median + (M - centre)/wide

    def _peaks(self, r, m, j, v, metric, best, j0, overall):
        """The strongest of the cells that passed (frequency m, delay j, power v; in the grid's order), each taking its
        neighbors with it"""
        out = []
        S = self.stride
        fs = self.bins/self.N
        while len(out) < self.limit and len(v):
            i = int(np.argmax(v))
            top = float(v[i])
            if not np.isfinite(top):
                break
            dt = np.abs(j - j[i])*S
            if self.period:
                dt = np.minimum(dt, np.abs(self.period - dt))
            df = np.abs(fs[m] - fs[m[i]])
            out.append({"ref": r, "start": float((j0 + j[i])*S), "freq": float(fs[m[i]]), "drift": float(self.drifts[best[i]]),
                        "metric": float(metric[i]), "power": top, "noise": np.array(overall)})
            near = (df <= r.near_f) & (dt <= r.near_t)
            side = (df < r.guard_f) & (dt < r.guard_t) & (v - 1 < r.ratio*(top - 1))
            left = ~(near | side)
            left[i] = False
            m, j, v, metric, best = m[left], j[left], v[left], metric[left], best[left]
        return out

    # ---- refinement on the samples

    def _climb(self, seg, r, d, f, rho, noise):
        """(value, delay, frequency, frequency step) of the peak near whole-sample delay d and frequency f"""
        longest = max(len(w) for w in r.pattern.waves)
        fine = min(self.mstep/self.N/2, 0.25/longest) if len(self.bins) > 1 else 0.5/longest
        reach = max(self.stride, 1)
        value = None
        for _ in range(8):
            ds = np.unique(d + np.rint(np.linspace(-reach, reach, 9)).astype(int))
            fs = f + fine*np.arange(-3, 4)
            J = self._objective(self._segments(seg, r, ds, fs, rho, noise), r, noise)
            i, k = np.unravel_index(np.argmax(J), J.shape)
            edge = k in (0, len(fs) - 1) or i in (0, len(ds) - 1)
            d, f, value = int(ds[i]), float(fs[k]), float(J[i, k])
            if not edge:
                if reach <= 1:
                    break
                reach, fine = max(1, reach//3), fine/2.5
        return value, d, f, fine

    def _segments(self, seg, r, d, f, rho, noise):
        """For starts d (samples from the window's, integers) and frequencies f: c (starts, segments, frequencies)"""
        p = r.pattern
        d = np.atleast_1d(d)
        c = np.zeros((len(d), len(p.segments), len(f)), np.complex128)
        for u, w in enumerate(p.waves):
            ks = [k for k, (_, v, _) in enumerate(p.segments) if v == u]
            ats = np.array([p.segments[k][0] for k in ks])
            L = len(w)
            n = np.arange(L)
            E = np.exp(-2j*np.pi*np.outer(n, f))
            per = np.exp(-2j*np.pi*rho*np.outer(ats + L/2, n))*np.conj(w) if rho else np.conj(w)[None, :]
            for i, start in enumerate(d):
                at = self.margin + start + ats
                idx = np.clip(at[:, None] + n[None, :], 0, len(seg) - 1)
                c[i, ks, :] = (seg[idx]*per) @ E
        return c

    def _objective(self, c, r, noise):
        per = r.weights/noise[[u for _, u, _ in r.pattern.segments]]
        return np.einsum("ikf,k->if", np.abs(c)**2, per)/r.W

    def refine(self, seg, h):
        """The peak's delay (to a fraction of a sample), frequency and drift on the samples around it"""
        r = h["ref"]
        noise = h["noise"]
        # A waveform that fills the band has no peak a parabola through whole samples finds: the samples are moved by
        # fractions (band-limited) and searched at each
        wide = r.width > 0.5
        fracs = (0.0, -0.5, -0.25, 0.25) if wide else (0.0,)
        moved = {0.0: seg}
        def at(frac):
            if frac not in moved:
                k = np.fft.fftfreq(len(seg))
                moved[frac] = ifft(fft(seg)*np.exp(2j*np.pi*k*frac))
            return moved[frac]
        def climb(x):
            d, f = int(round(h["start"])), h["freq"]
            if wide: # And a delay may trade against a frequency (a chirp): every pair around the peak, then up from it
                longest = max(len(w) for w in r.pattern.waves)
                reach = settings.pattern_search.REACH
                ds, fs = d + np.arange(-reach, reach + 1), f + np.arange(-3*reach, 3*reach + 1)/(3*longest)
                J = self._objective(self._segments(at(x), r, ds, fs, h["drift"], noise), r, noise)
                i, k = np.unravel_index(np.argmax(J), J.shape)
                d, f = int(ds[i]), float(fs[k])
            return self._climb(at(x), r, d, f, h["drift"], noise) + (x,)
        best = max((climb(x) for x in fracs), key=lambda v: v[0])
        _, d, f, fine, frac = best
        rho = h["drift"]
        y = at(frac)
        if self.drift_step: # The frequency at the pattern's middle held while the drift moves (the two apart)
            middle = float(np.sum([v*(a + len(r.pattern.waves[u])/2) for a, u, v in r.pattern.segments])/r.W)
            step = self.drift_step
            for _ in range(3):
                rs = rho + step*np.linspace(-0.5, 0.5, 5)
                vals = [self._objective(self._segments(y, r, d, np.array([f + (rho - x)*middle]), x, noise), r, noise)[0, 0]
                        for x in rs]
                better = float(_vertex(rs, vals))
                f, rho, step = f + (rho - better)*middle, better, step/2
                fs = f + fine*np.arange(-2, 3)
                f = float(_vertex(fs, self._objective(self._segments(y, r, d, fs, rho, noise), r, noise)[0]))
        fs = np.array([f - fine, f, f + fine])
        J = self._objective(self._segments(y, r, np.array([d - 1, d, d + 1]), fs, rho, noise), r, noise)
        freq = float(_vertex(fs, J[1, :]))
        if wide:
            xs = np.array([frac - 0.125, frac, frac + 0.125])
            vals = [self._objective(self._segments(at(float(x)), r, d, np.array([freq]), rho, noise), r, noise)[0, 0]
                    for x in xs]
            frac = float(_vertex(xs, vals))
            y = at(frac)
            start, whole = d + frac, d
        else:
            start, whole = float(_vertex(np.array([d - 1, d, d + 1]), J[:, 1])), d
        h["start"], h["freq"], h["drift"] = start, freq, rho
        # Amplitude, phase and signal to noise from the segments there
        c = self._segments(y, r, whole, np.array([h["freq"]]), rho, noise)[0, :, 0]
        us = np.array([u for _, u, _ in r.pattern.segments])
        E, N = r.E[us], noise[us]
        amp2 = float(np.sum(r.weights*(np.abs(c)**2 - N)/E**2)/r.W/r.pattern.present)
        sigma2 = float(np.sum(r.weights*N/E)/r.W)
        h["gain"] = float(np.sqrt(max(amp2, 0.01*sigma2/float(np.mean(E)), 1e-30)))
        h["snr"] = float(10*np.log10(h["gain"]**2/max(sigma2, 1e-30)))
        # The first segment's phase at the refined start (the segments were measured from `whole`, moved by `frac`)
        h["phase"] = float(np.angle(c[0]*np.exp(-2j*np.pi*h["freq"]*(h["start"] - whole - (frac if wide else 0.0)))))
        return h

def _vertex(x, y):
    """Where the parabola through three or more equally spaced points peaks, around their largest"""
    i = int(np.clip(np.argmax(y), 1, len(y) - 2))
    a, b, c = (float(y[i - 1]), float(y[i]), float(y[i + 1]))
    move = float(parabolic_offset(a, b, c, peak_only=True, clip=1))
    return x[i] + move*(x[1] - x[0])


def _patterns(spec):
    """{name: (Pattern, fields)} of what a search is given: a Pattern, a sequence definition's name, or {name: either, or
    (either, fields)}"""
    def one(p):
        if isinstance(p, str):
            from .. import sequence
            p = sequence.load(p.removeprefix("sequence/"))
        if not isinstance(p, Pattern):
            raise TypeError(_s.patternsearch_a_rpps_sequence_pattern_or(type_p_name=type(p).__name__))
        return p
    if not isinstance(spec, dict):
        p = one(spec)
        return {p.name: (p, {})}
    if not spec:
        raise ValueError(_s.patternsearch_no_pattern())
    out = {}
    for name, v in spec.items():
        p, fields = v if isinstance(v, tuple) else (v, {})
        out[name] = (one(p), dict(fields))
    return out


class PatternSearch(Pipe):
    """Every place a pattern lies in a stream of samples: one block per detection (see the module)

        found = data + rp.sync.PatternSearch("pattern/ft8", freq=100, pfa=1e-3)

    patterns: a Pattern, a sequence definition's name, or {name: pattern or (pattern, fields)} searched together
    freq: the frequencies searched: f for -f..f Hz, or (low, high) (0: the pattern's own, refined only); step: Hz apart
    drift: the most the frequency may move, Hz/s (0: none); drift_step: Hz/s apart
    pfa: the chance a window of noise gives a detection; window: samples of candidate starts a window takes (default the
        pattern's span, at least 4 of its longest segment and 256; a continuous pattern's candidates are its first period)
    limit: detections a window at most
    data: the pattern's data spans alone (when it has them); False: the frame
    length: samples a detection's block has from its start (data=False or no spans; default the pattern's length)
    guard: {"time": samples, "freq": Hz, "ratio": r} over the pattern's own
    derotate, normalize: take the first segment's phase off the block, scale it to amplitude 1
    rep: "samples" (what a wave step takes) or "symbols" (each sample a chip, as rp.symbol.Keying takes)

    The stream must be at the pattern's rate when it says one. Detections come out in the order of their starts, each once
    no later window can hold a stronger one at the same place; the stream's end (`flush`) gives the rest, a pattern's
    whole span inside the stream (its data may be cut short). Estimates: stream.est[name]: windows, detections."""
    CATEGORY = Category.SYNC
    FIELDS = "detection" # The key of a block's ctx with what a profile's controls may read (rpps.profile.burst)

    def __init__(self, patterns, freq=0.0, step=None, drift=0.0, drift_step=None, pfa=1e-3, window=None, limit=32,
                 data=True, length=None, guard=None, derotate=True, normalize=True, rep="samples", name="search"):
        self.patterns = _patterns(patterns)
        lo, hi = freq if isinstance(freq, (tuple, list)) else (-abs(freq), abs(freq))
        if lo > hi or not 0 < pfa < 1 or limit < 1 or drift < 0:
            raise ValueError(_s.patternsearch_freq_is_a_range_pfa())
        if rep not in ("samples", "symbols"):
            raise ValueError(_s.one_of(what="PatternSearch: rep", choices=('samples', 'symbols'), got=rep))
        self.freq, self.step, self.drift, self.drift_step = (float(lo), float(hi)), step, float(drift), drift_step
        self.pfa, self.window, self.limit = float(pfa), window, int(limit)
        self.data, self.length, self.guard = bool(data), length, dict(guard or {})
        self.derotate, self.normalize, self.rep, self.name = bool(derotate), bool(normalize), rep, name
        self._made = {}

    def __str__(self):
        return f"PatternSearch({', '.join(self.patterns)})"

    def takes(self, encode=True):
        return {Rep.SAMPLES}

    def searcher(self, Fs):
        """The windows' search at a sample rate"""
        if Fs not in self._made:
            for p, _ in self.patterns.values():
                if p.rate is not None and Fs != 1.0 and abs(p.rate - Fs) > 1e-6*Fs:
                    raise ValueError(_s.the_pattern_is_at_samples_s(value=self, p_rate=p.rate, fs=Fs))
            guard = dict(self.guard)
            if "freq" in guard:
                guard["freq"] = guard["freq"]/Fs
            drift = (self.drift/Fs**2, None if self.drift_step is None else self.drift_step/Fs**2)
            self._made[Fs] = _Searcher(self.patterns, (self.freq[0]/Fs, self.freq[1]/Fs),
                                       None if self.step is None else self.step/Fs, drift, self.pfa, self.window,
                                       self.limit, guard)
        return self._made[Fs]

    def new_state(self, meta):
        return SimpleNamespace(buf=np.zeros(0, np.complex128), base=None, k=None, pending=[], done=[],
                               est={"windows": 0, "detections": 0})

    def __radd__(self, data):
        from ..base.data import DataBlock, expect
        if not isinstance(data, DataBlock):
            return NotImplemented
        expect(self, data, self.takes(), True)
        return self.split(data)

    def split(self, data):
        """The detections that this block completes (a list of Data)"""
        meta = data.meta
        st = meta.state_of(self)
        Fs = meta.Fs or 1.0
        s = self.searcher(Fs)
        if st.base is None:
            st.base, st.k = meta.pos, meta.pos//s.window
            st.first = meta.pos
        st.buf = np.concatenate((st.buf, np.asarray(data.data, dtype=np.complex128)))
        end = st.base + len(st.buf)
        out = []
        reach = s.candidates + s.span + s.margin # Past a window's start, what its search reads
        while True:
            a = st.k*s.window
            if end >= a + reach:
                self._window(st, s, a, end, Fs)
            elif data.flush and a + min(p.span for p, _ in self.patterns.values()) <= end:
                self._window(st, s, a, end, Fs)
            else:
                break
            st.k += 1
            out += self._emit(st, s, data, st.k*s.window, False)
        if data.flush:
            out += self._emit(st, s, data, None, True)
        lowest = min([st.k*s.window] + [int(h["start"]) for h in st.pending]) - s.margin - s.pad
        drop = min(max(lowest - st.base, 0), len(st.buf))
        st.buf, st.base = st.buf[drop:], st.base + drop
        meta.stream.est[self.name] = dict(st.est)
        return out

    def _cut(self, st, a, b):
        """Samples [a, b) of the stream, zeros where there are none"""
        out = np.zeros(b - a, np.complex128)
        lo, hi = max(a, st.base), min(b, st.base + len(st.buf))
        if hi > lo:
            out[lo - a:hi - a] = st.buf[lo - st.base:hi - st.base]
        return out

    def _window(self, st, s, a, end, Fs):
        stop = min(end, a + s.candidates + s.span + s.margin)
        seg = self._cut(st, a - s.margin, a + s.candidates + s.span + s.margin)
        seg[stop - a + s.margin:] = 0
        first = max(st.first - a, 0)
        st.est["windows"] += 1
        for h in s.scan(seg, first, s.candidates, stop - a):
            s.refine(seg, h)
            h["start"] += a
            self._merge(st, s, h)
        st.done = [h for h in st.done if h["start"] + h["ref"].guard_t > a]

    def _merge(self, st, s, h):
        """Keep h unless a detection near it is stronger; drop pending ones near it that are weaker"""
        r = h["ref"]
        for other in st.pending + st.done:
            if other["ref"] is not r:
                continue
            dt, df = abs(other["start"] - h["start"]), abs(other["freq"] - h["freq"])
            if s.period and other["window"] != st.k:
                if dt % s.period > r.near_t and s.period - dt % s.period > r.near_t or dt >= s.window//2:
                    continue
            near = dt <= r.near_t and df <= r.near_f
            side = dt < r.guard_t and df < r.guard_f
            weak, strong = sorted((other, h), key=_excess) # (in one unit: windows have levels of their own)
            if near or side and _excess(weak) < r.ratio*_excess(strong):
                if weak is h:
                    return
                if other in st.pending:
                    st.pending.remove(other)
        h["window"] = st.k
        st.pending.append(h)

    def _output(self, h):
        """(offset, length) pieces of a detection's block, with the tone shift of each"""
        p = h["ref"].pattern
        if self.data and p.data is not None and self.length is None:
            return p.data
        return [(0, int(self.length) if self.length is not None else p.length, 0.0)]

    def _emit(self, st, s, data, next_window, flush):
        out = []
        st.pending.sort(key=lambda h: (h["start"], h["freq"], h["ref"].name))
        end = st.base + len(st.buf)
        while st.pending:
            h = st.pending[0]
            pieces = self._output(h)
            stop = int(h["start"]) + max(a + n for a, n, _ in pieces) + s.pad + 1
            if not flush and (next_window < h["start"] + h["ref"].guard_t or end < stop):
                break
            st.pending.pop(0)
            st.done.append(h)
            block = self._block(st, s, data, h, pieces, end)
            if block is not None:
                st.est["detections"] += 1
                out.append(block)
        return out

    def _block(self, st, s, data, h, pieces, end):
        m = data.meta
        Fs = m.Fs or 1.0
        whole = int(np.floor(h["start"]))
        frac = h["start"] - whole
        top = max(a + n for a, n, _ in pieces)
        top = min(top, end - whole)
        if top <= pieces[0][0]:
            return None
        x = self._cut(st, whole - s.pad, whole + top + s.pad)
        if abs(frac) > 1e-3:
            x = ifft(fft(x)*np.exp(2j*np.pi*np.fft.fftfreq(len(x))*frac))
        parts = []
        for a, n, shift in pieces:
            n = min(n, top - a)
            if n <= 0:
                break
            t = a + np.arange(n)
            ph = h["freq"]*t + 0.5*h["drift"]*t*t + shift*np.arange(n)
            parts.append(x[s.pad + a:s.pad + a + n]*np.exp(-2j*np.pi*ph))
        y = np.concatenate(parts)
        if self.derotate:
            y = y*np.exp(-1j*h["phase"])
        if self.normalize:
            y = y/h["gain"]
        r = h["ref"]
        info = {"detection": r.name, "start": h["start"], "time": h["start"]/Fs, "freq": h["freq"]*Fs,
                "drift": h["drift"]*Fs*Fs, "metric": h["metric"], "threshold": r.threshold, "snr": h["snr"],
                "gain": h["gain"], **r.fields}
        stream = Stream(m.Fs)
        stream.t0 = m.stream.t0
        stream.pos = whole + pieces[0][0]
        from ..base.data import Data
        cf = m.cf + h["freq"]*Fs if m.cf else m.cf
        b = Data(y.astype(np.complex64), flush=True, Fs=m.Fs, sps=m.sps, cf=cf, stream=stream, delay=m.delay,
                 ctx={self.FIELDS: info})
        if self.rep == "symbols":
            b = _as_symbols(b)
        return b


def _excess(h):
    """A detection's correlation power over the noise, in the noise of all windows' units: its window's level times
    the power over it (a strong signal raises the level of the windows it fills, so their powers alone don't compare)"""
    return (h["power"] - 1)*float(h["noise"][0])

def _as_symbols(d):
    """The block as symbols: each sample a chip (rp.symbol.Keying's input)"""
    from ..base import dtype
    from ..base.data import Mod
    return Mod(d.data, Category.SYNC, dtype.SYMBOLS, dict(d.ctx), d.meta, Rep.SYMBOLS)


class SearchTx(BurstTx):
    """The transmit side of a PatternSearch (a profile's `search` step): each burst's data put in the pattern's frame
    (Pattern.frame), then placed on one stream as rp.sync.BurstTx places bursts (`at`, `freq`, gap_s, ramp_s, Fs)"""
    def __init__(self, pattern, Fs=None, gap_s=0.0, ramp_s=0.0):
        super().__init__(Fs, gap_s, ramp_s)
        self.pattern = pattern

    def __str__(self):
        return f"SearchTx({self.pattern.name})"

    def add(self, burst, at=None, freq=None):
        from ..base.data import Data
        m = burst.meta
        x = self.pattern.frame(np.asarray(burst.data))
        Fs = self.pattern.rate or m.Fs
        super().add(Data(x.astype(np.complex64), flush=True, Fs=Fs, sps=m.sps, cf=m.cf), at, freq)


def search(x, patterns, Fs=1.0, **kw):
    """The detections (PatternHit, by start) of `patterns` in the samples x (a whole capture): PatternSearch's, with its
    settings, without the signals"""
    from ..base.data import Data
    stage = PatternSearch(patterns, **kw)
    d = Data(np.asarray(x, dtype=np.complex64), flush=True, Fs=Fs)
    out = []
    for b in stage.split(d):
        info = dict(b.ctx[stage.FIELDS])
        name = info.pop("detection")
        known = {k: info.pop(k) for k in ("start", "time", "freq", "drift", "metric", "threshold", "snr", "gain")}
        out.append(PatternHit(name=name, fields=info, **known))
    return out
