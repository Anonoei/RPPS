"""Signals in a capture: centre, width, SNR and when they are on, with a false-alarm rate you set

    from rpps.analysis.survey import find, Finder
    sv = find(x, Fs, cf=cf)                          # a Survey of Signal (the same types as rp.analysis.survey)
    for s in sv: s.lo, s.hi, s.snr, s.t0, s.t1, s.bursts

How it works, each step a known detector:

1. One spectrogram: Hann frames, |FFT|^2 (P[t, f]; every later step reads only this).
2. The noise floor as a function of frequency (the receiver's passband: tilt, ripple, roll-off), so the spectrum can be
   whitened: Z = P / floor. The band is cut into blocks, each the mean of its noise bins (FCME: bins clearly in signals
   are cut out and the floor fitted again), a block with too little noise left interpolated from its neighbours. The
   floor shows between carriers side by side in their notches: a block whose notches (its least 4-bin means) sit well
   under its fit is held to them. The first guess is a line through the blocks' low percentiles, fitted again without
   the blocks over it (a plateau even half the band wide stays out); the receiver's roll-off at the edges is left out.
3. Detection at a false-alarm rate: under noise the mean of k bins over m frames of Z is Gamma distributed with known
   degrees of freedom (the window's correlation between bins and between overlapping frames counted), so a threshold for
   `pfa` comes from its quantile (Wilson-Hilferty). Widths k = 1, 2, 4... bins are each tested, on means over k bins at
   a stride of k/2 (a GLRT over an unknown width: a weak wide signal is found at a coarse scale, a narrow one at a fine
   one), on the mean over all frames and on the most of each group of frames (bursts, which the average dilutes; a
   max-hold of single frames loses weak steady signals). The test count is split over scales and groups (Bonferroni) and
   the floor's own error, measured on the noise bins, widens each threshold. A high threshold seeds a detection and a
   low one grows it (hysteresis, LAD's double threshold); what a width finds is excised before the next (CLEAN).
4. When it is on: each span's band power frame by frame, gated by the same two thresholds (bursts timed on frames 32
   bins of the span wide); a bursty span is measured on the frames it is on.
5. The signals, read by level (read.py): in each region the detector marked, a line is lowered from the top a step
   of a few noise deviations at a time. A peak that holds its sides as the line comes down is a signal; where it meets
   a neighbour or widens onto something under it, it is done, and what it stands on goes on (`over`; the wider `holds`
   it: a pedestal, or a carrier under a narrower signal); a hump's sides never hold, and a peak standing well over
   where it meets another is a thing, held or not. Carriers side by side are only themselves, not a row. Pieces side
   by side that mirror each other (a spread signal split at its spectrum's nulls: 802.11b, 802.15.4) are one signal.
   Lines (a few bins wide: tones, spurs) are taken out first: no signal.
   Pieces of one burst (an FSK burst's tones and what is between them) switch together and are joined (join.py).
6. Each signal's edges: where it falls `drop_db` under its top, or halfway to where it came up (the floor, a notch, a
   pedestal) when that is less; it passes the detector at its own width and has an SNR of `settings.read.MIN_SNR` or more
   (what can't be processed is no signal; one clipped by an end of the spectrum, with a long slope for its one side, is
   a hump, not a carrier). A Finder keeps each region's reading while it holds (measured again each step).

Effort (rp.set_effort): fast skips frame overlap and tests bursts only in groups of 8 frames; balanced and max overlap
frames by half and test groups of 2 and 8. Every level tests widths up to a quarter of the band: capped
lower, a wide weak signal or a hump is found as fragments, each passing on its own.
"""
from dataclasses import dataclass

import numpy as np

from ... import _effort
from .. import settings
from .detect import _Detector
from .floor import fit_floor
from .join import join_keyed, join_tones
from ...math.spectral import spectrogram
from .frames import _Spectrum, _close, _nfft_for
from .read import Memory, boxes
from .types import Burst, Signal, Survey

_SETTINGS = {
    "fast": dict(overlap=0.0, max_scale=1/4, groups=(8,)),
    "balanced": dict(overlap=0.5, max_scale=1/4, groups=(2, 8)),
    "max": dict(overlap=0.5, max_scale=1/4, groups=(2, 8)),
}

def find(x, Fs: float = 1.0, cf=0.0, nfft=None, pfa=1e-3, edge=0.005, drop_db=10.0, min_bins=1, min_across=8,
         blocks=64, sys_db=None):
    """Signals in a capture (see the module): a Survey of Signal sorted by frequency, each with t0/t1 (when it is on,
    [s from the start]), bursts ([(t0, t1)], None when continuous or too weak a frame to tell; one with bursts is a
    Burst), score (dB over the threshold that found it) and over (the box it stands on, or None)

    pfa: expected false boxes in a capture of pure noise (spread over every width and group tested)
    nfft: FFT size [N/16, 64 to 65536]
    edge: fraction of the band at each end not looked at [0.5%: the receiver's roll-off is found from the spectrum, and
        carriers can run to within 1% of the band's edge]
    drop_db: a carrier's edges are this far under its top [dB] (or halfway to the floor or valley beside it)
    min_bins: narrowest signal; min_across: bins across under which its edges aren't trusted (Signal.resolved False)
    blocks: blocks the floor is fitted in (at least 8 bins each); sys_db: the floor's own error [measured]
    For a stream (a display), Finder: the same, block by block.
    """
    st = _SETTINGS[_effort.level()]
    x = np.asarray(x)
    nfft = _nfft_for(len(x)) if nfft is None else int(nfft)
    P, hop = spectrogram(x, Fs, nfft, st["overlap"])
    fit = fit_floor(P, hop, edge, blocks, sys_db)
    return _find_frames(P, hop, x, Fs, cf, fit, pfa, edge, drop_db, min_bins, min_across)

@dataclass
class _Held:
    """What a Finder has of the frames P it holds, kept as the stream goes: their mean and the frames over the floor;
    the stream's frame count, and the first held's number in it. refresh: read.boxes'"""
    A: np.ndarray
    Pw: np.ndarray
    frame: int
    frame0: int
    refresh: int

def _find_frames(P, hop, x, Fs, cf, fit, pfa, edge, drop_db, min_bins, min_across, held=None, memory=None):
    """find's steps 3-6 on a spectrogram P[t, f] (frames at hop) of the samples x (None: bursts timed by the frames),
    with the floor `fit`. held, memory: a Finder's (_Held, read.Memory); None: P is a whole capture"""
    st = _SETTINGS[_effort.level()]
    M, nfft = P.shape
    memory = Memory() if memory is None else memory
    if held is None:
        A, Pw = P.mean(axis=0, dtype=np.float64), P/fit.floor[None, :].astype(np.float32)
        frame = frame0 = 0
        refresh = None
    else:
        A, Pw = held.A, held.Pw
        frame, frame0, refresh = held.frame, held.frame0, held.refresh
    groups = [g for g in st["groups"] if g <= M//2]
    det = memory.det
    if det is None or det.M != M:
        kmax = max(1, int(st["max_scale"]*nfft))
        det = memory.det = _Detector(nfft, hop, M, pfa, kmax, sum(M//g for g in groups))
        det.sys = fit.sys
        memory.groups = {}
    Z = A/fit.floor

    # Step 3: occupied bins, on the mean and on each group of frames
    occ, score, _ = det.detect(Z, M)
    for g in groups:
        # A capture and a stream differ here on purpose: a capture's groups are tested together (each width over every
        # group, then excised from all), a stream's one at a time as each completes. The same form for both changes a
        # capture's boxes and costs time, for no gain on the labelled captures or tools/bench_finder.py
        if held is None:
            o, sg, _ = det.detect(Pw[:M//g*g].reshape(M//g, g, nfft).mean(axis=1), g)
        else:
            o, sg = _stream_groups(det, Pw, g, frame0, memory)
        occ |= o
        np.maximum(score, sg, out=score)
    occ = _close(occ)
    cut = int(np.ceil(max(edge, 0.0)*nfft))
    occ[:cut] = occ[nfft - cut:] = False

    c = _Spectrum(x=x, Z=Z, A=A, Pw=Pw, floor=fit.floor, det=det, score=score, nfft=nfft, hop=hop, M=M, Fs=Fs,
                  cf=cf, cut=(fit.a, fit.b), drop_db=drop_db, min_bins=min_bins, min_across=min_across)
    out = boxes(c, occ, memory, frame, refresh) # (steps 4-6: read.py)
    t_start = frame0*hop/Fs # (the oldest frame's start)
    if t_start:
        for s_ in out:
            s_.t0, s_.t1 = s_.t0 + t_start, s_.t1 + t_start
            if s_.bursts:
                s_.bursts = [(u + t_start, v + t_start) for u, v in s_.bursts]
    lines = sorted((s_ for s_ in out if s_.line), key=lambda s_: s_.mid) # (seen, not signals: Survey.lines)
    out = join_tones(c, join_keyed([s_ for s_ in out if not s_.line]))
    # (a box half inside another, not standing on it: a skirt measured from a span of its own)
    if len(out) > 1:
        lo, hi = np.array([s.lo for s in out]), np.array([s.hi for s in out])
        w, holds = np.array([s.width for s in out]), np.array([bool(s.holds) for s in out])
        half = (np.minimum(hi[:, None], hi[None, :]) - np.maximum(lo[:, None], lo[None, :]) >= 0.5*w[:, None]) & \
            (w[None, :] > w[:, None]) & ~holds[None, :]
        out = [s for s, h in zip(out, half.any(axis=1)) if s.over is not None or not h]
    for s in out: # (a signal on part of the time is a Burst; one kept from a step before may be on all of it now)
        s.__class__ = Burst if s.bursts else Signal
    out.sort(key=lambda s: s.mid)
    for i, s in enumerate(out):
        s.id = i
    sv = Survey(out, Fs, cf, nfft, M, c.freq, 10*np.log10(A + 1e-30),
                float(np.median(10*np.log10(fit.floor[fit.a:fit.b]))))
    sv.floor_db = 10*np.log10(fit.floor)
    sv.lines = lines
    return sv

def _stream_groups(det, Pw, g, frame0, memory):
    """(marked, score) over the complete groups of g frames at fixed places in the stream that are held, each detected
    once; the detections of groups gone are forgotten"""
    M, nfft = Pw.shape
    occ, score = np.zeros(nfft, bool), np.full(nfft, -np.inf, np.float32)
    held = range(-(-frame0//g), (frame0 + M)//g)
    new = [j for j in held if (g, j) not in memory.groups]
    if new: # (they come one after another: their means taken together)
        a = new[0]*g - frame0
        means = Pw[a:a + len(new)*g].reshape(len(new), g, nfft).mean(axis=1)
        for j, Z in zip(new, means):
            memory.groups[(g, j)] = det.detect(Z, g)[:2]
    for j in held:
        r = memory.groups[(g, j)]
        occ |= r[0]
        np.maximum(score, r[1], out=score)
    memory.groups = {key: v for key, v in memory.groups.items() if key[1]*key[0] + key[0] > frame0}
    return occ, score

class _Tail:
    """The newest `n` rows of a stream of rows (frames, or samples), contiguous and in order, without copying all of
    them at each push: a buffer of twice that, its rows moved back to the start when it fills"""

    def __init__(self, n, shape=(), dtype=np.float32):
        self.n = int(n)
        self.buf = np.zeros((2*self.n,) + tuple(shape), dtype)
        self.i0 = self.i1 = 0

    def __len__(self):
        return self.i1 - self.i0

    @property
    def view(self):
        return self.buf[self.i0:self.i1]

    def push(self, rows):
        rows = rows[-self.n:]
        k = len(rows)
        if self.i1 + k > len(self.buf): # (full: what is kept moved to the start)
            keep = min(len(self), self.n - k)
            self.buf[:keep] = self.buf[self.i1 - keep:self.i1]
            self.i0, self.i1 = 0, keep
        self.buf[self.i1:self.i1 + k] = rows
        self.i1 += k
        self.i0 = max(self.i0, self.i1 - self.n)

    def drop(self, k):
        """Forget the oldest k rows"""
        self.i0 = min(self.i1, self.i0 + int(k))

class Finder:
    """Signals in a stream, block by block (a live display): find over the last `frames` frames, the floor refitted every
    `refit` frames [4 x frames: the receiver's passband changes slowly], ids kept from block to block (Survey.match)

        f = Finder(Fs, nfft=4096, cf=cf, frames=frames_in_a_second)
        for blk in source(65536):
            sv = f.step(blk.data)       # a Survey (None before a first frame); times [s] from the stream's start

    For a display, hold about a second of frames: what is shown then changes little from step to step, and a box
    follows a change within about that. A step costs the FFTs of its new frames, a detection on the mean (a running
    sum) and on each new group of frames (one complete is detected once), and the boxes: each region keeps its reading
    while its span and level hold, its boxes measured again, and is read again when they move or once a window
    (read.boxes; track=False: every step). Bursts are timed by the frames (find times them
    finer). Frames are cut at fixed places in the stream and the floor refitted at fixed frame counts, so without
    tracking what it holds after a stretch of samples doesn't depend on how the stretch came in blocks. overlap: of
    the frames [the effort level's when made]; the rest (pfa, edge, drop_db, ...) as find's.

    hold [s]: how long a signal not found again stays in the Survey, marked stale (Signal.stale, as last seen;
    Signal.seen when it was last found): -1 for good [the default: a display keeps what it has seen], 0 not at all. A
    stale signal found again has its id back (Survey.match)"""

    def __init__(self, Fs, nfft=4096, cf=0.0, frames=32, refit=None, overlap=None, track=True, hold=-1.0, **kw):
        self.Fs, self.nfft, self.cf = float(Fs), int(nfft), cf
        self.frames = int(frames)
        self.refit = max(1, int(4*self.frames if refit is None else refit))
        self.track = track
        ov = _SETTINGS[_effort.level()]["overlap"] if overlap is None else overlap
        self.hop = max(1, int(self.nfft*(1 - ov)))
        self.kw = dict(pfa=1e-3, edge=0.005, drop_db=10.0, min_bins=1, min_across=8)
        self.kw.update({k: v for k, v in kw.items() if k in self.kw})
        self.blocks, self.sys_db = kw.get("blocks", 64), kw.get("sys_db")
        self.hold = float(hold)
        self.reset()

    def reset(self):
        """Forget the stream: the next step starts a new one"""
        self._raw = np.zeros(0, np.complex64) # samples from the next frame's start on
        self._P = _Tail(self.frames, (self.nfft,))
        self._Pw = _Tail(self.frames, (self.nfft,)) # the held frames over the floor
        self._sum = np.zeros(self.nfft)       # their sum (the mean spectrum, running)
        self._n = 0                           # frames made so far
        self._fit = None
        self._fit_held = 0                    # frames held at the floor's last fit
        self._memory = Memory()
        self._low = -1, None                  # `band_rise`'s, and the frame count it is of
        self.survey = None

    def _refit_now(self):
        P = self._P.view
        self._fit = fit_floor(P, self.hop, self.kw["edge"], self.blocks, self.sys_db)
        self._fit_held = len(P)
        self._Pw = _Tail(self.frames, (self.nfft,))
        self._Pw.push(P/self._fit.floor[None, :].astype(np.float32))
        self._sum = P.sum(axis=0, dtype=np.float64) # (exact again: no drift from the running sum)
        self._memory = Memory(regions=self._memory.regions) # (the regions' readings carry over)

    def _add(self, P):
        """Hold these frames (the newest `frames`), refitting the floor at each multiple of `refit` frames made, and
        until enough frames are held"""
        while len(P):
            to = self.refit - self._n % self.refit # frames to the next refit
            take, P = P[:to], P[to:]
            if len(take) >= self.frames:
                self._sum = take[-self.frames:].sum(axis=0, dtype=np.float64)
            else:
                drop = max(0, len(self._P) + len(take) - self.frames)
                self._sum += take.sum(axis=0, dtype=np.float64) - self._P.view[:drop].sum(axis=0, dtype=np.float64)
            self._P.push(take)
            if self._fit is not None:
                self._Pw.push(take/self._fit.floor[None, :].astype(np.float32))
            self._n += len(take)
            held = len(self._P)
            if self._n % self.refit == 0 or self._fit is None or \
                    (held < self.frames and held >= 2*self._fit_held) or (held == self.frames > self._fit_held):
                if held >= 2:
                    self._refit_now()

    def gap(self):
        """Samples were left out here: the next ones start a new frame"""
        self._raw = np.zeros(0, np.complex64)

    def refloor(self):
        """The level of what is received changed (the radio's gain): the frames held and the floor go, what was found
        stays, with its ids"""
        survey, n = self.survey, self._n
        self.reset()
        self.survey, self._n = survey, n

    def need(self):
        """The newest samples that make all the frames held: what a step needs of a longer stretch"""
        return (self.frames - 1)*self.hop + self.nfft

    def level(self, offset, width):
        """The band's mean over the floor [dB] in the frames now held, offset +- width/2 [Hz from the centre]; None
        before the floor is fitted"""
        if self._fit is None or not len(self._P):
            return None
        df = self.Fs/self.nfft
        lo = min(max(int(np.ceil((offset - width/2)/df)) + self.nfft//2, 0), self.nfft - 1)
        hi = max(min(int(np.floor((offset + width/2)/df)) + self.nfft//2 + 1, self.nfft), lo + 1)
        mean = self._sum[lo:hi]/len(self._P)/self._fit.floor[lo:hi]
        return float(10*np.log10(max(float(np.mean(mean)), 1e-12)))

    def band_rise(self, bursts):
        """How far the whole band stood over its floor while on [(t0, t1)] (as a Signal's bursts): the power over the
        usual (linear, 0: no higher) of the quietest `settings.read.BAND`th of the bins, so that it is a rise only where
        nearly every bin rose"""
        if not len(self._Pw):
            return 0.0
        if self._low[0] != self._n: # (once a step: every box asks)
            low = np.quantile(self._Pw.view, settings.read.BAND, axis=1)
            self._low = self._n, low/np.median(low)
        low = self._low[1]
        first, per = self._n - len(low), self.Fs/self.hop # (the held frames' first, and frames a second)
        on = np.zeros(len(low), bool)
        for t0, t1 in bursts:
            on[max(int(t0*per) - first, 0):max(int(np.ceil(t1*per)) - first, 0)] = True
        return float(np.mean(low[on])) - 1.0 if on.any() else 0.0

    @property
    def made(self):
        """Frames made of the stream so far"""
        return self._n

    def spectrum(self, bins=None, last=None):
        """-> (mean, peak) power [dB] of the frames now held, from -Fs/2 up; None before a frame. bins: reduced to as
        many (when fewer than nfft), each the strongest of those it covers. last: of the newest so many frames only"""
        if not len(self._P):
            return None
        P = self._P.view if last is None else self._P.view[-max(1, last):]
        both = (P.mean(axis=0), P.max(axis=0))
        if bins is not None and bins < self.nfft:
            at = np.arange(bins)*self.nfft//bins
            both = tuple(np.maximum.reduceat(v, at) for v in both)
        return tuple(10*np.log10(v + 1e-20) for v in both)

    def step(self, block):
        """Take a block of samples; the Survey of the frames now held (None while there are fewer than 2)"""
        x = np.asarray(block, np.complex64)
        raw = np.concatenate((self._raw, x))
        if len(raw) >= self.nfft:
            P, _ = spectrogram(raw, self.Fs, self.nfft, 1 - self.hop/self.nfft)
            self._add(P)
            raw = raw[len(P)*self.hop:]
        self._raw = raw
        if len(self._P) < 2 or self._fit is None:
            return None
        M = len(self._P)
        held = _Held(self._sum/M, self._Pw.view, self._n, self._n - M, self.frames if self.track else None)
        sv = _find_frames(self._P.view, self.hop, None, self.Fs, self.cf, self._fit, held=held, memory=self._memory,
                          **self.kw)
        now = self._n*self.hop/self.Fs # (the end of the newest frame [s from the stream's start])
        for g in sv:
            g.stale, g.seen = False, now
        if self.survey is not None:
            sv.match(self.survey)
            if self.hold != 0: # (what was not found again: kept, stale, for its hold)
                found = {g.id for g in sv}
                kept = [g for g in self.survey if g.id not in found and (self.hold < 0 or now - g.seen <= self.hold)]
                for g in kept:
                    g.stale = True
                sv.extend(kept)
                sv.sort(key=lambda g: g.mid)
        self.survey = sv
        return sv
