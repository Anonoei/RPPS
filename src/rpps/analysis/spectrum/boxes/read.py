"""The finder's steps 4-6 (rpps.analysis.spectrum.boxes): a line raised from the floor; a signal comes up and holds
its sides

In a region the detector marked, a line is raised from the floor a step at a time (settings.read.STEP_K noise
deviations, at least settings.read.STEP_DB), and at each the runs over it are found. A run whose sides hold from one
step to the next (to settings.read.HOLD of its width) is one thing going on up; a run that comes up out of a wider
one, or out of the floor, is a new thing standing on it. A thing is what held its sides for a step or more (a hump's
move in at every step: it is none) and is not only what comes up out of it (settings.read.FILL of it or more: two
carriers side by side come up as one run and part at the notch; a carrier's top comes up out of it); what stands on a
pedestal leaves most of it. Its top is the middle of its own points over where its sides last held (not those of what
stands on it), its sides where it stands halfway up from where it came up (or drop_db under its top). Lines
(settings.read.LINE_BINS wide or less) are taken out first (a median over twice that). A box passes the detector at
its width and has an SNR of settings.read.MIN_SNR or more. One as narrow as a line, or whose power is one's (`_is_line`:
a tone, an unmodulated carrier, a spur), is marked a line (Signal.line): seen, not a signal to process (find puts it in
Survey.lines, not among the signals).

In a Finder each region's reading is kept from step to step: one whose span and level hold keeps its things, measured
again, and is read again when they move or once a window (see boxes).
"""
import copy
from dataclasses import dataclass, field

import numpy as np

from ....math.mask import runs
from ... import settings
from ....math.spectral import periodogram_dof
from .timing import _on
from .types import Signal

@dataclass
class Region:
    """A region as it was last read: bins a..b, its level [dB], its Signals, and the frame it is read again at"""
    a: int
    b: int
    level: float
    signals: list
    due: int

@dataclass
class Memory:
    """What the finder carries from step to step (find: a new one, used once)"""
    det: object = None                           # the _Detector of the frames held
    groups: dict = field(default_factory=dict)   # {(g, j): detection} of the complete groups of g frames, j from the start
    regions: list = field(default_factory=list)  # [Region]

DEBUG = None # a list: boxes() appends why it dropped each box (reason, lo, hi [Hz])

def _why(c, reason, a, b):
    if DEBUG is not None:
        DEBUG.append((reason, (a - c.nfft//2)*c.bin_hz, (b - c.nfft//2)*c.bin_hz))

def _read(y, step, drop_db=10.0):
    """The things in y (dB over the floor at points), the line raised `step` dB at a time: dicts lo, hi (sides,
    points), top, base (dB: where it came up), over (index of the thing it stands on, or None); what others stand on
    before them"""
    LB, HOLD = settings.read.LINE_BINS, settings.read.HOLD
    top_y = float(np.max(y)) if len(y) else 0.0
    # Every level at once: the line's heights, then each one's runs (wide ones only: a run as narrow as a line is
    # noise or a line, nothing to follow)
    Ls = []
    L = step
    while L < top_y:
        Ls.append(L)
        L += step
    if not Ls:
        return []
    over = y[None, :] > np.array(Ls)[:, None]
    d = np.diff(over.view(np.int8), axis=1, prepend=0, append=0)
    rs, cs = np.nonzero(d == 1)
    _, ce = np.nonzero(d == -1) # (row-major: the stops pair with the starts in order)
    wide = (ce - cs) > LB
    rs, cs, ce = rs[wide], cs[wide], ce[wide]
    cut = np.searchsorted(rs, np.arange(len(Ls) + 1))
    # The things, as columns (at most one a run): s0, s1 (the sides now), lo0, hi0 (the sides it came up at), base, at,
    # over (-1: the floor), held
    cap = len(cs)
    S0, S1, LO0, HI0, PAR, HELD = (np.empty(cap, np.int64) for _ in range(6))
    BASE, AT = np.empty(cap), np.empty(cap)
    n_th = 0
    ou = oe = ok = np.zeros(0, np.int64) # the open runs' starts, ends, and the thing each is
    for li, L in enumerate(Ls):
        a, b = cs[cut[li]:cut[li + 1]], ce[cut[li]:cut[li + 1]]
        n = len(a)
        if n == 0:
            ou = oe = ok = np.zeros(0, np.int64)
            continue
        # (the thing each run came up in, or out of: the open one holding it; the open runs are apart, in order)
        if len(ou):
            j = np.searchsorted(ou, a, side="right") - 1
            jj = np.maximum(j, 0)
            k = np.where((j >= 0) & (b <= oe[jj]), ok[jj], -1)
        else:
            k = np.full(n, -1)
        hold = np.zeros(n, bool)
        idx = np.flatnonzero(k >= 0)
        if len(idx):
            kk = k[idx]
            if len(idx) == 1 or (kk[1:] != kk[:-1]).all(): # (each thing holds one run at most: all at once)
                tol = np.maximum(2, HOLD*(S1[kk] - S0[kk]))
                h = (np.abs(a[idx] - S0[kk]) <= tol) & (np.abs(b[idx] - S1[kk]) <= tol)
                hold[idx] = h
                r, q = idx[h], kk[h]
                HELD[q] += 1
                S0[q], S1[q], AT[q] = a[r], b[r], L
            else:
                for r in idx: # (runs in one thing are taken in order: one that holds moves its sides)
                    q = k[r]
                    t = max(2, HOLD*(S1[q] - S0[q]))
                    if abs(a[r] - S0[q]) <= t and abs(b[r] - S1[q]) <= t:
                        hold[r] = True
                        HELD[q] += 1
                        S0[q], S1[q], AT[q] = a[r], b[r], L
        new = np.flatnonzero(~hold) # (new things, come up out of the thing k or the floor)
        ids = np.arange(n_th, n_th + len(new))
        S0[ids], S1[ids], LO0[ids], HI0[ids] = a[new], b[new], a[new], b[new]
        BASE[ids], AT[ids], PAR[ids], HELD[ids] = L - step, L, k[new], 0
        n_th += len(new)
        thing = k.copy()
        thing[new] = ids
        ou, oe, ok = a, b, thing
    # Which are things: held a step or more, and not only what comes up out of them. Only one that held, or one under
    # it, can be either: the rest (most of them, short runs of a rough top) are none and hold none
    cand = set(np.flatnonzero(HELD[:n_th] >= 1).tolist())
    for i in list(cand):
        q = int(PAR[i])
        while q >= 0 and q not in cand:
            cand.add(q)
            q = int(PAR[q])
    things = {i: dict(s0=int(S0[i]), s1=int(S1[i]), lo0=int(LO0[i]), hi0=int(HI0[i]), base=float(BASE[i]),
                      at=float(AT[i]), over=None if PAR[i] < 0 else int(PAR[i]), held=int(HELD[i])) for i in cand}
    kids_of = {i: [] for i in cand}
    for i in cand:
        if things[i]["over"] is not None and things[i]["held"] >= 1:
            kids_of[things[i]["over"]].append(i)
    keep = {}
    for i in sorted(cand, reverse=True): # (a thing's kids come up after it: judged first)
        t = things[i]
        kin = [j for j in kids_of[i] if keep[j] and things[j]["over"] == i]
        kids = [things[j] for j in kin]
        if kids and sum(u["hi0"] - u["lo0"] for u in kids) >= settings.read.FILL*(t["s1"] - t["s0"]):
            # (it is only what comes up out of it: things side by side, or its own top; they take its place)
            l, r = min(u["lo0"] for u in kids), max(u["hi0"] for u in kids)
            for jj in kin:
                u = things[jj]
                u["over"], u["base"] = t["over"], t["base"]
                if t["over"] is not None:
                    kids_of[t["over"]].append(jj)
                if u["lo0"] == l:
                    u["lo0"] = min(u["lo0"], t["lo0"])
                if u["hi0"] == r:
                    u["hi0"] = max(u["hi0"], t["hi0"])
            t["held"] = -1
        keep[i] = t["held"] >= 1
    final_kids = {i: [] for i in cand}
    for j in cand:
        if keep[j] and things[j]["over"] is not None:
            final_kids[things[j]["over"]].append(j)
    out, ids = [], {}
    for i in sorted(cand):
        t = things[i]
        if not keep[i]:
            continue
        over = t["over"]
        while over is not None and not keep[over]:
            over = things[over]["over"]
        # (its top: the middle of its own points over where its sides last held, not those of what stands on it)
        seg = y[t["lo0"]:t["hi0"]]
        own = seg > t["at"]
        for j in final_kids[i]:
            u = things[j]
            own[max(0, u["lo0"] - t["lo0"]):max(0, u["hi0"] - t["lo0"])] = False
        top = float(np.median(seg[own])) if own.any() else t["at"]
        thr = max(top - drop_db, 0.5*(top + t["base"]))
        pk = t["lo0"] + int(np.argmax(np.where(own, seg, -np.inf))) if own.any() else t["lo0"] + int(np.argmax(seg))
        lo, hi = _side(y, pk, t["lo0"] - 1, -1, thr), _side(y, pk, t["hi0"], 1, thr)
        ids[i] = len(out)
        out.append(dict(lo=lo, hi=hi, top=top, base=t["base"], over=over))
    for t in out:
        t["over"] = ids.get(t["over"]) if t["over"] is not None else None
    order = sorted(range(len(out)), key=lambda i: _depth(out, i)) # (what others stand on first)
    re = {old: new for new, old in enumerate(order)}
    out = [out[i] for i in order]
    for t in out:
        t["over"] = re[t["over"]] if t["over"] is not None else None
    return out

def _depth(things, i):
    d = 0
    while things[i]["over"] is not None:
        i, d = things[i]["over"], d + 1
    return d

def _side(y, pk, stop, step, thr):
    """Where y first rises over thr coming in from `stop` (exclusive) toward the peak pk (fractional)"""
    seg = y[pk:stop][::-1] if step > 0 else y[stop + 1:pk + 1]
    if not len(seg):
        return float(pk)
    k = int(np.argmax(seg > thr)) if (seg > thr).any() else len(seg) - 1
    far = stop - 1 if step > 0 else stop + 1
    i = far - step*k # (the first point over it)
    j = i + step     # (the one before, under it)
    if 0 <= j < len(y) and y[i] > y[j]:
        return i + step*float(np.clip((y[i] - thr)/(y[i] - y[j]), 0, 1))
    return float(i)

def boxes(c, occ, memory, frame=0, refresh=None, min_snr=None):
    """find's steps 4-6 by levels: the Signals of spectrum c (frames._Spectrum), the detector's marks occ.
    memory: each region's reading is kept there. With `refresh` (a Finder's, in frames; `frame`: how many the stream has
    made), a region whose span and level hold (_same) keeps its things, measured again (_remeasure), and is read again
    when they move or `refresh` frames on, the regions' turns spread over it; None: every region is read"""
    if min_snr is None:
        min_snr = settings.read.MIN_SNR
    s0, s1 = runs(occ)
    # (a run as narrow as a line, or whose power is one's: a line, marked, not read)
    lb = settings.read.LINE_BINS
    lines = [(a, b) for a, b in zip(s0.tolist(), s1.tolist()) if b - a < lb or (b - a <= 2*lb and _is_line(c.Z[a:b]))]
    taken = {a for a, _ in lines}
    keep = ((s1 - s0) >= max(c.min_bins, lb)) & ~np.isin(s0, list(taken))
    s0, s1 = s0[keep], s1[keep]
    if len(s0) > 1: # (spans a gap of under a quarter of the narrower apart: one region)
        gap = s0[1:] - s1[:-1]
        narrow = np.minimum(s1[:-1] - s0[:-1], s1[1:] - s0[1:])
        new = np.concatenate(([True], gap > np.maximum(4, narrow//4)))
        s0, s1 = s0[new], s1[np.concatenate((new[1:], [True]))]
    out, kept = [], []
    for j, (a, b) in enumerate(zip(s0, s1)):
        a, b = int(a), int(b)
        lvl = 10*np.log10(max(float(c.Z[a:b].mean()), 1e-30))
        rec = _same(memory.regions, a, b, lvl)
        if rec is not None and refresh is not None and frame < rec.due: # (as it was: its things measured again)
            sigs = _remeasure(c, rec.signals)
            wait = rec.due - frame
        else:
            mg = int(np.clip((b - a)//4, 4, 2048))
            r0 = max(c.cut[0], a - mg, (int(s1[j - 1]) + a)//2 if j > 0 else 0)
            r1 = min(c.cut[1], b + mg, (b + int(s0[j + 1]))//2 if j + 1 < len(s0) else c.nfft)
            sigs = _region(c, a, b, r0, r1, min_snr)
            # (read again a window on; a region's first time a fraction of one, set by where it is, so the turns
            # spread over the window)
            wait = refresh or 0
            if rec is None and refresh:
                wait = refresh//2 + (a*7919) % max(1, refresh//2)
        kept.append(Region(a, b, lvl, sigs, frame + wait))
        out += _copies(sigs)
    memory.regions = kept
    for a, b in lines:
        g = _box(c, a, b, 1.0, None, min_snr, line=True)
        if g is not None:
            out.append(g)
    return out

def _same(regions, a, b, lvl):
    """The region of the last step that a..b (level lvl dB) is still: its bins to 2% of its width, its level to
    settings.read.TRACK_DB; None"""
    tol = max(2, int(0.02*(b - a)))
    for r in regions:
        if abs(a - r.a) <= tol and abs(b - r.b) <= tol and abs(lvl - r.level) <= settings.read.TRACK_DB:
            return r
    return None

def _remeasure(c, sigs):
    """Copies of a region's Signals measured again on this step's spectrum (a Finder's region that has not moved): SNR
    (as read, moved by the change of the power over the floor across its reach, Signal._range), power, and the bursts
    of one that had them (at the frames' resolution: the finer times come with a reading)"""
    out = _copies(sigs)
    for g in out:
        if g is None:
            continue
        x0, x1, i0, i1, loc = g._range
        excess = float(np.sum(c.Z[x0:x1]/loc - 1.0))
        if excess > 0 and g._excess > 0:
            g.snr = float(g._snr0 + 10*np.log10(excess/g._excess))
        g.power = float(10*np.log10(c.A[i0:i1].sum()*c.bin_hz + 1e-30))
        g.t0, g.t1 = 0.0, c.T
        if g.bursts:
            on, g.bursts, g.duty = _on(c, i0, i1, loc, fine=False)
            if g.bursts:
                g.t0, g.t1 = g.bursts[0][0], g.bursts[-1][1]
    return out

def _copies(sigs):
    """Copies of Signals (None stays None), each one's `over` pointing at the copy of the one it stood on"""
    new = {id(s): copy.copy(s) for s in sigs if s is not None}
    for s in new.values():
        if s.over is not None:
            s.over = new.get(id(s.over), s.over)
    return [None if s is None else new[id(s)] for s in sigs]

def _region(c, a, b, r0, r1, min_snr):
    """The Signals of one region (the detector's span a..b, read over r0..r1)"""
    if r1 - r0 < settings.read.LINE_BINS:
        return []
    on, bursts, duty = _on(c, a, b, 1.0)
    Mon = int(on.sum()) if on is not None else c.M
    spec = c.Pw[on, r0:r1].mean(axis=0, dtype=np.float64) if on is not None else c.Z[r0:r1]
    # (a line is no thing to read: a median over 2 settings.read.LINE_BINS + 1 points takes out what is
    # settings.read.LINE_BINS wide or less, and
    # the noise with it, keeping the edges of what is wider)
    h = settings.read.LINE_BINS
    pad = np.concatenate((np.full(h, spec[0]), spec, np.full(h, spec[-1])))
    ys = np.median(np.lib.stride_tricks.sliding_window_view(pad, 2*h + 1), axis=1)
    y = 10*np.log10(np.maximum(ys, 1e-30))
    # (a point's deviation: the median of 2 settings.read.LINE_BINS + 1 is 1.15 times a mean of as many, measured on
    # noise)
    sd1 = 1.15*4.343/np.sqrt(periodogram_dof(c.nfft, c.hop, Mon, 2*settings.read.LINE_BINS + 1))
    step = max(settings.read.STEP_DB, settings.read.STEP_K*sd1)
    things = _read(y, step, c.drop_db)
    sigs = []
    for t in things:
        e0, e1 = r0 + t["lo"], r0 + t["hi"]
        narrow = e1 - e0 < settings.read.LINE_BINS
        if not narrow and e1 - e0 < c.min_bins:
            _why(c, "narrow", e0, e1)
            sigs.append(None)
            continue
        over = sigs[t["over"]] if t["over"] is not None else None
        local = 10**(things[t["over"]]["top"]/10) if over is not None else 1.0 # (what it stands on)
        sigs.append(_box(c, e0, e1, local, None if over is not None and over.line else over, min_snr,
                         line=True if narrow else None))
    return [s for s in sigs if s is not None]

def _box(c, e0, e1, local, over, min_snr, line=None):
    """The Signal of bins e0..e1 of spectrum c over `local` (what it stands on, `over`; 1: the floor), or None when the
    detector at its width does not pass it or its SNR is under min_snr. line: True, it is a line; None: one when its
    power is a line's (_is_line). A line is marked (Signal.line), not a signal: it holds nothing to process, and what it
    stands on does not hold it"""
    b0 = int(np.clip(np.floor(e0 + 0.5), 0, c.nfft - 1))
    b1 = int(np.clip(np.ceil(e1 + 0.5), b0 + 1, c.nfft))
    on_k, bursts_k, duty_k = _on(c, b0, b1, local)
    sel = on_k if on_k is not None else slice(None)
    bp = c.band(b0, b1)[sel]
    m = max(1, int(bp.sum()**2/max(np.sum(bp**2), 1e-30)))
    z = (c.Pw[on_k, b0:b1].mean(axis=0) if on_k is not None else c.Z[b0:b1])/local
    hi_t, _ = c.det.thresholds(_down(len(z)), _down(m))
    if float(np.mean(z)) <= hi_t:
        _why(c, "detector", e0, e1)
        return None
    if line is None:
        line = e1 - e0 <= 2*settings.read.LINE_BINS and _is_line(z)
    snr = 10*np.log10(max(float(np.mean(z)) - 1.0, 1e-30))
    if snr < min_snr:
        _why(c, f"snr {snr:.1f} dB", e0, e1)
        return None
    lo, hi = (e0 - c.nfft//2)*c.bin_hz, (e1 - c.nfft//2)*c.bin_hz
    band = c.A[b0:b1]
    a_use, b_use = c.cut
    d = int(np.clip((b1 - b0)//32, 1, 8))
    sg = Signal(0.5*(lo + hi), hi - lo, float(np.median(10*np.log10(c.floor[b0:b1]))) + 10*np.log10(local),
                float(10*np.log10(max(float(z.max()), 1e-30))), float(snr), lo=lo, hi=hi,
                power=float(10*np.log10(band.sum()*c.bin_hz + 1e-30)),
                peak_freq=float(c.freq[b0 + int(np.argmax(band))]), duty=duty_k, resolved=(e1 - e0) >= c.min_across,
                Fs=c.Fs, cf=c.cf, bin_hz=c.bin_hz, clipped=e0 <= a_use + d + 1 or e1 >= b_use - d - 1)
    sg.line = bool(line)
    sg.bursts = bursts_k
    sg.over = over
    if over is not None and not sg.line:
        over.holds = (over.holds or 0) + 1
    sg.holds = 0
    sg.t0, sg.t1 = (bursts_k[0][0], bursts_k[-1][1]) if bursts_k else (0.0, c.T)
    sg.score = float(np.max(c.score[b0:b1]))
    sg._range = (b0, b1, b0, b1, local)
    sg._snr0, sg._excess = sg.snr, float(np.sum(c.Z[b0:b1]/local - 1.0)) # (_remeasure's start)
    return sg

def _is_line(z):
    """Whether a narrow box's power over what it stands on (z, over it) is a line's: all but a little of it in
    settings.read.LINE_BINS adjacent bins. A tone between two bins leaks into a shape wider than that"""
    x = np.maximum(z - 1.0, 0.0)
    n = settings.read.LINE_BINS
    if len(x) <= n:
        return True
    held = np.convolve(x, np.ones(n), "valid").max()
    return bool(held >= settings.read.LINE_HELD*x.sum())

def _down(k):
    """k rounded down to a grid 2^(1/8) apart (exact under 16)"""
    k = int(k)
    if k < 16:
        return max(k, 1)
    return int(2**(np.floor(8*np.log2(k))/8))
