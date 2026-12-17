"""The finder's steps 4-6 (rpps.analysis.survey): a line lowered from the top; a signal is what holds its sides
as the line comes down

In a region the detector marked, a line is lowered from its top to the floor a step at a time (settings.read.STEP_K
noise deviations, at least settings.read.STEP_DB; the levels are multiples of the step over the floor, whatever the
top). At each level the runs over it are matched to the runs of the level above (those nest in them): a run with none
in it is a new peak; one whose single thing's sides hold (to settings.read.HOLD of its width, wider than
settings.read.LINE_BINS) is that thing, a step more held; otherwise each thing in it that has held is done there (it
merges with a neighbor, or widens onto what it stands on: that level is its base) and a new thing starts on the run
under them. What never held is absorbed (a rough top's bumps, a speck of noise beside a carrier). A thing is what held
a step or more (a hump's sides move at every step: it is none), and not only what stands on it (settings.read.FILL of
it or more: carriers side by side, a carrier's skirt; they take its base and outer sides). A peak standing
settings.read.PROMINENT steps over where it meets another, or the floor, is a thing without having held (a rounded lobe
beside a null). Things side by side that mirror each other, each outer piece lopsided (a long slope outside, a sharp null
inside), are one spread signal split at its spectrum's nulls: 802.11b, 802.15.4 (`_spread`, settings.read.EDGE_DB,
LOPSIDED, LONG, MIRROR). Each thing is then cut at its valleys (`_cut`: a line, the mean of the spectrum eroded over a half-width and over four
times it, keeps each carrier's core and drops the notches between them as valleys; read at every scale of
settings.read.CUT_NEAR_HZ, a valley whose prominence, how far the lower of its two surrounding peaks stands over it, is
settings.read.CUT_K noise deviations of the spectrum smoothed at that scale cuts it), before the spread signals are joined
again. A thing at an end of the spectrum has one side to show: if it falls over settings.read.CLIP of
its width or more it is a hump (a filter's skirt, a band edge's ripple), not a carrier clipped. Carriers on a row show apart
from the top down, each before the row they stand on. Its top is the middle of its own points over where it first held
(not those of what stands on it), its sides where it stands halfway up from its base (or drop_db under its top). Lines
(settings.read.LINE_BINS wide or less) are taken out first (a median over twice that). A box passes the detector at
its width and has an SNR of settings.read.MIN_SNR or more. One as narrow as a line, or whose power is one's (`_is_line`:
a tone, an unmodulated carrier, a spur), is marked a line (Signal.line): seen, not a signal to process (find puts it in
Survey.lines, not among the signals). The tones of a weak FSK signal, apart over a floor their skirts raise, are joined after (`join.join_tones`).

A bursty region is read on its on-frames, its cuts sized by one burst's of them (frames over bursts): what repeats in
each burst (a packet sent again, a preamble) repeats its spectrum's ripple, which more bursts do not lower; a Bluetooth
advertisement was cut into nine. Its step goes from one burst's frames to all of them as the odd bursts' spectrum
differs from the even bursts' (`_step_frames`): bursts that carry different data average their ripple away, and a weak
carrier shows on the finer step. One with nothing found so is read again with the step of all its frames (a weak one).

In a Finder each region's reading is kept from step to step: one whose span and level hold keeps its things, measured
again, and is read again when they move or once a window (see boxes).
"""
import copy
from dataclasses import dataclass, field

import numpy as np

from ...math.mask import runs
from ...math.spectral import periodogram_dof
from .. import settings
from .frames import _run_min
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

def _median(x):
    """The median of each row of x (np.median's, without its NaN checks and copies: a partition at the middle)"""
    n = x.shape[1]
    k = n//2
    if n % 2:
        return np.partition(x, k, axis=1)[:, k]
    p = np.partition(x, [k - 1, k], axis=1)
    return 0.5*(p[:, k - 1] + p[:, k])

def _runs(y, L):
    """The runs of y over L: (starts, ends)"""
    over = y > L
    d = np.diff(over.view(np.int8), prepend=0, append=0)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)

def _read(y, step, drop_db=10.0, ends=(False, False), hold=1.0):
    """The things in y (dB over the floor at points), the line lowered `step` dB at a time from the top: dicts lo, hi
    (sides, points), top, base (dB: where it is done), over (index of the thing it stands on, or None); what others stand
    on before them"""
    LB, HOLD, FILL = settings.read.LINE_BINS, settings.read.HOLD, settings.read.FILL
    prom = settings.read.PROMINENT*step
    top_y = float(np.max(y)) if len(y) else 0.0
    Ls = []
    L = step
    while L < top_y: # (multiples of the step over the floor: the same levels whatever the top)
        Ls.append(L)
        L += step
    if not Ls:
        return []
    T = [] # the things: s0, s1 (sides now), held (steps), at (the level it first held at), born (the level it showed
           # at), base, kids, parent, dead
    def new(a, b, L, kids=()):
        T.append(dict(s0=int(a), s1=int(b), held=0, at=None, born=L, base=None, kids=list(kids), parent=None,
                      dead=False))
        for k in kids:
            T[k]["parent"] = len(T) - 1
        return len(T) - 1
    def absorb(q, into):
        T[q]["dead"] = True
        for k in T[q]["kids"]:
            T[k]["parent"] = into
            T[into]["kids"].append(k)
    ou = np.zeros(0, np.int64)
    ok = []
    t = None
    for L in reversed(Ls):
        a_s, b_s = _runs(y, L)
        i0s, i1s = np.searchsorted(ou, a_s, "left"), np.searchsorted(ou, b_s, "left")
        nk = []
        for a, b, i0, i1 in zip(a_s.tolist(), b_s.tolist(), i0s.tolist(), i1s.tolist()):
            Q = ok[i0:i1] # (the things of the level above inside this run: runs over a higher line nest in it)
            if not Q:
                nk.append(new(a, b, L))
                continue
            if len(Q) > 1: # (a peak standing settings.read.PROMINENT steps over where it meets another, or the floor, is
                # a thing, held or not: a rounded hump beside a null, 802.11b's sidelobe, a slope; a rough top's bumps
                # stand a step or two)
                for r in Q:
                    if T[r]["held"] < 1 and T[r]["born"] - L >= prom:
                        T[r]["held"], T[r]["at"] = 1, T[r]["born"] - prom
            H = [q for q in Q if T[q]["held"] >= 1]
            # (what goes on: the one that held, else the widest; what never held beside it is absorbed whatever happens: a
            # speck of noise is nothing to part from)
            q = H[0] if len(H) == 1 else max(Q, key=lambda r: T[r]["s1"] - T[r]["s0"]) if not H else None
            holds = False
            if q is not None:
                t = T[q]
                tol = max(2, HOLD*hold*(t["s1"] - t["s0"]))
                holds = (b - a > LB and abs(a - t["s0"]) <= tol and abs(b - t["s1"]) <= tol)
            if holds or (q is not None and not H):
                for r in Q:
                    if r != q:
                        absorb(r, q)
                if holds:
                    t["held"] += 1
                    if t["at"] is None:
                        t["at"] = L
                t["s0"], t["s1"] = a, b
            else: # (one that held moved, or several held: they are done here, and a new thing starts under them)
                for h in H:
                    T[h]["base"] = L
                q = new(a, b, L, H)
                for r in Q:
                    if r not in H:
                        absorb(r, q)
            nk.append(q)
        ou, ok = a_s, nk
    for q in ok:
        T[q]["base"] = 0.0
        if T[q]["held"] < 1 and T[q]["born"] - Ls[0] >= prom: # (the floor is what it meets: a slope standing alone)
            T[q]["held"], T[q]["at"] = 1, T[q]["born"] - prom
    # Which are things: held a step or more, and not only what stands on them (in the order made: kids first)
    keep = [False]*len(T)
    vis = [[] for _ in T] # (each one's kids as seen from it: the kept, and what stands on those not kept)
    for i, t in enumerate(T):
        if t["dead"]:
            continue
        for k in t["kids"]:
            vis[i] += [k] if keep[k] else vis[k]
        if t["held"] < 1:
            continue
        kids = [T[k] for k in vis[i]]
        if kids and sum(u["s1"] - u["s0"] for u in kids) >= FILL*(t["s1"] - t["s0"]):
            # (it is only what stands on it: carriers side by side, a carrier's skirt; they take its base and sides)
            l, r = min(u["s0"] for u in kids), max(u["s1"] for u in kids)
            for u in kids:
                u["base"] = t["base"]
                if u["s0"] == l:
                    u["s0"] = min(u["s0"], t["s0"])
                if u["s1"] == r:
                    u["s1"] = max(u["s1"], t["s1"])
            continue
        keep[i] = True
    def over_of(i):
        p = T[i]["parent"]
        while p is not None and not keep[p]:
            p = T[p]["parent"]
        return p
    out, ids = [], {}
    for i, t in enumerate(T):
        if not keep[i]:
            continue
        # (its top: the middle of its own points over where it first held, not those of what stands on it)
        seg = y[t["s0"]:t["s1"]]
        own = seg > t["at"]
        for j in vis[i]:
            u = T[j]
            own[max(0, u["s0"] - t["s0"]):max(0, u["s1"] - t["s0"])] = False
        top = float(np.median(seg[own])) if own.any() else t["at"]
        thr = max(top - drop_db, 0.5*(top + t["base"]))
        pk = t["s0"] + int(np.argmax(np.where(own, seg, -np.inf))) if own.any() else t["s0"] + int(np.argmax(seg))
        lo, hi = _side(y, pk, t["s0"] - 1, -1, thr), _side(y, pk, t["s1"], 1, thr)
        at0, at1 = lo <= LB and ends[0], hi >= len(y) - LB and ends[1]
        if at0 or at1:
            # (clipped by the end of the spectrum, it has one side to show: a carrier's is steep, a hump's (a filter's
            # skirt, a band edge's ripple) falls over settings.read.CLIP of its width or more)
            sd = _sides(y, 0, len(y), lo, hi, step)[1 if at0 else 0]
            if sd is not None and sd[0] >= settings.read.CLIP*(hi - lo):
                keep[i] = False
                continue
        ids[i] = len(out)
        out.append(dict(lo=lo, hi=hi, top=top, base=t["base"], over=over_of(i)))
    for t in out:
        t["over"] = ids.get(t["over"]) if t["over"] is not None else None
    order = sorted(range(len(out)), key=lambda i: _depth(out, i)) # (what others stand on first)
    re = {old: new for new, old in enumerate(order)}
    out = [out[i] for i in order]
    for t in out:
        t["over"] = re[t["over"]] if t["over"] is not None else None
    return out

def _valleys(x, prom):
    """Where in x the valleys are (the middle of a flat one) whose prominence, the lower of the highest points before and
    after it up to something lower than it, over it, is prom or more: the ends are not valleys"""
    d = np.flatnonzero(np.diff(x) != 0) + 1
    st = np.concatenate(([0], d))
    v = x[st]
    if len(v) < 3:
        return []
    mn = np.flatnonzero((v[1:-1] < v[:-2]) & (v[1:-1] < v[2:])) + 1
    # (the highest points on each side bound the prominence: a valley under prom of them is not one)
    cand = mn[np.minimum(np.maximum.accumulate(v)[mn - 1], np.maximum.accumulate(v[::-1])[::-1][mn + 1]) - v[mn] >= prom]
    out = []
    for i in cand.tolist():
        lo, hi = np.flatnonzero(v[:i] < v[i]), np.flatnonzero(v[i + 1:] < v[i])
        left = v[(lo[-1] + 1 if len(lo) else 0):i].max()
        right = v[i + 1:(i + 1 + hi[0] if len(hi) else len(v))].max()
        if min(left, right) - v[i] >= prom:
            end = st[i + 1] if i + 1 < len(st) else len(x)
            out.append(int((st[i] + end - 1)//2))
    return out

def _merge(v, gap):
    """The sorted v with each point that is under `gap` after the one before it left out"""
    out = []
    for x in v:
        if not out or x - out[-1] >= gap:
            out.append(x)
    return out

def _cut(c, y, things, r0, r1, on=None, bursts=()):
    """Things cut at the valleys of their line (settings.read.CUT_K); same order and indices as _read's, a cut thing's pieces
    in place of it (one that few things stand on, covering a share of it, settings.read.CUT_HELD, is cut where none stands:
    a comb under a carrier; one under many is a signal with lines on it). The line is read at each scale of settings.read.CUT_NEAR_HZ (a
    carrier's core and its notches show at the scale of the carrier), the valleys of every scale together. `on`, `bursts`:
    a bursty region's frames and their times, as it was read. Its valleys are measured against the ripple of one burst's
    frames: bursts that repeat what they send repeat their ripple, which averaging them does not lower"""
    S = settings.read
    scales = sorted({max(1, int(round(h/c.bin_hz))) for h in S.CUT_NEAR_HZ})
    if not any(t["hi"] - t["lo"] > 2*(scales[0] + 1) for t in things):
        return things
    lines = []
    for near in scales:
        n, far = max(3, (near + 1)//2*2 + 1), S.CUT_FAR*near
        a0, a1 = max(0, r0 - far - n), min(c.nfft, r1 + far + n)
        spec = c.A[a0:a1] if on is None else c.Pw[on, a0:a1].mean(axis=0, dtype=np.float64)
        M = c.M if on is None else max(1, int(on.sum())//max(1, len(bursts)))
        m = 10*np.log10(np.convolve(np.pad(spec, n//2, mode="edge"), np.ones(n)/n, "valid") + 1e-30)
        prom = S.CUT_K*4.343*np.sqrt(2/periodogram_dof(c.nfft, c.hop, M, 1))/np.sqrt(n)
        lines.append((0.5*(_run_min(m, near) + _run_min(m, far)), prom, a0, n))
    kids = {}
    for t in things:
        if t["over"] is not None:
            kids.setdefault(t["over"], []).append(t) # (what others stand on is cut where none stands)
    out, first, piece = [], {}, {}
    for i, t in enumerate(things):
        a, b = int(round(t["lo"])), int(round(t["hi"]))
        cuts = []
        kmax, kfrac = S.CUT_HELD
        if i not in kids or (len(kids[i]) <= kmax and sum(k["hi"] - k["lo"] for k in kids[i]) >= kfrac*(b - a)):
            for line, prom, a0, n in lines:
                if b - a > 2*n:
                    cuts += [a + j for j in _valleys(line[r0 - a0 + a:r0 - a0 + b], prom)]
        cuts = [j for j in _merge(sorted(cuts), S.LINE_BINS) if not any(k["lo"] < j < k["hi"] for k in kids.get(i, ()))]
        cuts = [j - a for j in cuts]
        edges = [a] + [a + j for j in cuts] + [b]
        first[i] = len(out)
        for e0, e1 in zip(edges[:-1], edges[1:]):
            if e1 - e0 < 2:
                continue
            piece.setdefault(i, []).append((e0, e1, len(out)))
            if len(edges) == 2:
                out.append(t)
            else:
                out.append(dict(t, lo=float(e0) if e0 != a else t["lo"], hi=float(e1) if e1 != b else t["hi"],
                                top=float(np.median(y[e0:e1]))))
    for t in out:
        if t["over"] is not None:
            ps = piece.get(t["over"])
            m = 0.5*(t["lo"] + t["hi"])
            t["over"] = next((k for e0, e1, k in ps if e0 <= m < e1), first[t["over"]]) if ps else first[t["over"]]
    return out

def _spread(y, things, step):
    """Things side by side (on the same one, each under the narrower's width apart) that are one spread signal split
    at its spectrum's nulls made one: the widest run of them that is a palindrome (_palindrome). Same order and indices
    as _read's"""
    by = {}
    for i, t in enumerate(things):
        by.setdefault(t["over"], []).append(i)
    gone, into = set(), {}
    for sib in by.values():
        if len(sib) < 2:
            continue
        sib.sort(key=lambda i: things[i]["lo"])
        lo = [things[i]["lo"] for i in sib]
        hi = [things[i]["hi"] for i in sib]
        bound = [0.0] + [0.5*(hi[k] + lo[k + 1]) for k in range(len(sib) - 1)] + [float(len(y))]
        sides = [_sides(y, int(bound[k]), int(np.ceil(bound[k + 1])), lo[k], hi[k], step) for k in range(len(sib))]
        width = [h - l for l, h in zip(lo, hi)]
        k = 0
        while k < len(sib) - 1:
            best = None
            for j in range(k + 1, len(sib)):
                if lo[j] - hi[j - 1] > max(4, min(width[j - 1], width[j])): # (apart: no run goes on past it)
                    break
                if _palindrome(sides[k:j + 1], width[k:j + 1], [things[i]["top"] for i in sib[k:j + 1]]):
                    best = j
            if best is None:
                k += 1
                continue
            keep = sib[k]
            t = things[keep]
            run = [things[i] for i in sib[k:best + 1]]
            t["hi"] = hi[best]
            t["top"] = max(u["top"] for u in run)
            t["base"] = min(u["base"] for u in run)
            for i in sib[k + 1:best + 1]:
                gone.add(i)
                into[i] = keep
            k = best + 1
    if not gone:
        return things
    new = {}
    for i in range(len(things)):
        if i not in gone:
            new[i] = len(new)
    out = []
    for i, t in enumerate(things):
        if i in gone:
            continue
        o = t["over"]
        if o is not None:
            o = new[into.get(o, o)]
        out.append(dict(t, over=o))
    return out

def _palindrome(sides, width, tops):
    """Whether pieces side by side (their _sides, widths, tops [dB]) read the same mirrored: each piece's level (to
    settings.read.MIRROR_DB: a burst and a sidelobe are no pair), widths and slopes those of its mirror's, mirrored (settings.read.MIRROR: sides compared by slope, so a floor uneven under them does not
    matter); and the outer two lopsided, a long gentle slope outside and a steep one into the null inside
    (settings.read.LOPSIDED), the long one LONG of the piece or more and inside it: carriers side by side have both sides
    alike, steep, a small part of each"""
    S = settings.read
    def alike(a, b, slack=0.0):
        return a is not None and b is not None and max(a, b) <= S.MIRROR*min(a, b) + slack
    n = len(sides)
    for p in range(n//2 + n % 2):
        q = n - 1 - p
        (lp, rp), (lq, rq) = sides[p], sides[q]
        if None in (lp, rp, lq, rq) or abs(tops[p] - tops[q]) > S.MIRROR_DB:
            return False
        if not (alike(lp[1], rq[1]) and alike(rp[1], lq[1]) and alike(width[p], width[q], 4)):
            return False
    (l0, r0), (l1, r1) = sides[0], sides[-1]
    return (r0[1] >= S.LOPSIDED*l0[1] and S.LONG*width[0] <= l0[0] <= width[0]
            and l1[1] >= S.LOPSIDED*r1[1] and S.LONG*width[-1] <= r1[0] <= width[-1])

def _sides(y, a, b, lo, hi, step):
    """A piece y[a:b] (the thing at lo..hi in it)'s sides, (left, right), walked out from its peak: each (width
    [points], slope [dB a point]) from a third of its fall under its top (the 75th percentile of lo..hi) to all of it;
    its fall settings.read.EDGE_DB, or to a step over the lowest the walk reaches (a null between pieces, the floor) if
    that is less; None where it falls under two steps"""
    own = y[int(lo):int(np.ceil(hi))]
    if len(own) < 3:
        return None, None
    top = float(np.percentile(own, 75))
    v = y[a:b]
    pk = int(lo) - a + int(np.argmax(own))
    def side(w):
        if not len(w):
            return None
        D = min(settings.read.EDGE_DB, top - float(w.min()) - step)
        if D < 2*step:
            return None
        k = int(np.argmax(w < top - D))
        n = k - int(np.argmax(w[:k + 1] < top - D/3))
        return n, (2*D/3)/(n + 2) # (+2: a null a point or two wide is as steep as the bins show)
    return side(v[:pk + 1][::-1]), side(v[pk:])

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
    of one that had them (at the frames' resolution: the finer times come with a reading). A bursty one's SNR is of the
    frames it is on, as a reading's: over all of them its power is mostly the noise's, and moves with that"""
    out = _copies(sigs)
    for g in out:
        if g is None:
            continue
        x0, x1, i0, i1, loc = g._range
        excess = float(np.sum(c.Z[x0:x1]/loc - 1.0))
        if not g.bursts and excess > 0 and g._excess > 0:
            g.snr = float(g._snr0 + 10*np.log10(excess/g._excess))
        g.power = float(10*np.log10(c.A[i0:i1].sum()*c.bin_hz + 1e-30))
        g.t0, g.t1 = 0.0, c.T
        if g.bursts:
            on, g.bursts, g.duty = _on(c, i0, i1, loc, fine=False)
            if on is not None:
                over = float(np.mean(c.Pw[on, x0:x1].mean(axis=0)/loc)) - 1.0
                if over > 0:
                    g.snr = float(10*np.log10(over))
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

def _step_frames(c, on, bursts, y, r0, r1):
    """The frames a bursty region's step is sized by. The ripple of packets sent again (one, or a few in turn) is in the
    odd and even bursts alike: one burst's frames. Different data each burst makes the two differ as their noise does: all frames. One burst's
    also with few frames to compare, many bursts, or with halves that differ far more than noise would: their content changes (a wide carrier's
    allocations), and a fine step would cut it into slivers. y: the region's spectrum [dB]"""
    S = settings.read
    Mon, n = int(on.sum()), len(bursts or ())
    one = max(1, Mon//max(1, n))
    if n < 2 or n > S.REPEAT_BURSTS or Mon < S.REPEAT_FRAMES:
        return one
    run = np.cumsum(np.diff(on.astype(np.int8), prepend=0) == 1)
    halves = [on & (run % 2 == k) for k in (1, 0)]
    frames = [int(m.sum()) for m in halves]
    if not all(frames):
        return one
    h = S.LINE_BINS
    def line(m): # (read as y is)
        s = c.Pw[m, r0:r1].mean(axis=0, dtype=np.float64)
        pad = np.concatenate((np.full(h, s[0]), s, np.full(h, s[-1])))
        return 10*np.log10(np.maximum(_median(np.lib.stride_tricks.sliding_window_view(pad, 2*h + 1)), 1e-30))
    d = line(halves[0]) - line(halves[1])
    top = y >= y.max() - c.drop_db # (where the signal is: the noise beside it differs whatever is sent)
    if top.sum() >= 2*h + 1:
        d = d[top]
    var = (1.4826*np.median(np.abs(d - np.median(d))))**2 # (the difference's deviation, robust to a few bins)
    noise = sum((1.15*4.343)**2/periodogram_dof(c.nfft, c.hop, m, 2*h + 1) for m in frames)
    ratio = S.REPEAT_SCALE*var/noise
    if ratio > S.REPEAT_VARY:
        return one
    q = min(1.0, ratio)
    return max(1, int(round(1/(q/Mon + (1 - q)/one))))

def _region(c, a, b, r0, r1, min_snr, alone=True):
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
    ys = _median(np.lib.stride_tricks.sliding_window_view(pad, 2*h + 1))
    y = 10*np.log10(np.maximum(ys, 1e-30))
    # (a point's deviation: the median of 2 settings.read.LINE_BINS + 1 is 1.15 times a mean of as many, measured on
    # noise)
    M = c.M if on is None else _step_frames(c, on, bursts, y, r0, r1) if alone else Mon
    sd1 = 1.15*4.343/np.sqrt(periodogram_dof(c.nfft, c.hop, M, 2*settings.read.LINE_BINS + 1))
    step = max(settings.read.STEP_DB, settings.read.STEP_K*sd1)
    ends = (r0 <= c.cut[0], r1 >= c.cut[1])
    things = _spread(y, _cut(c, y, _read(y, step, c.drop_db, ends), r0, r1, on, bursts), step)
    for mult in settings.read.COARSE: # (a weak wide carrier shows on a coarser smoothing, its noise lower, its step finer: the
        # spectrum in blocks of `mult` bins, their medians read as the fine one is, then back to bins)
        nb = len(spec)//mult
        if nb < 4*(2*h + 1):
            break
        blk = _median(spec[:nb*mult].reshape(nb, mult))
        pad = np.concatenate((np.full(h, blk[0]), blk, np.full(h, blk[-1])))
        y2 = 10*np.log10(np.maximum(_median(np.lib.stride_tricks.sliding_window_view(pad, 2*h + 1)), 1e-30))
        seen = np.zeros(nb*mult, bool) # (what a finer reading made things of is not read again: the floor to it)
        for u in things:
            seen[max(0, int(u["lo"])):max(0, int(u["hi"]))] = True
        y2[seen.reshape(nb, mult).any(axis=1)] = 0.0
        step2 = settings.read.STEP_K*1.15*4.343/np.sqrt(periodogram_dof(c.nfft, c.hop, Mon, (2*h + 1)*mult))
        for t in _read(y2, step2, c.drop_db, ends, min(1.0, step2/step)): # (a side is held within what moves in a step)
            lo, hi = t["lo"]*mult, t["hi"]*mult
            # (a carrier's sides fall within a third of its width (settings.read.LONG), a hump's over more)
            sd = _sides(y2, 0, len(y2), t["lo"], t["hi"], step2)
            hump = any(q is not None and q[0] >= settings.read.LONG*(t["hi"] - t["lo"]) for q in sd)
            if not hump and hi - lo > (2*h + 1)*mult:
                things.append(dict(t, lo=lo, hi=hi, over=None))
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
    out = [s for s in sigs if s is not None]
    if not out and alone and on is not None: # (too weak for the steps of one burst: read as all its frames)
        return _region(c, a, b, r0, r1, min_snr, alone=False)
    return out

def _box(c, e0, e1, local, over, min_snr, line=None):
    """The Signal of bins e0..e1 of spectrum c over `local` (what it stands on, `over`; 1: the floor), or None when the
    detector at its width does not pass it or its SNR is under min_snr. line: True, it is a line; None: one when its
    power is a line's (_is_line). A line is marked (Signal.line), not a signal: it holds nothing to process, and what it
    stands on does not hold it"""
    b0 = int(np.clip(np.floor(e0 + 0.5), 0, c.nfft - 1))
    b1 = int(np.clip(np.ceil(e1 + 0.5), b0 + 1, c.nfft))
    on_k, bursts_k, duty_k = _on(c, b0, b1, local)
    if bursts_k is None and over is not None and over.bursts: # (steady over what it stands on, which is on part of the time: on when it is)
        on_k, bursts_k, duty_k = over.frames, over.bursts, over.duty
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
    sg.bursts, sg.frames = bursts_k, on_k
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
