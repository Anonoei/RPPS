"""Bursts that are one system: of one width, on one channel grid (a hopper's channels, a network's carriers)

    gs = rp.analysis.burst.find(src, seconds=10).groups()     # or rp.analysis.burst.group(inventory)
    for g in gs: print(g)       # "312 bursts, 5 channels 250 kHz apart (914.30-918.80 MHz), 250 kHz wide, hopping, ..."
    g.channels, g.spacing, g.width, g.lengths, g.hopping, g.inventory    # the group's bursts as an Inventory

The radio's own bursts (Inventory.artifact) and those under MIN_FRAMES frames (a pulse of noise) are left out, and bursts on one frequency less than JOIN apart are made one
(Inventory.close_gaps: an on-off keyed packet's pulses). Then, while bursts are left:
  1. width: the width most bursts share (within WIDTH_TOL of it) and the bursts that have it: one system's bursts have
     one occupied width, whatever their lengths (packets of several sizes) or channels;
  2. channels: their centres clustered (a gap of half the width parts two channels), each channel the median of its
     bursts'; a channel whose bursts' median width is not this width is another system's (it waits for its own turn);
  3. grid: the spacing that puts the most bursts on one grid with the busiest channel (each difference between two
     channels, and its halves to quarters, no closer than 3/4 of the width: channels of one system don't overlap), a
     channel on it within GRID_TOL of the spacing and a quarter of the width; the channels off it are grouped again
     (another system of that width). Channels are a group only when most consecutive bursts move between them and
     under OVERLAP of them overlap one on another channel, and each channel has two bursts (any two systems of one width make a grid of two; one
     transmitter sends one burst at a time): else the channel with the fewest bursts is left out, until it holds. A group whose channels are all a bigger group's, its width within twice that one's, is part of that
     one (a system's bursts taken apart by width).
A group's bursts are hopping when, of consecutive ones, most change channel; its lengths are the burst lengths
(to a frame) that recur, the most common first. Groups are listed with the most bursts first, those of fewer than
MIN_BURSTS left out.
"""
import numpy as np
from pysdrlib import units

from ..._sentinel import SENTINEL
from ..spectrum.hopping import spacing as grid_step
from .. import settings

class Group:
    """Bursts of one system (see the module). channels (Hz, absolute, ascending), spacing (Hz; 0 for one channel), width
    (Hz, the median), counts (bursts a channel), lengths ([(seconds, count)], recurring), hopping (bool), duty (the
    share of the time it is on, any channel), period (s, the median start to start), inventory (its bursts, an
    Inventory)"""
    def __init__(self, inv, index, channels, spacing, counts):
        self.index = np.asarray(index) # (its bursts' places in the inventory grouped: after `join`, close_gaps'd)
        self.inventory = inv[index]
        self.channels = [float(c) for c in channels]
        self.spacing = float(spacing)
        self.counts = [int(c) for c in counts]
        b = self.inventory
        self.width = float(np.median(b.width)) if len(b) else 0.0
        frame = b.nfft/b.Fs if b.nfft else 1e-6
        d = np.round(b.duration/frame).astype(int)
        u, c = np.unique(d, return_counts=True)
        o = np.argsort(-c, kind="stable")
        self.lengths = [(float(u[i]*frame), int(c[i])) for i in o if c[i] >= 2][:8]
        starts = np.sort(b.t0)
        self.period = float(np.median(np.diff(starts))) if len(starts) > 2 else None
        self.duty = float(np.sum(b.duration)/b.seconds) if b.seconds else 0.0
        ch = self.channel_of(b.mid)
        o = np.argsort(b.t0, kind="stable")
        moves = np.diff(ch[o]) != 0
        self.hopping = bool(len(self.channels) > 1 and len(moves) >= 3 and moves.mean() > 0.5)

    def __len__(self):
        return len(self.inventory)

    def channel_of(self, freqs):
        """The channel (its index) nearest each of `freqs` (absolute Hz)"""
        c = np.asarray(self.channels)
        return np.argmin(np.abs(np.asarray(freqs, float)[:, None] - c[None, :]), axis=1)

    def records(self):
        """The bursts as learn_plan and check_plan take them: {freq (its channel's, Hz from the centre), start, length}"""
        b = self.inventory
        return [{"freq": self.channels[c] - b.cf, "start": float(a), "length": float(z - a)}
                for a, z, c in zip(b.t0, b.t1, self.channel_of(b.mid))]

    def describe(self):
        return {"bursts": len(self), "channels": self.channels, "spacing": self.spacing, "width": self.width,
                "counts": self.counts, "lengths": [list(x) for x in self.lengths], "hopping": self.hopping,
                "duty": self.duty, "period": self.period}

    def __str__(self):
        mhz = lambda f: f"{f/1e6:.4f}"
        if len(self.channels) > 1:
            where = (f"{len(self.channels)} channels {units.format(self.spacing, 'Hz', precision=4, prefix='k')} apart "
                     f"({mhz(self.channels[0])}-{mhz(self.channels[-1])} MHz)")
        else:
            where = f"one channel, {mhz(self.channels[0])} MHz"
        lens = ", ".join(f"{s*1e3:.3f} ms x{c}" for s, c in self.lengths[:3]) or "lengths all different"
        snr = float(np.median(self.inventory.snr)) if len(self) else 0.0
        return (f"{len(self)} bursts, {where}, {units.format(self.width, 'Hz', precision=3, prefix='k')} wide, "
                f"{'hopping' if self.hopping else 'not hopping'}, on {self.duty*100:.2f}% of the time, {lens}; "
                f"SNR {snr:.1f} dB median")

    __repr__ = __str__

def _width_cluster(logw, tol):
    """Index (into logw) of the bursts of the width most share: the highest mode of the log widths (a histogram smoothed
    over a fifth of `tol`), those within `tol` of it and nearer it than halfway to the next mode a tenth as high or more"""
    step = tol/10
    lo, hi = logw.min() - 2*tol, logw.max() + 2*tol
    edges = np.arange(lo, hi + step, step)
    h, _ = np.histogram(logw, edges)
    sig = tol/5/step
    k = np.arange(-int(4*sig) - 1, int(4*sig) + 2)
    g = np.exp(-0.5*(k/sig)**2)
    d = np.convolve(h, g/g.sum(), mode="same")
    mid = (edges[:-1] + edges[1:])/2
    peaks = np.flatnonzero((d[1:-1] >= d[:-2]) & (d[1:-1] > d[2:])) + 1
    if not len(peaks):
        peaks = np.array([int(np.argmax(d))])
    top = peaks[np.argmax(d[peaks])]
    others = mid[[q for q in peaks if q != top and d[q] >= 0.1*d[top]]]
    w0 = mid[top]
    reach = tol
    if len(others):
        reach = min(tol, float(np.min(np.abs(others - w0)))/2)
    return np.flatnonzero(np.abs(logw - w0) <= reach)

def _channels(freqs, width):
    """(centres, label a burst): freqs clustered where consecutive sorted ones are within half the width"""
    o = np.argsort(freqs)
    s = freqs[o]
    cut = np.flatnonzero(np.diff(s) > max(width/2, 1.0)) + 1
    lab_sorted = np.zeros(len(s), int)
    lab_sorted[cut] = 1
    lab_sorted = np.cumsum(lab_sorted)
    lab = np.empty(len(s), int)
    lab[o] = lab_sorted
    centres = np.array([np.median(s[lab_sorted == k]) for k in range(lab_sorted[-1] + 1)]) if len(s) else np.zeros(0)
    return centres, lab

def _grid(centres, counts, width, tol):
    """(spacing, on: a bool a channel) of the grid through the busiest channel that holds the most bursts"""
    n = len(centres)
    ref = int(np.argmax(counts))
    if n < 2:
        return 0.0, np.ones(n, bool)
    cands = set()
    for i in range(n):
        for j in range(i + 1, n):
            d = abs(centres[j] - centres[i])
            for k in (1, 2, 3, 4):
                if d/k >= 0.75*width:
                    cands.add(round(d/k, 3))
    best = (counts[ref], 0.0, np.eye(1, n, ref, dtype=bool)[0])
    for sp in sorted(cands, reverse=True): # (the widest first: a fit as good at its half is not preferred)
        r = (centres - centres[ref])/sp
        on = np.abs(r - np.round(r))*sp <= min(tol*sp, width/4)
        score = counts[on].sum()
        if score > best[0]:
            best = (score, sp, on)
    _, sp, on = best
    if sp and on.sum() > 1: # refined over the channels on it
        sp = grid_step(centres[on]) or sp
    return sp, on

def _overlap(t0, t1, lab):
    """The share of bursts that overlap in time a burst of another label"""
    o = np.argsort(t0, kind="stable")
    t0, t1, lab = t0[o], t1[o], lab[o]
    hit = np.zeros(len(t0), bool)
    for i in range(len(t0)):
        j = i + 1
        while j < len(t0) and t0[j] < t1[i]:
            if lab[j] != lab[i]:
                hit[i] = hit[j] = True
            j += 1
    return float(hit.mean()) if len(hit) else 0.0

def group(inv, width_tol=SENTINEL, min_bursts=SENTINEL, grid_tol=SENTINEL, join=SENTINEL):
    """[Group] of an Inventory's bursts (see the module), the most bursts first. join: seconds (0: none)"""
    s = settings.burst
    join = s.JOIN if join is SENTINEL else join
    if join:
        inv = inv.close_gaps(join)
    width_tol = s.WIDTH_TOL if width_tol is SENTINEL else width_tol
    min_bursts = s.MIN_BURSTS if min_bursts is SENTINEL else min_bursts
    grid_tol = s.GRID_TOL if grid_tol is SENTINEL else grid_tol
    frame = inv.nfft/inv.Fs if inv.nfft else 0.0
    left = np.flatnonzero((inv.artifact == 0) & (inv.t1 - inv.t0 >= s.MIN_FRAMES*frame - 1e-12))
    tol = np.log1p(width_tol)
    out = []
    while len(left) >= min_bursts:
        logw = np.log(np.maximum(inv.width[left], 1.0))
        mem = left[_width_cluster(logw, tol)]
        if len(mem) < min_bursts:
            break
        left = np.setdiff1d(left, mem)
        width = float(np.median(inv.width[mem]))
        freqs = inv.mid[mem]
        while len(mem):
            centres, lab = _channels(freqs, width)
            counts = np.bincount(lab, minlength=len(centres))
            # A channel whose own bursts are of another width is another system's that strayed into this width's
            # tolerance (an OOK packet's joined pulses beside a GFSK hopper's channel): left for later
            own = np.array([np.median(inv.width[mem[lab == k]]) for k in range(len(centres))])
            alike = np.abs(np.log(np.maximum(own, 1.0)/width)) <= tol
            if not alike.any():
                left = np.union1d(left, mem)
                break
            stray = ~alike[lab]
            left = np.union1d(left, mem[stray])
            mem, freqs, lab = mem[~stray], freqs[~stray], lab[~stray]
            keepc = np.flatnonzero(alike)
            remap = -np.ones(len(centres), int)
            remap[keepc] = np.arange(len(keepc))
            centres, lab, counts = centres[keepc], remap[lab], counts[keepc]
            sp, on = _grid(centres, counts, width, grid_tol)
            while on.sum() > 1: # One system sends one burst at a time, moving between its channels; where that fails,
                m = on[lab]     # the channel with the fewest bursts is another system's (two systems of one width make
                o = np.argsort(inv.t0[mem[m]], kind="stable") # a grid of two, three of a grid of three...)
                moves = np.mean(np.diff(lab[m][o]) != 0)
                if counts[on].min() >= 2 and moves > 0.5 and _overlap(inv.t0[mem[m]], inv.t1[mem[m]], lab[m]) <= s.OVERLAP:
                    break
                on[np.flatnonzero(on)[np.argmin(counts[on])]] = False
            take = on[lab]
            keep = np.flatnonzero(on)
            out.append([mem[take], centres[keep], (grid_step(centres[keep]) or sp) if len(keep) > 1 else 0.0, width])
            mem, freqs = mem[~take], freqs[~take]
    # A system taken apart by width (a packet's joined pulses measure wider than one pulse, some of a hopper's bursts
    # narrower): a burst on a bigger group's channel, its group's width within twice that one's, is part of it. One at a
    # time: a smaller group can hold bursts of two systems (a hopper's narrow ones and a carrier's joined pulses on a
    # channel of the hopper's grid), each going to its own
    out.sort(key=lambda c: -len(c[0]))
    for i in range(len(out) - 1, 0, -1):
        idx, ch, _, w = out[i]
        moved = np.zeros(len(idx), bool)
        for j in range(i):
            jch, jw = out[j][1], out[j][3]
            if abs(np.log(w/jw)) > np.log(2):
                continue
            near = np.min(np.abs(inv.mid[idx][:, None] - np.asarray(jch)[None, :]), axis=1) <= max(w, jw)/2
            if (near & ~moved).any():
                out[j][0] = np.concatenate((out[j][0], idx[near & ~moved]))
                moved |= near
        if moved.all():
            del out[i]
        elif moved.any():
            idx = idx[~moved]
            keep = np.unique(np.argmin(np.abs(inv.mid[idx][:, None] - np.asarray(ch)[None, :]), axis=1))
            ch = np.asarray(ch)[keep]
            out[i][:3] = [idx, ch, (grid_step(ch) or out[i][2]) if len(ch) > 1 else 0.0]
    groups = []
    for idx, ch, sp, _ in out:
        if len(idx) < min_bursts:
            continue
        near = np.argmin(np.abs(inv.mid[idx][:, None] - np.asarray(ch)[None, :]), axis=1)
        groups.append(Group(inv, np.sort(idx), ch, sp, np.bincount(near, minlength=len(ch))))
    groups.sort(key=lambda g: -len(g))
    return groups
