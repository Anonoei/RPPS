"""The bursts view: every burst of the workbench's file found (rpps.analysis.burst), sorted into systems, and a system's
time and frequency plan learned from them. All of it is rpps.analysis's: here is what the page is told"""
import numpy as np

from .. import _strings
from ..analysis import burst
from ..analysis import settings as analysis_settings
from ..analysis.burst.grouping import Group
from ..analysis.burst.inventory import Inventory
from . import settings
from .folder import plain

_s = _strings.of(__name__)

class _File:
    """The workbench's file as `trial` reads a source again"""
    def __init__(self, at):
        self.at = at

    def peek(self, n, start):
        return self.at(start, n)

class Finding:
    """The bursts of one file's samples (an rpps.analysis.chain.Input): found once, then asked about by system"""
    def __init__(self, data, cf=0.0):
        s = settings.bursts
        n = min(data.total, int(s.SECONDS*data.Fs))
        finder = burst.BurstFinder(data.Fs, cf)
        for a in range(0, n, s.BLOCK):
            finder.step(data.at(a, min(s.BLOCK, n - a)))
        finder.close()
        self.data = data
        self.inventory = finder.inventory().close_gaps(analysis_settings.burst.JOIN)
        self.groups = self.inventory.groups(join=0)
        self.scanned = True
        self.by_hand, self.told = [], [] # the systems added by hand (`add_by_hand`), among the groups, and what each was told
        self.plans = {} # system -> what `plan` learned (a burst.learn_plan Guess)

    @classmethod
    def empty(cls, data, cf=0.0):
        """A finding with no bursts yet, for systems set up by hand"""
        self = cls.__new__(cls)
        n = min(data.total, int(settings.bursts.SECONDS*data.Fs))
        self.data = data
        self.inventory = Inventory(data.Fs, cf, seconds=n/data.Fs)
        self.groups, self.plans, self.by_hand, self.told = [], {}, [], []
        self.scanned = False
        return self

    def add_by_hand(self, center, width, length, period=0.0, spacing=0.0, count=1, start=0.0, hops=True):
        """A system the user describes: `count` channels `spacing` apart from `center` (absolute Hz), each `width` Hz wide;
        its bursts `length` s long, one every `period` s (hopping: one after another over the channels; else each channel
        has one that often), from `start` s. Its bursts are made up from that and cut out of the file as those found are"""
        inv = self.inventory
        told = dict(center=center, width=width, length=length, period=period, spacing=spacing, count=count, start=start, hops=hops)
        count = int(count)
        if min(width, length) <= 0 or count < 1 or (count > 1 and spacing <= 0) or (period <= 0 and (count > 1 and hops)):
            raise ValueError(_s.a_system_by_hand_needs())
        channels = center + spacing*np.arange(count)
        low, high = (channels[0] - width/2 - inv.cf)/1e6, (channels[-1] + width/2 - inv.cf)/1e6
        if low*1e6 < -inv.Fs/2 or high*1e6 > inv.Fs/2:
            raise ValueError(_s.the_system_does_not_fit_the_band(low=f"{low + inv.cf/1e6:.4f}", high=f"{high + inv.cf/1e6:.4f}"))
        end = inv.seconds
        per = period if period > 0 else max(end - start, length) # (one burst a channel)
        n = int((end - start - length)//per) + 1 if end - start >= length else 0
        n = min(n, settings.bursts.HAND//(1 if hops else count))
        if n < 1:
            raise ValueError(_s.the_system_has_no_bursts(seconds=f"{end:.3g}"))
        slot = np.arange(n)
        if hops:
            t0, ch = start + per*slot, slot % count
        else:
            t0, ch = np.repeat(start + per*slot, count), np.tile(np.arange(count), n)
        mine = Inventory(inv.Fs, inv.cf, 0, end, t0=t0, t1=t0 + length, freq=channels[ch] - inv.cf, width=np.full(len(t0), width))
        g = Group(mine, np.arange(len(mine)), channels, spacing if count > 1 else 0.0, np.bincount(ch, minlength=count))
        g.hopping = bool(hops and count > 1)
        self.groups.append(g)
        self.by_hand.append(g)
        self.told.append(told)

    def measure(self, low, high, first=None, last=None):
        """What the bursts inside a box (Hz from the center, seconds) say of one system, as `add_by_hand` is told it: the
        biggest group of those bursts' channels, their width, length, how often one comes and when the first does"""
        inv = self.inventory
        mid = inv.freq
        keep = (inv.artifact == 0) & (mid >= min(low, high) - inv.width/2) & (mid <= max(low, high) + inv.width/2)
        if first is not None:
            keep &= inv.t1 >= first
        if last is not None:
            keep &= inv.t0 <= last
        sub = inv[keep]
        groups = sub.groups(join=0) if len(sub) >= 2 else []
        if not groups:
            raise ValueError(_s.no_bursts_in_that_box())
        g = groups[0]
        b = g.inventory
        channel = g.channel_of(b.mid)
        starts = np.sort(b.t0)
        if g.hopping or len(g.channels) == 1:
            period = float(np.median(np.diff(starts))) if len(starts) > 1 else 0.0
        else: # (every channel has bursts: how often one channel does)
            gaps = [np.diff(np.sort(b.t0[channel == c])) for c in range(len(g.channels))]
            period = float(np.median(np.concatenate([x for x in gaps if len(x)]))) if any(len(x) for x in gaps) else 0.0
        length = g.lengths[0][0] if g.lengths else float(np.median(b.duration))
        return {"bursts": len(g), "center": g.channels[0], "width": g.width, "count": len(g.channels), "spacing": g.spacing,
                "length": length, "period": period, "start": float(starts[0]), "hops": g.hopping, "cf": inv.cf}

    def _group(self, k):
        if not 0 <= k < len(self.groups):
            raise ValueError(_s.no_such_system())
        return self.groups[k]

    def state(self):
        v = self.inventory
        of = np.full(len(v), -1)
        for k, g in enumerate(self.groups):
            if g not in self.by_hand:
                of[g.index] = k
        return {"seconds": v.seconds, "length": self.data.total/self.data.Fs, "Fs": v.Fs, "cf": v.cf, "total": len(v),
                "bursts": [[float(v.t0[i]), float(v.t1[i]), float(v.freq[i]), float(v.width[i]), float(v.snr[i]),
                            int(of[i]), int(v.artifact[i])] for i in self._shown()]
                          + [[float(m.t0[i]), float(m.t1[i]), float(m.freq[i]), float(m.width[i]), 0.0, k, 0]
                             for k, g in enumerate(self.groups) if g in self.by_hand for m in (g.inventory,) for i in range(len(m))],
                "groups": [plain({**g.describe(), "text": str(g) + (" (set by hand)" if g in self.by_hand else ""),
                                  "hand": g in self.by_hand}) for g in self.groups]}

    def plan(self, k):
        """The system's burst time plan: its unit and frame, the slots of a frame, where a frame starts in the file, and
        how well it explains the bursts"""
        g = self._group(k)
        records = g.records()
        guess = self.plans[k] = burst.learn_plan(records)
        check = burst.check_plan(guess.plan, records)
        p = guess.plan
        s = next(iter(p.sequences.values()))
        cycle = s.duration*(1 if s.hop is None else len(s.hop.channels)) # (a hop: the dwell on each carrier in turn)
        frame = cycle/p.clock
        slots = sorted(((w.burst - s.start)/p.clock, w.length/p.clock, w.freq) for w in p.windows(s.start, s.start + cycle)
                       if w.tx_type)
        return {"group": k, "btu": guess.scores["btu"], "frame": frame, "origin": float(check.time(s.start)) % frame,
                "slots": [{"start": a, "length": b, "freq": float(f)} for a, b, f in slots],
                "channels": [int(c) for c in g.channel_of(g.inventory.cf + np.array([f for *_, f in slots]))],
                "text": str(check)}

    def trial(self, k):
        """What the system is (rpps.analysis.burst.trial)"""
        return {"group": k, "text": str(burst.trial(self._group(k), _File(self.data.at)))}

    def steps(self, k):
        """The system's receive steps: to its bits where rpps.analysis.burst has them (FSK, on-off keying), else the one
        that cuts its bursts out, for steps to follow"""
        t = burst.trial(self._group(k), _File(self.data.at), profiles=False)
        return t.symbol_steps(self.data.Fs)[0] or t.cut_steps()

    def save(self, k, name, dest):
        if k not in self.plans:
            raise ValueError(_s.learn_the_system_s_time_plan())
        return self.plans[k].save(name, dest)

    def _shown(self):
        """The bursts the page is told, by their places in the inventory: the biggest, when there are too many to draw"""
        return np.sort(np.argsort(-self.inventory.cells, kind="stable")[:settings.bursts.SHOWN])

    def region(self, i):
        """The box of the i-th burst told, with room round it, as Workbench.select takes a box of the whole file"""
        v, d, shown = self.inventory, self.data, self._shown()
        if i >= len(shown): # (those set up by hand come after)
            i -= len(shown)
            for g in self.by_hand:
                if i < len(g):
                    v = g.inventory
                    break
                i -= len(g)
            else:
                raise ValueError(_s.no_such_burst())
        elif i < 0:
            raise ValueError(_s.no_such_burst())
        else:
            i = int(shown[i])
        length, width = v.t1[i] - v.t0[i], max(v.width[i], v.Fs/v.nfft if v.nfft else 0.0) # (a bin at least; the box twice as wide)
        total = d.total/d.Fs
        return (v.freq[i] - width, v.freq[i] + width, (v.t0[i] - length)/total, (v.t1[i] + length)/total)
