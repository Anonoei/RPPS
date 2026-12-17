"""The bursts view: every burst of the workbench's file found (rpps.analysis.burst), sorted into systems, and a system's
time and frequency plan learned from them. All of it is rpps.analysis's: here is what the page is told"""
import numpy as np

from .. import _strings
from ..analysis import burst
from ..analysis import settings as analysis_settings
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
        self.plans = {} # system -> what `plan` learned (a burst.learn_plan Guess)

    def _group(self, k):
        if not 0 <= k < len(self.groups):
            raise ValueError(_s.no_such_system())
        return self.groups[k]

    def state(self):
        v = self.inventory
        of = np.full(len(v), -1)
        for k, g in enumerate(self.groups):
            of[g.index] = k
        return {"seconds": v.seconds, "length": self.data.total/self.data.Fs, "Fs": v.Fs, "cf": v.cf, "total": len(v),
                "bursts": [[float(v.t0[i]), float(v.t1[i]), float(v.freq[i]), float(v.width[i]), float(v.snr[i]),
                            int(of[i]), int(v.artifact[i])] for i in self._shown()],
                "groups": [plain({**g.describe(), "text": str(g)}) for g in self.groups]}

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
        if not 0 <= i < len(shown):
            raise ValueError(_s.no_such_burst())
        i = int(shown[i])
        length, width = v.t1[i] - v.t0[i], max(v.width[i], v.Fs/v.nfft) # (a bin at least; the box twice as wide)
        total = d.total/d.Fs
        return (v.freq[i] - width, v.freq[i] + width, (v.t0[i] - length)/total, (v.t1[i] + length)/total)
