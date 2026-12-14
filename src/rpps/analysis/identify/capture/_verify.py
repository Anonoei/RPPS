"""Shipped profiles of a fixed rate that verify on a signal (rpps.analysis.identify.capture)"""
import numpy as np
from pysdrlib import units
from .... import events
from ... import settings
from ._result import FOUND, GUESS, SignalID, UNSOLVED

class _Shipped:
    """The shipped profiles of a fixed rate that verify on a signal of `source` (_framed.shipped), each signal's worked
    out once: the chains ask before their blind tools, `_named` at the end"""
    def __init__(self, source, samples=2**22):
        self.source, self.samples = source, samples
        self._synced = {}
        self._x, self._found, self._spectra = None, {}, {} # (the spectra: shared by the signals, boxes.centre_band)
        self._done = {} # Each profile's run on a band (_framed.shipped): another box on the same band gives the same
        self._burst_named, self._inventory = {}, {} # What the burst tooling made of each box, and its inventory
        self.unknown = {} # box -> what was seen of bursts no profile names: their header, their time plan
        self._clean = set() # Signals a linear chain locked onto cleanly

    def clean(self, sig):
        """A linear chain holds `sig` cleanly: it is that carrier, so no profile taking a channel far wider than its box
        (settings.framed.WIDER) is tried on it"""
        self._clean.add((sig.mid, sig.width))

    def __call__(self, sig):
        """[] too where the signal has no band of its own, or the source can't be looked at from its start. A signal
        that holds others (a pedestal: a transponder's floor, or a signal the survey took apart: OFDM's carriers) is
        tried too: a profile's own checks name it or none does"""
        if sig is None or not getattr(sig, "width", None) or not hasattr(self.source, "peek"):
            return []
        key = (sig.mid, sig.width)
        if key not in self._found:
            if self._x is None:
                try:
                    self._x = np.asarray(self.source.peek(self.samples))
                except Exception:
                    return []
            from ._framed import shipped
            events.emit("trying", "shipped profiles of a fixed rate")
            self._synced[key] = []
            self._found[key] = shipped(self._x, float(self.source.Fs), sig.mid, sig.width, budget=self.samples,
                                       spectra=self._spectra, cf=getattr(self.source, "cf", None) or None,
                                       widest=settings.framed.WIDER*sig.width if key in self._clean else None,
                                       synced=self._synced[key], done=self._done)
        return self._found[key]

    def bursts(self, sig):
        """Where nothing else names `sig`: the burst tooling (rpps.analysis.burst) on the capture, the group of bursts that
        sit in the box tried (`trial`), its shipped profile named when a check of it passes or a frame is found in most
        bursts: [(name, params, evidence)] as `__call__` gives, [] if none"""
        if sig is None or getattr(sig, "holds", 0) or not getattr(sig, "width", None) or not hasattr(self.source, "peek"):
            return []
        key = (sig.mid, sig.width)
        if key in self._burst_named:
            return self._burst_named[key]
        self._burst_named[key] = []
        from ... import burst
        try:
            if self._x is None:
                self._x = np.asarray(self.source.peek(self.samples))
            cf = float(getattr(self.source, "cf", 0.0) or 0.0)
            # (frames as long as 1/width where the box is narrower than the default frame's bins)
            Fs = float(self.source.Fs)
            nfft = burst.inventory.frame_for(Fs, sig.width)
            if nfft not in self._inventory:
                events.emit("trying", "bursts of the capture")
                inv = burst.find(self._x, Fs, cf, **({} if nfft is None else {"nfft": nfft}))
                self._inventory[nfft] = (inv, inv.groups())
            inv, groups = self._inventory[nfft]
            where = cf + sig.mid
            mine = [g for g in groups if min(abs(np.asarray(g.channels) - where)) <= max(sig.width, g.width)]
            if not mine:
                return []
            g = max(mine, key=len)
            t = burst.trial(g, self._x, profiles="named")
        except Exception:
            return []
        if not t.named:
            if seen := _unknown(g, t):
                self.unknown[key] = seen
            return []
        name, params, a, b, n = next(q for q in t.profiles if q[0] == t.named)
        ev = {"at": float(g.channels[int(np.argmin(np.abs(np.asarray(g.channels) - where)))] - cf), "width": float(g.width),
              "inverted": False, "checks": {"bursts": (a, b)} if a or b else {}}
        if not ev["checks"]:
            ev["syncs"] = (name, n)
        self._burst_named[key] = [(name, params, ev)]
        return self._burst_named[key]

    def synced(self, sig):
        """Where nothing verifies on `sig` (asked first): the profiles whose sync word is found on it again and again"""
        return [] if self(sig) else self._synced.get((sig.mid, sig.width), [])

def _unknown(group, t):
    """What bursts no shipped profile names say of themselves: the sync word they repeat (linear: trial's header;
    else the bits they share) and the time plan their starts hold (rpps.analysis.burst.learn_plan); "" where neither"""
    from ... import burst
    said = []
    for h in t.header:
        every = f", every {h['period']} symbols" if h["period"] else ""
        word = "".join(map(str, h["steps"][:48])) + ("..." if len(h["steps"]) > 48 else "")
        said.append(f"sync word of {len(h['steps']) + 1} symbols{every} (turns in 1/{h['order']}: {word})")
    if t.sync_word is not None:
        word = "".join(map(str, t.sync_word[:48])) + ("..." if len(t.sync_word) > 48 else "")
        said.append(f"sync word of {len(t.sync_word)} bits: {word}")
    try:
        plan = burst.learn_plan(group.records()).plan
        said.append(f"time plan: {plan}")
    except Exception: # (no frame period holds)
        pass
    return "; ".join(said)

def _named(look, profs):
    """Each profile no definition named, tried against the shipped profiles of a fixed rate its box may be (`look`, a
    _Shipped: each on its own channel, named when its own checks verify): a new profile from its channel step on, the
    one whose checks verified named (the linear chain's reading as a note)"""
    todo = [k for k, p in enumerate(profs) if not p.profile_name]
    for k in todo:
        p = profs[k]
        try:
            got = look(p.signal) or look.synced(p.signal) or look.bursts(p.signal)
        except Exception as e:
            p.add("profile", "the shipped profiles of a fixed rate", UNSOLVED, note=f"{type(e).__name__}: {e}")
            continue
        if not got:
            if seen := look.unknown.get((p.signal.mid, p.signal.width)):
                p.add("profile", "bursts no shipped profile names", GUESS, note=seen)
            continue
        name, params, ev = got[0]
        import copy
        sig = copy.copy(p.signal) # (the band the profile decoded, which the box may be a piece of)
        sig.mid, sig.width = float(ev["at"]), float(ev["width"])
        sig.lo, sig.hi = sig.mid - sig.width/2, sig.mid + sig.width/2
        q = SignalID(p.name, sig)
        q.symbols, q.det, q.fec = p.symbols, p.det, p.fec
        q.steps = [st for st in p.steps if st.kind in ("channel", "box", "split")][:3] or p.steps[:1]
        checked = ", ".join(f"{s} {ps}/{ps + fs}" for s, (ps, fs) in sorted(ev["checks"].items()))
        others = [t[0] for t in got[1:]]
        did = "verifies" if "syncs" not in ev else "finds its sync word"
        q.add("profile", f"{name}: its own receive, from the capture's samples, {did} ({units.format(sig.mid, 'Hz', precision=4, prefix='M', sign=True)}, "
                         f"{units.format(sig.width, 'Hz', precision=0, prefix='k')}: the band it decoded; the box {units.format(p.signal.mid, 'Hz', precision=4, prefix='M', sign=True)}, "
                         f"{units.format(p.signal.width, 'Hz', precision=0, prefix='k')})", FOUND if "syncs" not in ev else GUESS,
              candidates=[(t, 0.0, 0.0) for t in others],
              note=(f"checks passed: {checked}" if "syncs" not in ev else
                    f"no check of its passes or fails often enough to say: {ev['syncs'][0]} found {ev['syncs'][1]} frames") + (f"; the linear chain read: {p.unsolved.kind}: {p.unsolved.what}"
                                                   if p.unsolved is not None else ""))
        q.profile_name, q.profile_params = name, params
        q.inverted = ev["inverted"]
        if q.inverted:
            q.add("spectrum", "inverted: the profile's sync word is found with it turned over")
        profs[k] = q
    return profs
