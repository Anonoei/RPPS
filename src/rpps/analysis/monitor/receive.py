"""Which signals are received: a receiver each for those present that have a profile"""
from pysdrlib import units

from ...errors import OutOfMemory
from .. import settings
from ..signalfile import RECEIVED
from . import links
from .pace import Pace
from .tracks import ranked


def _channel(demod):
    """The width [Hz] of the channel a demod's receiver takes, None where it doesn't say"""
    from ...profile import info
    if demod.get("bw"):
        return demod["bw"]
    try:
        return info(demod["profile"], baud=demod.get("baud"), **demod.get("params", {})).requires["bw"]
    except Exception: # (the receiver says what is wrong with it)
        return None

class Receivers:
    """Starts and stops rp.profile.Receiver's signals. file: the monitor's SignalFile; tracks: its Tracks;
    tell(event, id, **info); max_signals: most at once (None: no limit); live: a radio's (the Pace limits too);
    learn(demod): told of each that gives something good"""
    def __init__(self, receiver, file, tracks, tell, learn, max_signals=None, stale=0.0, live=False):
        self.receiver, self.file, self.tracks, self.tell, self.learn = receiver, file, tracks, tell, learn
        self.max_signals, self.stale, self.live = max_signals, stale, live
        self.pace = Pace()
        self.names = {} # id: its name for people
        self._widths = {} # `_width`'s

    def keep_pace(self, now):
        """now: the clock [s]"""
        # (a file's signals drop nothing: only memory prunes them)
        dropped = {k: self.receiver.status[k].get("dropped", 0)/self.receiver.Fs for k, _ in self.tracks.running()}
        if self.pace.check(now, dropped, short=self.receiver.short):
            for _, track in self.tracks.here(): # (what still waits is said again)
                if track.demod is None:
                    track.told = False

    def follow(self, position, backlog, entry):
        """Make what runs what is present, as the file says -> the packets of those stopped"""
        want = {k: d for k, _ in self.tracks.here() if (e := entry(k)) is not None and (d := self.file.demod(e)) is not None}
        found = self._progress(position, want, entry)
        for key, track in self.tracks.running():
            if want.get(key) != track.demod:
                found += self.stop(key)
        limit = min((n for n in (self.max_signals, self.pace.cap) if n is not None), default=None)
        count = 0
        order = ranked(want, entry, first={k for k, _ in self.tracks.running()})
        if self.pace.losing in order: # (the one to go is the one that does not keep up, of its priority)
            order.remove(self.pace.losing)
            mine = entry(self.pace.losing).get("priority") or 0
            order.insert(sum((entry(k).get("priority") or 0) >= mine for k in order), self.pace.losing)
        for key in order:
            track, full = self.tracks[key], limit is not None and count >= limit
            if track.demod is not None:
                if not full:
                    count += 1
                    continue
                self.tell("pruned", key, **{**self.receiver.status[key], "why": self._why_full()})
                track.told = True
                found += self.stop(key)
            elif track.failed == want[key]:
                continue
            elif track.made and (other := self._received(key, want[key], entry)) is not None:
                if self._beside(entry(key), want[key]):
                    self._unname(key, other, want[key], entry)
                elif self.tracks[other].made and self._beside(entry(other), self.tracks[other].demod):
                    demod = self.tracks[other].demod
                    found += self.stop(other) # (this one is where it is: received from the next block)
                    self._unname(other, key, demod, entry)
                elif track.twin != other: # (said once, however often it comes and goes)
                    track.twin = other
                    self.tell("waiting", key, why=f"received already, as signal {other}")
            elif full:
                self._waits(key, track, self._why_full())
            elif not self.receiver.holds(want[key]):
                self._waits(key, track, "the memory free holds no more")
            else:
                found += self._start(key, track, want[key], position, backlog, entry)
                count += 1
        return found

    def _progress(self, position, want, entry):
        """Learn from those that give something; stop those that gave nothing good for too long"""
        found = []
        for key, track in self.tracks.running():
            st = self.receiver.status.get(key, {})
            if st.get("good"):
                self.learn(track.demod)
            good = st.get("good", 0) if st.get("messages") else st.get("bits", 0)
            if good > track.good:
                track.good, track.grew = good, position
            elif self.stale > 0 and position - track.grew >= self.stale and key in want and track.made \
                    and "pair" not in entry(key): # (the other direction of one received may be quiet for as long as it likes)
                self.tell("stalled", key, **st)
                found += self.stop(key)
                del want[key]
                entry(key).pop("demod", None) # (identified again)
                track.made, track.since = False, position
        return found

    def beside(self, entry):
        """[(demod, width, id)]: the other direction of each signal that is received well and shares its channel with it
        (its profile's link: "pairs", and a duplex of the same channel), as each profile to try there"""
        out = []
        for key, track in self.tracks.running():
            e, st = entry(key), self.receiver.status.get(key, {})
            if e is None or "pair" in e or not st.get("good"):
                continue
            said = links.of(track.demod["profile"])
            if not said["same"]:
                continue
            for other in said["pairs"]:
                d = {"profile": other, "offset": track.demod["offset"],
                     **{k: track.demod[k] for k in ("inverted_spectrum",) if k in track.demod}}
                out.append((d, self._width(d) or e["width"], key))
        return out

    def _received(self, key, demod, entry):
        """The id of a running receiver that is on this one's channel with its profile, None. (A box may be a fragment of
        its signal, far narrower: the channel is the profile's, where it says one)"""
        for k, track in self.tracks.running():
            o = track.demod
            width = self._width(o) or min(entry(key)["width"], entry(k)["width"])
            if o["profile"] == demod["profile"] and abs(o["offset"] - demod["offset"]) <= 0.5*width:
                return k
        return None

    def _beside(self, e, demod):
        """Whether a signal's box lies outside the channel its demod reads: it was named for what is beside it"""
        width = self._width(demod)
        return width is not None and abs(e["offset"] - demod["offset"]) > 0.5*width

    def _unname(self, key, other, demod, entry):
        """A signal whose answer was its neighbor's, which has it: no profile of its own"""
        why = f"what was read there is signal {other}'s {demod['profile']}, beside it"
        entry(key)["demod"] = {"profile": None, "solved": False, "unsolved": why}
        self.tell("identified", key, profile=None, unsolved=why)

    def covering(self):
        """-> covered(entry, profile=None): whether its signal lies in the channel a receiver is on now (`profile`: one
        of that profile), a piece of what that receives (identify is not asked about it while it does)"""
        on = [(track.demod["offset"], width, track.demod["profile"]) for _, track in self.tracks.running()
              if (width := self._width(track.demod)) is not None]
        return lambda e, profile=None: any(e["width"] <= width and abs(e["offset"] - offset) <= 0.5*width
                                           and profile in (None, name) for offset, width, name in on)

    def _width(self, demod):
        """`_channel`, worked out once a kind of demod (it reads the profile's file; this is asked every block)"""
        key = repr((demod["profile"], demod.get("baud"), demod.get("bw"), demod.get("params")))
        if key not in self._widths:
            self._widths[key] = _channel(demod)
        return self._widths[key]

    def _waits(self, key, track, why):
        if not track.told:
            track.told = True
            self.tell("waiting", key, why=why)

    def _why_full(self):
        cap = self.pace.cap
        if cap is not None and (self.max_signals is None or cap < self.max_signals):
            return f"memory holds {cap}" if self.pace.memory else f"the host keeps up with {cap}"
        return f"{self.max_signals} received already"

    def _start(self, key, track, demod, position, backlog, entry):
        found = []
        if key in self.receiver.status: # (received before: its end first, and what it came to)
            found = self.receiver.remove(key)
            self.count(entry)
        track.before = dict((entry(key) or {}).get("received", {}))
        back = backlog.since(max(track.since - int(settings.monitor.LEAD*self.receiver.Fs), position - settings.monitor.BACKLOG_SAMPLES, 0))
        try:
            self.receiver.add(key, demod, backlog=back)
        except OutOfMemory: # (it was taken since `holds` was asked)
            self._waits(key, track, "the memory free holds no more")
            return found
        track.demod, track.good, track.grew, track.told = demod, 0, position, False
        self.names[key] = f"{key} {units.format(((self.receiver.cf or 0.0) + demod['offset']), 'Hz', precision=4, prefix='M')} {demod['profile']}"
        self.tell("receiving", key, **self.receiver.status[key])
        return found

    def stop(self, key):
        self.tracks[key].demod = None
        out = self.receiver.remove(key, wait=not self.live)
        self.tell("stopped", key, **self.receiver.status[key])
        return out

    def failures(self):
        for key, track in self.tracks.running():
            st = self.receiver.status[key]
            if st["state"] == "failed":
                track.failed, track.demod = track.demod, None
                self.tell("failed", key, **st)

    def count(self, entry):
        """Each signal's `received`: what it had before its receiver, and what that has now"""
        for key, st in self.receiver.status.items():
            if (e := entry(key)) is not None:
                had = self.tracks[key].before
                e["received"] = {k: had.get(k, 0) + st.get(k, 0) for k in RECEIVED}
