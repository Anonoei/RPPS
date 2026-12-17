"""The stream: its survey into the signals file, and the file itself"""
import copy
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ... import _memory
from .. import settings
from ..signalfile import SignalFile
from ..survey.join import join_halves, together
from . import links
from .ask import Identifier
from .backlog import Backlog
from .receive import Receivers
from .spectrum import SpectrumLog
from .tracks import Tracks


def _skirt(box, other):
    """Whether `box`, which holds others, is only the skirt of `other`: on its center, and not much wider"""
    s = settings.monitor
    return box is not other and other.width < box.width <= s.SKIRT*other.width \
        and abs(box.mid - other.mid) <= s.CENTRED*other.width

def _clicks(boxes, Fs, rise):
    """The boxes that are clicks, not signals (a spike a few samples long, a switch, ignition noise: power spread over all
    the receiver passes): there only in bursts, and either standing little higher than the whole band does while they
    are on (`rise`: `Finder.band_rise`; what was found of it), or weak and over nearly the whole band, as one box or
    as several on at the same times and as strong (what is left of a click either side of a signal)"""
    s = settings.monitor
    weak = [b for b in boxes if getattr(b, "bursts", None) and b.snr < s.CLICK_DB]
    out = []
    for b in boxes:
        if getattr(b, "bursts", None) and b.over is None: # (one standing on another has its SNR over that, not the floor)
            up = rise(b.bursts)
            if up >= s.CLICK_RISE and 10**(b.snr/10) <= up*10**(s.CLICK_OVER/10):
                out.append(b)
    for w in weak:
        if any(w is b for b in out):
            continue
        group = [b for b in weak if abs(b.snr - w.snr) <= s.CLICK_ALIKE and together(w.bursts, b.bursts)]
        if max(b.hi for b in group) - min(b.lo for b in group) >= s.CLICK_SPAN*Fs \
                and sum(b.width for b in group) >= s.CLICK_FILL*Fs:
            out += [b for b in group if not any(b is o for o in out)]
    return out

def _sides(boxes):
    """`boxes` with a strong burst's side lines in it: one whose spectrum is lines with deep gaps (a periodic burst, in
    fine bins) comes as several boxes, the far weaker beside the strong one and on just when it is. That one then spans
    them all"""
    s = settings.monitor
    out, gone = list(boxes), set()
    bursts = sorted((b for b in boxes if b.bursts), key=lambda b: -b.snr)
    for a in bursts:
        if id(a) in gone:
            continue
        sides = [b for b in bursts if b is not a and id(b) not in gone and a.snr - b.snr >= s.SIDE_DB
                 and max(a.lo, b.lo) - min(a.hi, b.hi) <= a.width and together(a.bursts, b.bursts)]
        if sides:
            wide = copy.copy(a) # (the finder keeps its own)
            wide.lo, wide.hi = min(b.lo for b in (a, *sides)), max(b.hi for b in (a, *sides))
            wide.mid, wide.width = 0.5*(wide.lo + wide.hi), wide.hi - wide.lo
            out[next(i for i, b in enumerate(out) if b is a)] = wide
            gone.update(map(id, sides))
    return [b for b in out if id(b) not in gone]

def survey_nfft(Fs):
    """The FFT size of a live survey of a stream at `Fs`: `settings.monitor.NFFT`, or more where the bins would be wider than BIN_HZ,
    as many as MAX_NFFT (what `rpps monitor` and `rpps survey --watch` use)"""
    s = settings.monitor
    return min(s.MAX_NFFT, max(s.NFFT, 2**math.ceil(math.log2(Fs/s.BIN_HZ))))


def _channels(cf, Fs, identify):
    """The fixed carriers the stream holds (rp.profile.channels), of the profiles `identify`'s paths and tags leave"""
    from ... import _config, profile
    paths, tags = identify.get("paths"), identify.get("tags")
    with _config.selecting(_config.KEEP if paths is None else paths, _config.KEEP if tags is None else tags):
        return profile.channels(cf, Fs)

def _summary_of(file, key, info):
    """What signal `key` of `file` was identified as in one line (rpps.profile.describe), or None"""
    from ...profile.describe import of_signal
    e = dict(next((s for s in (file.signals if file is not None else ()) if s["id"] == key), {}))
    if (e.get("demod") or {}).get("profile") != info.get("profile"):
        e["demod"] = {"profile": info.get("profile")}
    return of_signal(e, (file.source["cf"] if file is not None else 0.0) or 0.0)

class Monitor:
    """Follow a stream (see rpps.analysis.monitor)

    Fs, cf: the stream's; out: the directory written; live: a radio; jobs: signals identified at once (None: 2, a
    radio's 1: each more takes samples from a radio that runs near what the host reads); max_signals: most
    received at once (None: no limit); hold, capture, stale: seconds (None: settings.monitor); backlog: seconds of
    samples held (None: capture, LEAD and a margin, more when live); packets: `feed` gives the signals' capture packets;
    report(event, id, info): as things happen ("appeared", "burst": a stretch a signal that comes and goes was on, "from",
    "to" [s], "offset", "width", "identified", "receiving", "stopped", "gone", "stalled",
    "failed", "waiting", "pruned"); identify: more of rp.analysis.identify.signals' arguments (blind: False unless
    given); gpu: receive signals of one profile together on a GPU where they can be (rp.profile.Receiver); keep: also write each
    signal's channel samples into out/captures/<id>.sigmf as it is taken to be identified, for looking into it afterwards
    (its entry's `capture` says which; settings.monitor.KEEP_SAMPLES of it, KEEP_SIGNALS signals); spectrum: also write the
    stream's spectrum into out/spectrum.jsonl, for a display (monitor.spectrum); band: (low, high) [Hz from the center; None:
    open at that side], the survey's signals kept to those centered in it (what the survey finds beside it still counts as
    a neighbor; a Region's time is not used: the finder's seconds are of the frames it made, which a gap in the stream
    leaves behind the stream's)"""
    def __init__(self, Fs, out, cf=0.0, live=False, jobs=None, max_signals=None, hold=None, capture=None, stale=None,
                 backlog=None, packets=False, report=None, identify=None, gpu=False, keep=False, spectrum=False, band=None):
        from ...profile import Receiver
        from ..survey import Finder, Region
        s = settings.monitor
        self.Fs, self.cf, self.live = float(Fs), float(cf or 0.0), bool(live)
        self.hold = s.HOLD if hold is None else float(hold)
        self._hold_given = hold is not None
        self.capture = s.CAPTURE if capture is None else float(capture)
        # (identify takes `capture` seconds, cut to the signal; a receiver is given what came before it, as much as settings.monitor.BACKLOG_SAMPLES)
        seconds = self.capture + s.MARGIN + min(s.LEAD + (s.LIVE_MARGIN if live else 0.0), s.BACKLOG_SAMPLES/self.Fs) if backlog is None else float(backlog)
        self.out, self.report = Path(out), report
        self.band = None if band is None else Region(*band)
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out/"signals.json"
        self.file = SignalFile({"file": "stream", "Fs": self.Fs, "cf": self.cf}, path=None)
        self.file.path = path
        if path.exists(): # (an earlier run's: what it knows is taken up again)
            self.file.signals = SignalFile.load(path).signals
        self._written, self._stamp = None, None # (what the file last said, and its time then)
        self._broken = False                    # (it can't be read: being edited)
        self._index = (None, 0, {})             # `_entry`'s
        nfft = survey_nfft(self.Fs)
        self._bursts = {}    # id -> its newest stretches on
        self._bursty = set() # ids seen to come and go
        self._seen = 0.0     # where the last look for bursts ended [s]
        self.finder = Finder(self.Fs, nfft=nfft, cf=self.cf, frames=max(32, min(256, int(self.Fs/nfft/2))),
                             hold=0.0) # (signals are held here, by id)
        self._need = min(self.finder.need(), max(s.SURVEY_SAMPLES, nfft)) # (a look reads this much: the window is filled over several)
        self._spectrum = SpectrumLog(self.out/"spectrum.jsonl") if spectrum else None
        self._drawn = -np.inf   # where its last row ends
        self.receiver = Receiver(self.Fs, cf=self.cf, out=self.out, packets=packets, drop=live, gpu=gpu)
        self.position = 0
        self.clock = time.monotonic
        self.tracks = Tracks()
        self.backlog = Backlog(seconds*self.Fs, fill=s.FILL*self.Fs)
        jobs = (1 if live else 2) if jobs is None else jobs
        self.identifier = Identifier(self.file, self.tracks, self._tell, self.Fs, self.cf, self.capture, jobs,
                                     {"blind": False, **(identify or {})}, # (the blind tools: only when asked for)
                                     nice=s.NICE if live else 0, live=self.live,
                                     keep=self.out/"captures" if keep else None,
                                     channels=_channels(self.cf, self.Fs, identify or {}))
        stale = s.STALE if stale is None else float(stale)
        self.receivers = Receivers(self.receiver, self.file, self.tracks, self._tell, self.identifier.learn,
                                   max_signals=max_signals, stale=stale*self.Fs, live=self.live)
        self._updated = -np.inf # where the survey was last looked at
        self._reached = 0         # where the samples it last saw end
        self._unseen = []       # blocks the survey has not had
        self._unseen_n, self._skipped = 0, False
        self._regained = False  # (`regain`)
        self._framed = 0        # the survey's frames at the spectrum's last row
        self._pending = None    # the survey being made in its thread
        self._thread = ThreadPoolExecutor(1, "rpps-survey") # (the survey is made apart from the stream, at any rate; a file's is waited for)
        self._save()

    # ---- the stream

    def feed(self, samples, start=None):
        """The next block -> [(id, [capture packets])] that have come. start: the stream index of samples[0] (a source's
        `meta.pos`; None: right after the last), so that what a radio lost is a gap and not a splice"""
        x = np.asarray(samples, np.complex64)
        self._unseen.append(x)
        self._unseen_n += len(x)
        while len(self._unseen) > 1 and self._unseen_n - len(self._unseen[0]) >= self._need: # (the older would not be held)
            self._unseen_n -= len(self._unseen.pop(0))
            self._skipped = True
        look = self._survey()
        # (identify and the receivers each block: bursts are short)
        ids = self.identifier
        ids.answers(self.position, self._entry) # (what is done first: its process is free for the next)
        covered = self.receivers.covering()
        ids.ask_channels(self.position, self.backlog, covered, beside=self.receivers.beside(self._entry))
        if self.live:
            ids.ask(self.position, self.backlog, self._entry, covered=covered)
        else: # (a file waits: nothing due at this block is left behind)
            ids.finish(self.position, self.backlog, self._entry, covered=covered)
        for demod, width, cut, of in ids.channel_answers(wait=not self.live):
            self._on_channel(demod, width, cut, of)
        self.receivers.keep_pace(self.clock())
        found = self.receivers.follow(self.position, self.backlog, self._entry)
        found += self.receiver.feed(x, start=start)
        self.position = self.receiver.position
        self.backlog.add(x, self.position - len(x))
        self.receivers.failures()
        _memory.release() # (blocks freed by several threads stay the allocator's: hours of them are gigabytes)
        if look:
            self._save()
        return found

    def regain(self):
        """The radio's gain changed here: the survey starts its floor again with the samples fed from now on (those
        before are at another level, which reads as a signal over the whole band)"""
        self._unseen, self._unseen_n, self._skipped, self._regained = [], 0, False, True

    def _survey(self):
        """Take up a survey that has finished, and start one when it is time -> whether the file was looked at. A live wide
        stream's survey runs in a thread of its own (the stream is not stood still for it); a file's is waited for"""
        looked = self._survey_done(wait=False)
        if self.position - self._updated < settings.monitor.PERIOD*self.Fs or self._pending is not None:
            return looked
        self._edited() # (a step's boxes cost, as the file's checks do: only for a look)
        seen = np.concatenate(self._unseen)
        if self._skipped or len(seen) > self._need:
            seen = seen[-self._need:]
            self.finder.gap()
        self._reached = self.position + len(self._unseen[-1]) # (where the samples seen end: the last is of the block being fed)
        self._unseen, self._unseen_n, self._skipped = [], 0, False
        if self._regained: # (here, no step is running)
            self.finder.refloor()
            self._regained = False
        self._pending, self._updated = self._thread.submit(self.finder.step, seen), self.position
        if not self.live: # (a file: what the survey finds does not depend on how fast the machine is)
            return self._survey_done() or looked
        return looked

    def _survey_done(self, wait=True):
        """Take up the survey made, if it is (wait: it is waited for) -> whether the file was looked at"""
        if self._pending is None or not (wait or self._pending.done()):
            return False
        sv, self._pending = self._pending.result(), None
        if sv is None:
            return False
        self._look(sv)
        return True

    def close(self, finish=None):
        """The end. finish (default: a file's True, a radio's False): what was not identified yet is, from what is held,
        and the receivers read all they were given. False stops at once: identify's processes end, and the receivers have
        settings.monitor.STOP seconds"""
        finish = not self.live if finish is None else finish
        found = []
        self._thread.shutdown(wait=True)
        if finish:
            self.identifier.finish(self.position, self.backlog, self._entry, settled=False, covered=self.receivers.covering())
            found += self.receivers.follow(self.position, self.backlog, self._entry)
        self.identifier.close(wait=finish)
        found += self.receiver.close(None if finish else settings.monitor.STOP)
        self.receivers.failures()
        self._edited()
        self.receivers.count(self._entry)
        self._written = None # (the counts too, whether or not what it says has changed)
        self._save()
        return found

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    @property
    def status(self):
        """{id: its receiver's status} (rp.profile.Receiver.status)"""
        return self.receiver.status

    @property
    def present(self):
        """The signals there now, [{"id", "offset" (from the center) [Hz], "width" [Hz], "profile" (None until identified),
        "receiving"}]: what a display of the spectrum marks"""
        here = {k for k, _ in self.tracks.here()}
        return [{"id": e["id"], "offset": e["offset"], "width": e["width"], "profile": (e.get("demod") or {}).get("profile"),
                 "receiving": self.tracks[e["id"]].demod is not None} for e in self.file.signals if e["id"] in here]

    @property
    def names(self):
        """{id: its name for people} of those received"""
        return self.receivers.names

    # ---- the survey

    def _holds(self, e, track):
        """Seconds signal `e` stays when it is not found again: the hold given, or by how its profile's link says it is on
        (settings.monitor.HOLD_BY, the longest where it may be several), longer for one that keeps coming back"""
        if self._hold_given:
            return self.hold
        s = settings.monitor
        profile = (e.get("demod") or {}).get("profile")
        usual = max((s.HOLD_BY[x] for x in links.of(profile)["emission"]), default=self.hold) if profile else self.hold
        return max(usual, min(usual*2**track.flaps, s.FLAP_HOLD))

    def _with_pairs(self):
        """A signal that is the other direction of another, on its channel, is there while that one is: no box is its own"""
        for e in self.file.signals:
            if "pair" not in e:
                continue
            if self._entry(e["pair"]) is None: # (that one is gone from the file: this one is on its own)
                del e["pair"]
            elif (of := self.tracks.get(e["pair"])) is not None and of.seen is not None:
                track = self.tracks[e["id"]]
                track.seen = of.seen if track.seen is None else max(track.seen, of.seen)

    def _look(self, sv):
        """The survey into the file; what appeared and what is gone"""
        now, s = self.position, settings.monitor
        if self._spectrum is not None and now - self._drawn >= s.SPECTRUM_EVERY*self.Fs:
            self._drawn = now
            # (a row is of the frames since the last one: a waterfall of them is not smeared over the survey's window)
            self._spectrum.add(self._reached/self.Fs, *self.finder.spectrum(s.SPECTRUM_BINS, last=self.finder.made - self._framed))
            self._framed = self.finder.made
        remember = max(s.REMEMBER, self.hold)*self.Fs
        keep = {k for k, t in self.tracks.items() if t.seen is not None and now - t.seen <= remember}
        clicks = {id(b) for b in _clicks(sv, self.Fs, self.finder.band_rise)}
        boxes = join_halves([b for b in _sides(sv) if not (id(b) in clicks or b.holds and any(_skirt(b, o) for o in sv))])
        if self.band is not None:
            boxes = self.band.of(boxes)
        self.file.update(boxes, near=True, keep=keep) # (one back after a while has its id)
        for key in self.file.found:
            self.tracks[key].seen = now
        self._with_pairs()
        here = set()
        for e in self.file.signals:
            track = self.tracks.get(e["id"])
            if track is None or track.seen is None or now - track.seen > self._holds(e, track)*self.Fs:
                continue
            here.add(e["id"])
            # (weak, or merged into a neighbor's box: not boxed, and still on)
            level = self.finder.level(e["offset"], e["width"])
            if level is not None and level >= s.KEEP_DB:
                track.seen = now
        for key in here:
            looks = self.tracks[key].looks
            looks.append((now, key in self.file.found))
            while looks[0][0] < now - self.capture*self.Fs:
                looks.pop(0)
        for key in sorted(here):
            if self.tracks[key].since is None:
                track = self.tracks[key]
                soon = track.left is not None and now - track.left < s.FLAP*self.Fs
                track.flaps = min(track.flaps + 1, 16) if soon else 0
                track.since = now
                e = self._entry(key)
                self._tell("appeared", key, offset=e["offset"], width=e["width"], snr=e.get("snr"))
        self._report_bursts(boxes)
        for key in sorted(k for k, _ in self.tracks.here() if k not in here):
            self.tracks[key].gone()
            self.tracks[key].left = now
            self._tell("gone", key)

    def _report_bursts(self, boxes):
        """"burst" for each stretch a signal was on, "from" and "to" [s of the stream] and its band then ("offset",
        "width"): what "appeared" and "gone" (when it was noticed, and given up) do not say. One still on, or seen by
        more than one look, is told again with the same "from" as it grows"""
        finder = self.finder
        if not finder.made:
            return
        entries = [e for e in self.file.signals if e["id"] in self.file.found]
        # (the finder's seconds are of the frames it made: the newest ends where the samples the look took do)
        ahead = self._reached/self.Fs - finder.made*finder.hop/self.Fs
        same = 2*finder.nfft/self.Fs # (stretches this near are one)
        newest = self._reached/self.Fs
        start_of_look = max(newest - min(finder.made, finder.frames)*finder.hop/self.Fs, 0.0)
        before, self._seen = self._seen, newest # (the stream between two looks may not have been read)
        for box in boxes:
            if not entries:
                continue
            of = max(entries, key=lambda e: min(box.mid + box.width/2, e["offset"] + e["width"]/2)
                                            - max(box.mid - box.width/2, e["offset"] - e["width"]/2))
            if abs(of["offset"] - box.mid) > 0.5*(of["width"] + box.width):
                continue
            key = of["id"]
            kept = self._bursts.setdefault(key, deque(maxlen=settings.monitor.BURSTS))
            if box.bursts:
                stretches = [(max(t0 + ahead, 0.0), max(t1 + ahead, 0.0)) for t0, t1 in box.bursts]
            else: # on all the look
                stretches = [(start_of_look, newest)]
            grown = []
            for start, end in stretches:
                was = next((b for b in kept if (start <= b["to"] + same and end >= b["from"] - same)
                            or (start <= start_of_look + same and b["to"] >= before - same)), None) # (on across what was not read)
                if was is None:
                    was = {"from": start, "to": end, "offset": box.mid, "width": box.width}
                    kept.append(was)
                elif end > was["to"] + same or box.width > 1.1*was["width"]:
                    was["to"] = max(was["to"], end)
                    if box.width > was["width"]:
                        was.update(offset=box.mid, width=box.width)
                else:
                    continue
                grown.append(was)
            if box.bursts and len(kept) >= 2 and box.snr >= settings.monitor.BURST_SNR \
                    and (track := self.tracks.get(key)) is not None: # (twice: a single blip is not asked about)
                start, end = stretches[-1]
                track.blip = int(end*self.Fs)
                if end - start >= settings.monitor.BURST_LEAST:
                    track.burst = (int(start*self.Fs), int(end*self.Fs))
            # Only one that comes and goes is told of: its stretches until then, then each as it grows
            if box.bursts and key not in self._bursty:
                self._bursty.add(key)
                grown = list(kept)
            if key in self._bursty:
                for was in grown:
                    self._tell("burst", key, **was)

    def _on_channel(self, demod, width, cut=None, of=None):
        """A profile read its fixed channel: that channel is one signal. It takes the id of what the survey had there
        (the lowest, of those with no demod; the others were pieces of it), or one of its own. of: it read the other
        direction of that signal, on its channel: a signal of its own, there while that one is"""
        offset, now = demod["offset"], self.position
        here = [e for e in self.file.signals if abs(e["offset"] - offset) <= 0.5*width and e["width"] <= width]
        mine = [e for e in here if (e.get("demod") or {}).get("profile") == demod["profile"]]
        if any(e.get("skip") for e in here) or of is not None and self._entry(of) is None:
            return
        free = [e for e in here if not (e.get("demod") or {}).get("profile")] if of is None else []
        if mine:
            e = mine[0]
        else:
            if free:
                e = min(free, key=lambda e: e["id"])
                e.update(offset=offset, width=width, demod={**demod, "solved": True})
            else:
                e = self.file.add(offset, width, demod={**demod, "solved": True}, **({} if of is None else {"pair": of}))
            self.tracks[e["id"]].made = True
        self.identifier.hold(e["id"], e, cut)
        for other in free:
            if other is not e and not other.get("received"):
                if self.tracks[other["id"]].since is not None:
                    self._tell("gone", other["id"])
                del self.tracks[other["id"]]
                self.file.signals = [s for s in self.file.signals if s is not other]
        track = self.tracks[e["id"]]
        track.seen = now
        if track.since is None: # (its receiver starts with what the trial read)
            track.since = max(now - int(settings.monitor.CHANNEL_CAPTURE*self.Fs), 0)
            self._tell("appeared", e["id"], offset=offset, width=width, snr=e.get("snr"))
        if not mine:
            self._tell("identified", e["id"], profile=demod["profile"], unsolved=None, known=True)
        self._save()

    # ---- the file

    def _entry(self, key):
        """The file's entry of a signal, None. (Asked of every signal present at every block: not searched for each time.
        The file's list is made anew by an update, and grows by a split)"""
        signals = self.file.signals
        if self._index[0] is not signals or self._index[1] != len(signals):
            self._index = (signals, len(signals), {s["id"]: s for s in signals})
        return self._index[2].get(key)

    def _tell(self, event, key, **info):
        if event == "identified" and info.get("profile") and (plan := links.of(info["profile"])["plan"]):
            info["plan"] = plan # (its bursts are where the other direction says: what reads that)
        if event == "identified" and (said := _summary_of(getattr(self, "file", None), key, info)):
            info["summary"] = said
        if self.report is not None:
            self.report(event, key, {"time": self.position/self.Fs, **info})

    def _edited(self):
        """Take up the file's edits"""
        try:
            if self.file.path.stat().st_mtime_ns == self._stamp:
                return
            new = SignalFile.load(self.file.path)
        except FileNotFoundError: # (taken away: written again)
            self._written = None
            return
        except (OSError, ValueError) as e: # (being edited: what is known stays)
            if not self._broken:
                self._broken = True
                self._tell("failed", None, why=str(e))
            return
        self._broken = False
        old = {s["id"]: s.get("demod") for s in self.file.signals}
        counts = {s["id"]: s["received"] for s in self.file.signals if "received" in s}
        for s in new.signals:
            if s["id"] in counts: # (this one's counts are the newer)
                s["received"] = counts[s["id"]]
            if s.get("demod") != old.get(s["id"]) and s["id"] in self.tracks: # (written by hand)
                self.tracks[s["id"]].made = False
        self.file.signals = new.signals
        self._stamp, self._written = self.file.path.stat().st_mtime_ns, self._says()

    def _says(self):
        return [{k: s.get(k) for k in ("id", "demod", "skip", "priority")} for s in self.file.signals]

    def _save(self):
        """Write the file when what it says has changed (not for measurements alone: an editor keeps its place)"""
        says = self._says()
        if says == self._written or self._broken:
            return
        if self._written is not None and self.file.path.stat().st_mtime_ns != self._stamp:
            return # (edited since: read first)
        self.receivers.count(self._entry)
        self.file.save()
        self._stamp, self._written = self.file.path.stat().st_mtime_ns, says
