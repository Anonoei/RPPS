"""A stream followed: its signals surveyed as it goes, identified in the background, and received

    with rp.analysis.Monitor(Fs, "out", cf=cf, live=True) as mon:   # `rpps monitor`
        for block in device(65536):
            mon.feed(block.data)

The survey is a spectrum.boxes.Finder over about half a second, stepped once a look (settings.monitor.PERIOD). A signal there for `capture` seconds, found again in most
looks of the last `capture` (settings.monitor.PRESENT: not one only held since a momentary box), is identified, in a
process of its own, from the samples held, again after a while if no profile was found (settings.monitor.TRIES). Before
that, and whenever another is first received, the profiles already received are tried on it, in another process:
one that reads it takes it
(settings.monitor.TRIAL_GOOD); found, its receiver (rp.profile.Receiver) starts from a little before where
the signal was first seen (settings.monitor.LEAD), as far back as the samples are held. A signal seen stays while the survey finds it or its band is above the floor (settings.monitor.KEEP_DB);
one gone for `hold` seconds has its receiver stopped, and takes it up again when it returns, under the same id
(settings.monitor.REMEMBER for one with no answer yet). One that gives nothing good for `stale` seconds is identified again (its mode may have changed).

out/signals.json (rp.analysis.SignalFile) is the state, and is read again when it is edited: `skip` leaves a signal
alone, a `demod` written by hand is used and never replaced. Beside it each signal's folder, as `rpps rx` writes.

live=False (a file): `feed` waits for what it asks identify, so nothing is missed and the machine's speed changes
nothing. live=True: it does not wait, and a receiver that is behind loses blocks. Processes start by forkserver where there
is one, else spawn (a script needs its `if __name__ == "__main__"` guard).
"""
import multiprocessing
import os
import signal
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import settings
from .signalfile import RECEIVED, SignalFile, _same

def _start(paths, effort):
    """An identify process: the config paths and effort of the one that made it"""
    signal.signal(signal.SIGINT, signal.SIG_IGN) # (Ctrl-C is the parent's: it closes the processes)
    import rpps as rp
    for d in paths:
        rp.add_config_path(d)
    rp.set_effort(effort)

def _ready():
    from . import identify # noqa: F401

def _identify(entry, samples, Fs, cf, kw):
    """One signal of the samples -> the signals file's entries for it (split carriers: several)"""
    from ..source import Memory
    f = SignalFile({"file": "stream", "Fs": Fs, "cf": cf}, [entry])
    f.identify(source=Memory(samples, Fs=Fs, cf=cf), save=False, jobs=1, **kw)
    return f.signals

def _try(offset, samples, Fs, cf, known):
    """The first of the demods `known` that reads the signal at `offset` of the samples, there; None"""
    from ..profile import Decoder
    for d in known:
        d = {**d, "offset": offset}
        try:
            dec = Decoder.from_demod(d, Fs, cf=cf)
            msgs = dec.feed(samples) + dec.close()
        except Exception: # (one that can't read here is not this signal's: identify says what is)
            continue
        good = sum(m.crc_ok is not False for m in msgs)
        if good >= settings.monitor.TRIAL_GOOD and good > len(msgs) - good:
            return d
    return None

def _skirt(box, other):
    """Whether `box`, which holds others, is only the skirt of `other`: on its centre, and not much wider"""
    s = settings.monitor
    return box is not other and other.width < box.width <= s.SKIRT*other.width \
        and abs(box.mid - other.mid) <= s.CENTRED*other.width

class Monitor:
    """Follow a stream (see the module)

    Fs, cf: the stream's; out: the directory written; jobs: signals identified at once; max_signals: most received at
    once (None: no limit), the strongest first; hold, capture, stale: seconds (None: settings.monitor); backlog: seconds
    of samples held (None: capture, settings.monitor.LEAD and a margin, more when live); packets: `feed` gives the signals' capture packets;
    report(event, id, info): as things happen ("appeared", "identified", "receiving", "gone", "stalled", "failed",
    "waiting"); identify: more of rp.analysis.identify.signals' arguments (blind: False unless given)"""
    def __init__(self, Fs, out, cf=0.0, live=False, jobs=2, max_signals=None, hold=None, capture=None, stale=None,
                 backlog=None, packets=False, report=None, identify=None):
        from .. import _config
        from .._config import current
        from .._effort import level
        from ..profile import Receiver
        from .spectrum.boxes import Finder
        s = settings.monitor
        self.Fs, self.cf, self.live = float(Fs), float(cf or 0.0), bool(live)
        self.hold = s.HOLD if hold is None else float(hold)
        self.capture = s.CAPTURE if capture is None else float(capture)
        self.stale = s.STALE if stale is None else float(stale)
        seconds = self.capture + s.LEAD + (s.LIVE_MARGIN if live else s.MARGIN) if backlog is None else float(backlog)
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.jobs, self.max_signals, self.report = int(jobs), max_signals, report
        self.identify = {"blind": False, **(identify or {})} # (the blind tools: only when asked for)
        path = self.out/"signals.json"
        self.file = SignalFile({"file": "stream", "Fs": self.Fs, "cf": self.cf}, path=None)
        self.file.path = path
        if path.exists(): # (an earlier run's: what it knows is taken up again)
            self.file.signals = SignalFile.load(path).signals
        self._written, self._stamp = None, None # (what the file last said, and its time then)
        self.finder = Finder(self.Fs, nfft=s.NFFT, cf=self.cf, frames=max(32, min(256, int(self.Fs/s.NFFT/2))),
                             hold=0.0) # (signals are held here, by id)
        self.receiver = Receiver(self.Fs, cf=self.cf, out=self.out, packets=packets, drop=live)
        self.names, self._running = {}, {}
        self._ring, self._held, self._keep = deque(), 0, int(seconds*self.Fs)
        self.position = 0
        self._since = {}       # id: where the stream was when it was first seen (this appearance)
        self._seen = {}        # id: where it was when last there (found by the survey, or its band still up)
        self._last = {}        # id: the same, kept for REMEMBER seconds
        self._tried = {}       # id: (times identified, where it was at the last answer)
        self._looks = {}       # id: [(position, whether the survey found it there)] of the last `capture` seconds
        self._trials = {}      # id: the future trying the demods already received on it
        self._tried_known = {} # id: how many of `_known` were tried on it, since it appeared
        self._known = []       # demods (but their offset) whose receivers have given something good
        self._made = set()     # ids whose demod this made
        self._before = {}      # id: `received` as it was when its receiver started
        self._jobs = {}        # id: the future identifying it
        self._progress = {}    # id: (good so far, position when it last grew)
        self._told = set()     # said once until it changes: ids waiting, "edit"
        self._failed_with = {} # id: the demod its receiver failed with (not started with it again)
        self._updated = -np.inf
        self._unseen = []      # blocks the survey has not had
        method = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
        had = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        for v in had:
            os.environ.setdefault(v, "1")
        try:
            start = (_start, ([str(d) for d in reversed(current._EXTRA)], level()))
            self._pool = ProcessPoolExecutor(self.jobs, multiprocessing.get_context(method), *start)
            self._tries = ProcessPoolExecutor(1, multiprocessing.get_context(method), *start) # (never behind identify)
        finally:
            for v, value in had.items():
                if value is None:
                    os.environ.pop(v, None)
        for _ in range(self.jobs): # (the processes started, and rpps loaded, before the first signal waits for one)
            self._pool.submit(_ready)
        self._tries.submit(_ready)
        self._save()

    # ---- the stream

    def feed(self, samples):
        """The next block -> [(id, [capture packets])] that have come"""
        x = np.asarray(samples, np.complex64)
        found = []
        self._unseen.append(x)
        self._edited()
        if self.position - self._updated >= settings.monitor.PERIOD*self.Fs: # (a step's boxes cost: only for a look)
            sv = self.finder.step(np.concatenate(self._unseen))
            self._unseen = []
            if sv is not None:
                self._updated = self.position
                self._look(sv)
        self._ask()
        self._answers(wait=not self.live)
        found += self._follow()
        found += self.receiver.feed(x)
        self.position = self.receiver.position
        self._hold(x)
        self._failures()
        self._save()
        return found

    def close(self):
        """The stream's end: what was not identified yet is (from what is held; not a radio's), the receivers finish"""
        found = []
        if not self.live:
            while True:
                self._ask(settled=False)
                if not (self._jobs or self._trials):
                    break
                self._answers(wait=True)
            found += self._follow()
        for pool in (self._tries, self._pool):
            pool.shutdown(wait=not self.live, cancel_futures=True)
        found += self.receiver.close()
        self._failures()
        self._edited()
        self._count()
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

    # ---- the steps

    def _tell(self, event, key, **info):
        if self.report is not None:
            self.report(event, key, {"time": self.position/self.Fs, **info})

    def _hold(self, x):
        self._ring.append(x)
        self._held += len(x)
        while self._ring and self._held - len(self._ring[0]) >= self._keep:
            self._held -= len(self._ring.popleft())

    def _samples(self, since):
        """The held samples from stream position `since` on (what is still held of them)"""
        x = np.concatenate(self._ring) if self._ring else np.zeros(0, np.complex64)
        n = min(len(x), self.position - since)
        return x[len(x) - n:]

    def _entry(self, key):
        return next((s for s in self.file.signals if s["id"] == key), None)

    def _look(self, sv):
        """The survey into the file; what appeared and what is gone"""
        now, s = self.position, settings.monitor
        self._last = {k: t for k, t in self._last.items() if now - t <= max(s.REMEMBER, self.hold)*self.Fs}
        boxes = [b for b in sv if not (b.holds and any(_skirt(b, o) for o in sv))]
        self.file.update(boxes, near=True, keep=set(self._last)) # (one back after a while has its id)
        self._seen.update(dict.fromkeys(self.file.found, now))
        self._seen = {k: t for k, t in self._seen.items() if now - t <= self.hold*self.Fs}
        for e in self.file.signals: # (weak, or merged into a neighbour's box: not boxed, and still on)
            if e["id"] in self._seen:
                level = self.finder.level(e["offset"], e["width"])
                if level is not None and level >= s.KEEP_DB:
                    self._seen[e["id"]] = now
        self._last.update(self._seen)
        here = {s["id"] for s in self.file.signals if s["id"] in self._seen}
        for key in here:
            looks = self._looks.setdefault(key, [])
            looks.append((now, key in self.file.found))
            while looks[0][0] < now - self.capture*self.Fs:
                looks.pop(0)
        for key in sorted(here - set(self._since)):
            self._since[key] = self.position
            e = self._entry(key)
            self._tell("appeared", key, offset=e["offset"], width=e["width"], snr=e.get("snr"))
        for key in sorted(set(self._since) - here):
            del self._since[key]
            self._looks.pop(key, None)
            self._tried.pop(key, None)
            self._tried_known.pop(key, None)
            self._told.discard(key)
            self._tell("gone", key)

    def _strongest(self, keys):
        snr = lambda k: (self._entry(k) or {}).get("snr") or 0.0
        return sorted(keys, key=lambda k: (-snr(k), k))

    def _present(self, key):
        """Whether the survey found it in most looks of late (one the stream just split off has none: it is)"""
        looks = self._looks.get(key)
        return not looks or sum(found for _, found in looks) >= settings.monitor.PRESENT*len(looks)

    def _again(self, key, e):
        """Whether to identify once more a signal whose answer, made here, had no profile"""
        times, at = self._tried.get(key, (0, 0))
        return key in self._made and not e["demod"].get("profile") and 0 < times < settings.monitor.TRIES \
            and self.position - at >= settings.monitor.RETRY*self.Fs

    def _unnamed(self, key, e):
        """Whether the signal has no demod, or no profile was found for it here"""
        return e.get("demod") is None or (key in self._made and not e["demod"].get("profile"))

    def _ask(self, settled=True):
        """Try the demods received on what is here without one, and identify it, as processes are free"""
        want = []
        for key, since in self._since.items():
            e = self._entry(key)
            if e is None or e.get("skip") or key in self._trials or not self._unnamed(key, e):
                continue
            if len(self._known) <= self._tried_known.get(key, 0) and \
                    (key in self._jobs or not (e.get("demod") is None or self._again(key, e))):
                continue # (nothing new to try, and not to be identified)
            if not settled or (self.position - since >= self.capture*self.Fs and self._present(key)):
                want.append(key)
        n = int(self.capture*self.Fs)
        for key in sorted(self._strongest(want), key=lambda k: self._tried.get(k, (0, 0))[0]): # (the untried first)
            tried = self._tried_known.get(key, 0)
            trial = len(self._known) > tried # (what is received here already, tried first: also while identify has it)
            if not trial and len(self._jobs) >= self.jobs:
                continue
            x = self._samples(max(self.position - n, 0))
            if len(x) < settings.monitor.LEAST:
                continue
            if trial:
                self._tried_known[key] = len(self._known)
                self._trials[key] = self._tries.submit(_try, self._entry(key)["offset"], x, self.Fs, self.cf, self._known[tried:])
                continue
            self._jobs[key] = self._pool.submit(_identify, dict(self._entry(key)), x, self.Fs, self.cf, self.identify)

    def _answers(self, wait=False):
        for key, job in list(self._trials.items()):
            if not (wait or job.done()):
                continue
            del self._trials[key]
            e = self._entry(key)
            d = None if job.exception() else job.result()
            if d is None or e is None or e.get("skip") or not self._unnamed(key, e):
                continue # (left to identify)
            e["demod"] = {**d, "solved": True}
            self._made.add(key)
            self._tell("identified", key, profile=d["profile"], unsolved=None, known=True)
        for key, job in list(self._jobs.items()):
            if not (wait or job.done()):
                continue
            del self._jobs[key]
            e = self._entry(key)
            try:
                got = job.result()
            except Exception as err:
                got = [{"id": key, "demod": {"profile": None, "solved": False, "unsolved": f"identify: {err}"[:200]}}]
            unnamed = key in self._made and e is not None and not (e.get("demod") or {}).get("profile")
            if e is None or e.get("skip") or not (e.get("demod") is None or unnamed): # (gone, or filled in by hand meanwhile)
                continue
            self._tried[key] = (self._tried.get(key, (0, 0))[0] + 1, self.position)
            for n, s in enumerate(got):
                if s.get("demod") is None:
                    s = {**s, "demod": {"profile": None, "solved": False, "unsolved": "not found in the samples taken"}}
                if n == 0:
                    e.update({k: s[k] for k in ("offset", "width", "demod") if k in s})
                    mine = key
                else:
                    mine = self.file._next_id()
                    self.file.signals.append({**s, "id": mine})
                    self._since[mine] = self._since.get(key, self.position)
                self._made.add(mine)
                self._tell("identified", mine, profile=s["demod"].get("profile"), unsolved=s["demod"].get("unsolved"))

    def _received(self, key, want):
        """The id of a running receiver that is on this one's channel with its profile, None"""
        d, width = want[key], self._entry(key)["width"]
        for k, o in self._running.items():
            if o["profile"] == d["profile"] and abs(o["offset"] - d["offset"]) <= 0.5*min(width, self._entry(k)["width"]):
                return k
        return None

    def _follow(self):
        """Start and stop receivers until what runs is what is here, as the file says -> the packets of those stopped"""
        found, now = [], self.position
        want = {}
        for key in self._since:
            e = self._entry(key)
            if e is not None and (d := self.file.demod(e)) is not None:
                want[key] = d
        for key, (good, grew) in list(self._progress.items()):
            st = self.receiver.status.get(key, {})
            if st.get("good") and key in self._running:
                d = {k: v for k, v in self._running[key].items() if k != "offset"}
                if d not in self._known:
                    self._known.append(d)
            seen = st.get("good", 0) if st.get("messages") else st.get("bits", 0)
            if seen > good:
                self._progress[key] = (seen, now)
            elif self.stale > 0 and now - grew >= self.stale*self.Fs and key in want and key in self._made:
                self._tell("stalled", key, **st)
                found += self._stop(key)
                del want[key]
                self._entry(key).pop("demod", None) # (identified again)
                self._made.discard(key)
                self._since[key] = now
        for key in [k for k in self._running if want.get(k) != self._running[k]]:
            found += self._stop(key)
        for key in self._strongest([k for k in want if k not in self._running]):
            if self._failed_with.get(key) == want[key]:
                continue
            if key in self._made and (other := self._received(key, want)) is not None:
                if key not in self._told:
                    self._told.add(key)
                    self._tell("waiting", key, why=f"received already, as signal {other}")
                continue
            if self.max_signals is not None and len(self._running) >= self.max_signals:
                if key not in self._told:
                    self._told.add(key)
                    self._tell("waiting", key, why=f"{self.max_signals} received already")
                continue
            if key in self.receiver.status: # (received before: its end first, and what it came to)
                found += self.receiver.remove(key)
                self._count()
            self._before[key] = dict(e.get("received", {})) if (e := self._entry(key)) else {}
            back = self._samples(max(self._since[key] - int(settings.monitor.LEAD*self.Fs), 0))
            self.receiver.add(key, want[key], backlog=back)
            self._running[key] = want[key]
            self._progress[key] = (0, now)
            self.names[key] = f"{key} {(self.cf + want[key]['offset'])/1e6:.4f} MHz {want[key]['profile']}"
            self._tell("receiving", key, **self.receiver.status[key])
        return found

    def _stop(self, key):
        del self._running[key]
        self._progress.pop(key, None)
        out = self.receiver.remove(key, wait=not self.live)
        self._tell("stopped", key, **self.receiver.status[key])
        return out

    def _failures(self):
        for key in list(self._running):
            st = self.receiver.status[key]
            if st["state"] == "failed":
                self._failed_with[key] = self._running.pop(key)
                self._progress.pop(key, None)
                self._tell("failed", key, **st)

    # ---- the file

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
            if "edit" not in self._told:
                self._told.add("edit")
                self._tell("failed", None, why=str(e))
            return
        self._told.discard("edit")
        old = {s["id"]: s.get("demod") for s in self.file.signals}
        counts = {s["id"]: s["received"] for s in self.file.signals if "received" in s}
        for s in new.signals: # (this one's counts are the newer)
            if s["id"] in counts:
                s["received"] = counts[s["id"]]
        self._made -= {s["id"] for s in new.signals if s.get("demod") != old.get(s["id"])} # (written by hand)
        self.file.signals = new.signals
        self._stamp, self._written = self.file.path.stat().st_mtime_ns, self._says()

    def _count(self):
        """Each signal's `received`: what it had before its receiver, and what that has now"""
        for key, st in self.receiver.status.items():
            if (e := self._entry(key)) is not None:
                had = self._before.get(key, {})
                e["received"] = {k: had.get(k, 0) + st.get(k, 0) for k in RECEIVED}

    def _says(self):
        return [{k: s.get(k) for k in ("id", "demod", "skip")} for s in self.file.signals]

    def _save(self):
        """Write the file when what it says has changed (not for measurements alone: an editor keeps its place)"""
        says = self._says()
        if says == self._written or "edit" in self._told:
            return
        if self._written is not None and self.file.path.stat().st_mtime_ns != self._stamp:
            return # (edited since: read first)
        self._count()
        self.file.save()
        self._stamp, self._written = self.file.path.stat().st_mtime_ns, says
