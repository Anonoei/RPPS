"""What each signal is: identify, and trials of the demods already received, in processes of their own"""
import multiprocessing
import os
import signal
from concurrent.futures import ProcessPoolExecutor

from .. import settings
from ...profile.ring import InPieces
from ..identify.capture._jobs import processes
from ..signalfile import SignalFile
from .tracks import ranked

# ---- in the processes

def _start(paths, effort, nice):
    """A process: the config paths and effort of the one that made it, `nice` below it (the CPU's priority)"""
    signal.signal(signal.SIGINT, signal.SIG_IGN) # (Ctrl-C is the parent's: it closes the processes)
    if nice and hasattr(os, "nice"):
        os.nice(nice)
    import rpps as rp
    for d in paths:
        rp.add_config_path(d)
    rp.set_effort(effort)

def _ready():
    from .. import identify # noqa: F401

def _identify(entry, samples, Fs, cf, kw):
    """One signal of the samples -> the signals file's entries for it (split carriers: several)"""
    from ...source import Memory
    f = SignalFile({"file": "stream", "Fs": Fs, "cf": cf}, [entry])
    f.identify(source=Memory(samples, Fs=Fs, cf=cf), save=False, jobs=1, **kw)
    return f.signals

def _try(offset, samples, Fs, cf, known):
    """The first of the demods `known` that reads the signal at `offset` of the samples, there; None"""
    from ...profile import Decoder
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

# ---- in the monitor

class Identifier:
    """Fills in the `demod` of the signals present. file: the monitor's SignalFile; tracks: its Tracks;
    tell(event, id, **info); capture: seconds; jobs: signals identified at once; kw: identify.signals' arguments;
    nice: of its processes"""
    def __init__(self, file, tracks, tell, Fs, cf, capture, jobs, kw, nice=0):
        from ..._config import current
        from ..._effort import level
        self.file, self.tracks, self.tell = file, tracks, tell
        self.Fs, self.cf, self.capture, self.kw = Fs, cf, capture, kw
        self.jobs = processes(int(jobs), capture*Fs)
        self.known = [] # demods (but their offset) whose receivers have given something good
        method = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
        had = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        for v in had:
            os.environ.setdefault(v, "1")
        try:
            start = (_start, ([str(d) for d in reversed(current._EXTRA)], level(), nice))
            self.pool = ProcessPoolExecutor(self.jobs, multiprocessing.get_context(method), *start)
            self.tries = ProcessPoolExecutor(1, multiprocessing.get_context(method), *start) # (never behind identify)
        finally:
            for v, value in had.items():
                if value is None:
                    os.environ.pop(v, None)
        for _ in range(self.jobs): # (the processes started, and rpps loaded, before the first signal waits for one)
            self.pool.submit(_ready)
        self.tries.submit(_ready)

    def learn(self, demod):
        """A receiver of this demod has given something good: try it elsewhere"""
        d = {k: v for k, v in demod.items() if k != "offset"}
        if d not in self.known:
            self.known.append(d)

    @property
    def busy(self):
        return any(t.job is not None or t.trial is not None for t in self.tracks.values())

    def _unnamed(self, track, e):
        """Whether the signal has no demod, or no profile was found for it here"""
        return e.get("demod") is None or (track.made and not e["demod"].get("profile"))

    def _again(self, track, e, position):
        """Whether to identify once more a signal whose answer, made here, had no profile"""
        return track.made and not e["demod"].get("profile") and 0 < track.answers < settings.monitor.TRIES \
            and position - track.answered >= settings.monitor.RETRY*self.Fs

    def _due(self, track, e, position):
        """Whether identify may be asked about it now"""
        return track.job is None and (e.get("demod") is None or self._again(track, e, position))

    def _to_try(self, track, position):
        """The demods to try on a signal: those not tried yet, or after a while all again, TRIES times"""
        if len(self.known) > track.tried:
            return self.known[track.tried:]
        again = track.trials < settings.monitor.TRIES and position - track.tried_at >= settings.monitor.RETRY*self.Fs
        return list(self.known) if again else []

    def _present(self, track):
        """Whether the survey found it in most looks of late (one the stream just split off has none: it is)"""
        looks = track.looks
        return not looks or sum(found for _, found in looks) >= settings.monitor.PRESENT*len(looks)

    def ask(self, position, backlog, entry, settled=True):
        """Try and identify what is present without a demod, as processes are free (a trial at a time). backlog: the
        monitor's; entry(id): the file's; settled False: however briefly it has been there"""
        want = {} # id: the demods to try on it
        for key, track in self.tracks.here():
            e = entry(key)
            if e is None or e.get("skip") or track.trial is not None or not self._unnamed(track, e):
                continue
            todo = self._to_try(track, position)
            if not todo and not self._due(track, e, position):
                continue
            if not settled or (position - track.since >= self.capture*self.Fs and self._present(track)):
                want[key] = todo
        if not want:
            return
        trying = any(t.trial is not None for t in self.tracks.values())
        asked = sum(t.job is not None for t in self.tracks.values())
        samples = None
        order = sorted(ranked(want, entry), key=lambda k: (self.tracks[k].answers, self.tracks[k].trials)) # (the untried first)
        for key in order:
            track, e, todo = self.tracks[key], entry(key), want[key]
            if todo and trying:
                if not track.trials: # (its first trial comes before identify; a repeat doesn't hold that up)
                    continue
                todo = []
            if not todo and (asked >= self.jobs or not self._due(track, e, position)):
                continue
            if samples is None:
                samples = backlog.since(max(position - int(self.capture*self.Fs), 0))
            if len(samples) < settings.monitor.LEAST:
                return
            if todo:
                track.tried, track.trials, track.tried_at = len(self.known), track.trials + 1, position
                track.trial = self.tries.submit(_try, e["offset"], InPieces(samples), self.Fs, self.cf, todo)
                trying = True
            else:
                track.job = self.pool.submit(_identify, dict(e), InPieces(samples), self.Fs, self.cf, self.kw)
                asked += 1

    def answers(self, position, entry, wait=False):
        """Take what has been found into the file (wait: all that was asked)"""
        for key, track in list(self.tracks.items()):
            if track.trial is not None and (wait or track.trial.done()):
                self._tried(key, track, entry(key))
        for key, track in list(self.tracks.items()):
            if track.job is not None and (wait or track.job.done()):
                self._identified(key, track, entry(key), position)

    def _tried(self, key, track, e):
        job, track.trial = track.trial, None
        d = None if job.exception() else job.result()
        if d is None or e is None or e.get("skip") or not self._unnamed(track, e):
            return # (left to identify)
        e["demod"] = {**d, "solved": True}
        track.made = True
        self.tell("identified", key, profile=d["profile"], unsolved=None, known=True)

    def _identified(self, key, track, e, position):
        job, track.job = track.job, None
        try:
            got = job.result()
        except Exception as err:
            got = [{"id": key, "demod": {"profile": None, "solved": False, "unsolved": f"identify: {err}"[:200]}}]
        if e is None or e.get("skip") or not self._unnamed(track, e): # (gone, or filled in by hand meanwhile)
            return
        track.answers, track.answered = track.answers + 1, position
        for n, s in enumerate(got):
            if s.get("demod") is None:
                s = {**s, "demod": {"profile": None, "solved": False, "unsolved": "not found in the samples taken"}}
            if n == 0:
                e.update({k: s[k] for k in ("offset", "width", "demod") if k in s})
                mine = key
            else: # (carriers it was split into)
                mine = self.file._next_id()
                self.file.signals.append({**s, "id": mine})
                self.tracks[mine].since = position if track.since is None else track.since
            self.tracks[mine].made = True
            self.tell("identified", mine, profile=s["demod"].get("profile"), unsolved=s["demod"].get("unsolved"))

    def close(self, wait):
        for pool in (self.tries, self.pool):
            pool.shutdown(wait=wait, cancel_futures=True)
