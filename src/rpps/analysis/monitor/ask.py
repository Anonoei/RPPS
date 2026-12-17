"""What each signal is: identify, and trials of the demods already received, in processes of their own"""
import multiprocessing
import os
import signal
import threading
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures import wait as first_of

import numpy as np

from ... import _config, _env, _memory
from ...profile.ring import InPieces
from .. import settings
from ..signalfile import SignalFile
from . import links
from .channels import channel_bytes, length, narrow, trimmed
from .tracks import ranked

NOTHING = "not found in the samples taken" # (an answer of identify's that read nothing)

# ---- in the processes

def _until(parent):
    """End this process when the parent says so, or is gone: whatever it is working on"""
    try:
        parent.recv_bytes()
    except (EOFError, OSError):
        pass
    os._exit(0)

def _start(state, effort, nice, threads, parent):
    """A process: the config state (paths, selections) and effort of the one that made it, `nice` below it (the CPU's priority), its kernels
    on `threads` (0: as they would be)"""
    if threads and not _env.get("RPPS_THREADS"):
        _env.put("RPPS_THREADS", threads)
    signal.signal(signal.SIGINT, signal.SIG_IGN) # (Ctrl-C is the parent's: it closes the processes)
    threading.Thread(target=_until, args=(parent,), daemon=True).start()
    if nice and hasattr(os, "nice"):
        os.nice(nice)
    import rpps as rp
    _config.restore(state)
    rp.set_effort(effort)

def _ready():
    from .. import identify  # noqa: F401

def _shifted(entry, shift):
    """The entry with its frequencies [Hz from the center] `shift` more: it was read in a channel of the stream"""
    if not shift:
        return entry
    out = {**entry, "offset": entry["offset"] + shift}
    if isinstance(entry.get("demod"), dict) and "offset" in entry["demod"]:
        out["demod"] = {**entry["demod"], "offset": entry["demod"]["offset"] + shift}
    return out

def _identify(entry, samples, Fs, cf, kw, shift=0.0):
    """One signal of the samples -> the signals file's entries for it (split carriers: several). The samples may be the
    signal's channel of the stream (Fs, cf its own), `entry` and the answer then differ by `shift` from the stream's"""
    from ...source import Memory
    f = SignalFile({"file": "stream", "Fs": Fs, "cf": cf}, [entry])
    f.identify(source=Memory(samples, Fs=Fs, cf=cf), save=False, jobs=1, **kw)
    _memory.release() # (a process kept for hours: not what its largest signal took)
    return [_shifted(s, shift) for s in f.signals]

def _reads(msgs, hops):
    """Whether what a trial's demod gave says it reads the signal. hops: its profile changes channel between packets, so
    one channel may hold only a packet or two: then a check passed and none failed is enough"""
    s = settings.monitor
    good = sum(m.crc_ok is not False for m in msgs)
    if good >= s.TRIAL_GOOD and good > len(msgs) - good:
        return True
    return hops and good == len(msgs) and sum(m.crc_ok is True for m in msgs) >= s.HOP_GOOD

def _try(offset, samples, Fs, cf, known, shift=0.0):
    """The first of the demods `known` that reads the signal at `offset` of the samples (`_reads`), there; None"""
    _memory.release() # (what the trial before this one left)
    from ...profile import Decoder
    for d in known:
        d = {**d, "offset": offset}
        try:
            dec = Decoder.from_demod(d, Fs, cf=cf)
            msgs = dec.feed(samples) + dec.close()
        except Exception: # (one that can't read here is not this signal's: identify says what is)
            continue
        if _reads(msgs, links.following(d["profile"])):
            return {**d, "offset": d["offset"] + shift}
    return None

def _steady(track, entry):
    """Whether a signal is on all the time, by its survey's duty and by the looks that found it: its channel then has no
    quiet to cut, and what stands over it is a click"""
    s, looks = settings.monitor, track.looks
    return (entry.get("duty") or 0.0) >= s.STEADY and bool(looks) and sum(found for _, found in looks) >= s.STEADY*len(looks)

def _pass(job, future):
    """The result of `job` is `future`'s too"""
    if job.cancelled():
        future.cancel()
    elif (err := job.exception()) is not None:
        future.set_exception(err)
    else:
        future.set_result(job.result())

# ---- in the monitor

def _processes(wanted, Fs, capture, live):
    """How many of `wanted` identify processes memory holds beside what is still to be taken: the stream held (`capture`
    seconds, the margin past them and what the reader runs ahead, complex64) and the trials' process"""
    s, run = settings.monitor, settings.run
    held = int((capture + (s.LIVE_MARGIN if live else s.MARGIN) + s.QUEUE)*Fs)*np.dtype(np.complex64).itemsize
    held += 0 if live else s.AHEAD_BYTES
    each = run.PROCESS_BYTES + run.SAMPLE_BYTES*int(min(capture*Fs, s.IDENTIFY_SAMPLES))
    return max(1, _memory.fits(wanted + 1, each, spare=held) - 1)

class Identifier:
    """Fills in the `demod` of the signals present. file: the monitor's SignalFile; tracks: its Tracks;
    tell(event, id, **info); capture: seconds; jobs: signals identified at once; kw: identify.signals' arguments;
    nice: of its processes; live: a radio's (one more is identified at once only where memory holds it); keep: a folder
    each signal's channel samples are written into as they are taken (None: not written)"""
    def __init__(self, file, tracks, tell, Fs, cf, capture, jobs, kw, nice=0, live=False, keep=None, channels=()):
        from ..._effort import level
        self.file, self.tracks, self.tell = file, tracks, tell
        self.Fs, self.cf, self.capture, self.kw = Fs, cf, capture, kw
        self.jobs, self.live = _processes(int(jobs), Fs, capture, live), live
        self.known = [] # demods (but their offset) whose receivers have given something good
        self.keep = keep
        self.kept = {}  # id: what its entry says of the samples written ({"file", "offset": the channel's center})
        self._cutting = set() # ids whose samples are being cut only to be kept (`_keep_unasked`)
        if keep is not None:
            keep.mkdir(parents=True, exist_ok=True)
        self._ahead = {} # {id: (the samples' stamp, offset, width, Fs, y)}: channels cut before they are asked (a file's)
        self.channels = list(channels) # [(profile, offset, width)]: the fixed carriers the stream holds
        self._channel_jobs, self._channel_tried = {}, {} # {(profile, offset): its trial; where it was asked}
        self._channel_cuts = {} # {(profile, offset): the samples its trial read, to keep once it has an id}
        self._channel_of = {}   # {(profile, offset): the signal whose other direction its trial looks for}
        self.cutter = ThreadPoolExecutor(1, "rpps-cut") # (the channels asked are cut apart from the stream, one burst at a time)
        method = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
        context = multiprocessing.get_context(method)
        self._parent, self._stop = context.Pipe(duplex=False) # (the processes' end, and the one whose closing ends them)
        with _env.one_thread():
            threads = settings.monitor.IDENTIFY_THREADS if live else 0
            start = (_start, (_config.state(), level(), nice, threads, self._parent))
            self.pool = ProcessPoolExecutor(self.jobs, context, *start)
            self.tries = ProcessPoolExecutor(1, context, *start) # (never behind identify)
        for _ in range(self.jobs): # (the processes started, and rpps loaded, before the first signal waits for one)
            self.pool.submit(_ready)
        self.tries.submit(_ready)

    def learn(self, demod):
        """A receiver of this demod has given something good: try it elsewhere, and the profiles of its other direction"""
        d = links.anywhere({k: v for k, v in demod.items() if k != "offset"})
        if d not in self.known:
            self.known.append(d)
            for other in links.of(d["profile"])["pairs"]:
                if not any(k["profile"] == other for k in self.known):
                    self.known.append({"profile": other})

    @property
    def busy(self):
        return any(t.job is not None or t.trial is not None for t in self.tracks.values())

    def ask_channels(self, position, backlog, covered, beside=()):
        """Try each profile on its fixed channels that nothing is received on, every CHANNEL_RETRY seconds from the
        first CHANNEL_CAPTURE of the stream on. covered(entry, profile): whether that profile receives there already
        (another's receiver may well span the channel: a carrier shares a wider one's band). beside: more to try so,
        [(demod, width, id)]: the other direction of signal `id`, on its channel (Receivers.beside)"""
        s = settings.monitor
        n = int(s.CHANNEL_CAPTURE*self.Fs)
        asked = [({"profile": name}, offset, width, None) for name, offset, width in self.channels]
        asked += [({k: v for k, v in d.items() if k != "offset"}, d["offset"], width, of) for d, width, of in beside]
        due = [c for c in asked if (c[0]["profile"], c[1]) not in self._channel_jobs
               and position - self._channel_tried.get((c[0]["profile"], c[1]), -np.inf) >= s.CHANNEL_RETRY*self.Fs
               and not covered({"offset": c[1], "width": c[2]}, c[0]["profile"])]
        if not due or backlog.count(max(position - n, 0)) < n:
            return
        items = []
        for demod, offset, width, of in due:
            key = demod["profile"], offset
            self._channel_tried[key] = position
            future = Future()
            self._channel_jobs[key] = future, width
            self._channel_of[key] = of
            items.append((key, [demod], {"offset": offset, "width": width}, future))
        self.cutter.submit(self._send, items, backlog.pieces(position - n))

    def channel_answers(self, wait=False):
        """-> [(demod, width, samples to `hold` or None, the signal it is the other direction of or None)] of the
        channels a trial has read since the last call
        (wait: of all asked)"""
        found = []
        for key, (job, width) in list(self._channel_jobs.items()):
            if wait or job.done():
                failed = job.exception() is not None # (waits for it: till then the cutter knows it for a channel's)
                del self._channel_jobs[key]
                cut, of = self._channel_cuts.pop(key, None), self._channel_of.pop(key, None)
                if not failed and (d := job.result()) is not None:
                    found.append((d, width, cut, of))
        return found

    def retry(self, key):
        """Identify a signal again at the next chance, though it was asked before and nothing new has come: one the Monitor
        read nothing of (a user's "try again"). -> whether it will be (False: it is being read, has an answer, or is unknown)"""
        track = self.tracks.get(key)
        if track is None or track.job is not None or track.demod is not None and track.demod.get("profile"):
            return False
        track.answered = track.tried_at = -(1 << 60)
        track.answers = min(1, max(settings.monitor.TRIES - 1, 0)) if track.made else track.answers
        track.unread = True
        track.trials = track.tried = 0
        return True

    def _unnamed(self, track, e):
        """Whether the signal has no demod, or no profile was found for it here"""
        return e.get("demod") is None or (track.made and not e["demod"].get("profile"))

    def _again(self, track, e, position):
        """Whether to identify once more a signal whose answer, made here, had no profile: only with something new to see
        (the last read nothing, or the signal is RETRY_DB stronger than the one it read), TRIES times in all"""
        s = settings.monitor
        return track.made and not e["demod"].get("profile") and 0 < track.answers < s.TRIES \
            and position - track.answered >= s.RETRY*self.Fs \
            and (track.unread or (e.get("snr") or 0.0) - track.snr >= s.RETRY_DB)

    def _due(self, track, e, position):
        """Whether identify may be asked about it now"""
        return track.job is None and (e.get("demod") is None or self._again(track, e, position))

    def _to_try(self, track, position):
        """The demods to try on a signal: those not tried yet, or after a while all again, TRIES times"""
        if len(self.known) > track.tried:
            return self.known[track.tried:]
        again = track.trials < settings.monitor.TRIES and position - track.tried_at >= settings.monitor.RETRY*self.Fs
        return list(self.known) if again else []

    def _room(self, running):
        """Whether to identify one more signal beside the `running` ones. A radio's: only where memory holds what each
        may take, theirs still to be taken (one always runs)"""
        if running >= self.jobs:
            return False
        if not running or not self.live:
            return True
        size = settings.monitor.IDENTIFY_BYTES
        return _memory.holds(size, used=running*size, coming=running*size, spare=size//4)

    def _holds_burst(self, track, position):
        """Whether a whole burst of it is in the last `capture` seconds: one that comes and goes is read from that, being
        in few looks (`_present`)"""
        return track.burst is not None and position - self.capture*self.Fs <= track.burst[0] and track.burst[1] <= position

    def _blipped(self, track, position, todo):
        """The hopping profiles of the demods `todo` to try on a signal that was on in the last `capture` seconds, however
        briefly: a transmitter that hops may leave one short packet a channel, too little to identify from and enough for
        a profile that is known. []: none, or it was not on"""
        if track.blip is None or not position - self.capture*self.Fs <= track.blip <= position:
            return []
        return [d for d in todo if links.following(d["profile"])]

    def _present(self, track):
        """Whether the survey found it in most looks of late (one the stream just split off has none: it is)"""
        looks = track.looks
        return not looks or sum(found for _, found in looks) >= settings.monitor.PRESENT*len(looks)

    def _unnamed_bands(self):
        """[(lo, hi)] of the signals identify read and named nothing for"""
        return [(e["offset"] - 0.5*e["width"], e["offset"] + 0.5*e["width"]) for e in self.file.signals
                if e.get("demod") is not None and not e["demod"].get("profile") and not e.get("skip")]

    def ask(self, position, backlog, entry, settled=True, covered=None):
        """Try and identify what is present without a demod, as processes are free (a trial at a time). backlog: the
        monitor's; entry(id): the file's; settled False: however briefly it has been there; covered(entry): whether it is a
        piece of what a receiver has"""
        self._keep_unasked(position, backlog, entry)
        want = {} # id: the demods to try on it
        for key, track in self.tracks.here():
            e = entry(key)
            if e is None or e.get("skip") or track.trial is not None or not self._unnamed(track, e):
                continue
            if covered is not None and covered(e):
                continue
            todo = self._to_try(track, position)
            if not todo and not self._due(track, e, position):
                continue
            if not settled or self._holds_burst(track, position) \
                    or (position - track.since >= self.capture*self.Fs and self._present(track)):
                want[key] = todo
            elif hop := self._blipped(track, position, todo):
                want[key] = hop
        if not want:
            return
        trying = any(t.trial is not None for t in self.tracks.values())
        asked = sum(t.job is not None for t in self.tracks.values())
        go = [] # (id, the demods to try on it): what is asked now
        room = {} # {identify running: whether there is room for another}: asked once (it reads the system's files)
        if trying and asked >= self.jobs: # (nothing can be asked now)
            return
        unnamed = self._unnamed_bands()
        def again(k): # (a piece of what was read and left unnamed, or the same again: after what is new)
            e = entry(k)
            lo, hi = e["offset"] - 0.5*e["width"], e["offset"] + 0.5*e["width"]
            return any(min(hi, b) - max(lo, a) >= 0.5*min(hi - lo, b - a) for a, b in unnamed)
        order = sorted(ranked(want, entry), key=lambda k: (self.tracks[k].answers, again(k), self.tracks[k].trials, self.tracks[k].since)) # (the untried first, the longest there first:
                                                                                                       # a burst's SNR in its narrow box says nothing of what it is worth)
        for key in order:
            track, e, todo = self.tracks[key], entry(key), want[key]
            if todo and trying:
                if not track.trials: # (its first trial comes before identify; a repeat doesn't hold that up)
                    continue
                todo = []
            if not todo:
                if not self._due(track, e, position):
                    continue
                if asked not in room:
                    room[asked] = self._room(asked)
                if not room[asked]:
                    continue
            go.append((key, todo))
            if todo:
                trying = True
            else:
                asked += 1
        start = max(position - int(self.capture*self.Fs), 0)
        if not go or backlog.count(start) < settings.monitor.LEAST:
            return
        items = []
        for key, todo in go:
            track, e = self.tracks[key], entry(key)
            if todo:
                track.tried, track.trials, track.tried_at = len(self.known), track.trials + 1, position
            items.append((key, todo, dict(e), Future())) # (answered when its channel is cut: the stream goes on)
            if todo:
                track.trial = items[-1][3]
            else:
                track.job = items[-1][3]
        later = None
        if not self.live: # (the stream stands still: what is asked next is cut from the same samples)
            later = {k: (entry(k)["offset"], entry(k)["width"]) for k in order if k not in {i[0] for i in items}}
        self.cutter.submit(self._send, items, backlog.pieces(start), later, (start, position))

    def _cut(self, items, blocks, later, stamp):
        """{id: (Fs, samples)} of the items' channels of the blocks. later: {id: (offset, width)} of signals to be asked
        from the same samples (`stamp`: which): those whose channel takes the same transform length are cut in the same
        pass, up to settings.monitor.AHEAD_BYTES, and held until asked. A channel's samples are the same either way"""
        most = settings.monitor.IDENTIFY_SAMPLES
        asked = {k: (e["offset"], e["width"]) for k, _, e, _ in items}
        if later is None:
            return narrow(self.Fs, blocks, asked, most=most)
        cut = {}
        for k, pick in list(asked.items()):
            held = self._ahead.pop(k, None)
            if held is not None and held[:3] == (stamp, *pick):
                cut[k] = held[3:]
                del asked[k]
        self._ahead = {k: v for k, v in self._ahead.items() if v[0] == stamp}
        room = settings.monitor.AHEAD_BYTES - sum(v[4].nbytes for v in self._ahead.values())
        samples = sum(map(len, blocks))
        groups = {}
        for k, pick in asked.items():
            groups.setdefault(length(self.Fs, pick[1]), {})[k] = pick
        for n, picks in groups.items():
            extra = {}
            for k, pick in later.items():
                if k not in self._ahead and length(self.Fs, pick[1]) == n:
                    size = channel_bytes(self.Fs, pick[1], n, samples, most)
                    if size <= room:
                        extra[k], room = pick, room - size
            got = narrow(self.Fs, blocks, {**picks, **extra}, most=most)
            cut.update({k: got[k] for k in picks})
            self._ahead.update({k: (stamp, *pick, *got[k]) for k, pick in extra.items()})
        return cut

    def _keep_unasked(self, position, backlog, entry):
        """A signal identify is not asked about (a bursty one, found in too few looks) has its samples kept all the same,
        cut once, at a look that finds it"""
        if self.keep is None:
            return
        todo = {} # id: its (offset, width)
        for key, track in self.tracks.here():
            e = entry(key)
            if e is None or e.get("capture") or e.get("skip"):
                continue
            if key in self.kept:
                self._held(key, e)
            elif key not in self._cutting and track.job is None and track.trial is None and track.looks \
                    and track.looks[-1][1] and position - track.since >= self.capture*self.Fs and not self._present(track) \
                    and len(self.kept) + len(self._cutting) < settings.monitor.KEEP_SIGNALS:
                todo[key] = (e["offset"], e["width"])
        start = max(position - int(self.capture*self.Fs), 0)
        if todo and backlog.count(start) >= settings.monitor.LEAST:
            self._cutting.update(todo)
            self.cutter.submit(self._cut_to_keep, todo, backlog.pieces(start))

    def _cut_to_keep(self, todo, blocks):
        for key, (Fs, y) in narrow(self.Fs, blocks, todo).items():
            self._keep(key, y, Fs, self.cf + todo[key][0], todo[key][0])

    def _send(self, items, blocks, later=None, stamp=None):
        """Send each of the items (id, the demods to try, its entry, its future) to a process: its own channel of the blocks"""
        try:
            cut = self._cut(items, blocks, later, stamp)
            for key, todo, e, future in items:
                Fs, y = cut[key]
                track = self.tracks.get(key)
                whole = track is not None and _steady(track, e)
                cf, shift, samples = self.cf + e["offset"], e["offset"], InPieces(y if whole else trimmed(y, Fs))
                if key not in self._channel_jobs:
                    self._keep(key, y, Fs, cf, shift)
                elif self.keep is not None: # (a fixed channel's: no signal yet)
                    self._channel_cuts[key] = (y, Fs, cf, shift)
                e = _shifted(e, -shift)
                if todo:
                    job = self.tries.submit(_try, e["offset"], samples, Fs, cf, todo, shift)
                else:
                    job = self.pool.submit(_identify, e, samples, Fs, cf, self.kw, shift)
                job.add_done_callback(lambda j, f=future: _pass(j, f))
        except BaseException as err:
            for _, _, _, future in items:
                if not future.done():
                    future.set_exception(err)

    def _keep(self, key, y, Fs, cf, offset):
        """Write a signal's channel (the newest KEEP_SAMPLES), as <keep>/<id>.sigmf"""
        s = settings.monitor
        if self.keep is None or not len(y) or (key not in self.kept and len(self.kept) >= s.KEEP_SIGNALS):
            return
        from ...source import Sink
        path = self.keep/f"{key}.sigmf"
        try:
            with Sink("cf32", str(path), Fs=Fs, cf=cf) as out:
                out.write(y[-s.KEEP_SAMPLES:])
        except OSError as err: # (a full disk costs the copy, not the signal)
            self.tell("failed", key, why=f"keeping its samples: {err}")
            return
        self.kept[key] = {"file": f"{self.keep.name}/{path.name}", "offset": float(offset)}

    def hold(self, key, e, cut):
        """Keep a fixed channel's samples (`channel_answers`) as signal `key`'s, its entry saying where"""
        if cut is not None:
            self._keep(key, *cut)
            self._held(key, e)

    def _held(self, key, e, of=None):
        """The entry says where the samples of signal `of` (default: its own) are"""
        if (had := self.kept.get(key if of is None else of)) is not None:
            e["capture"] = had

    def finish(self, position, backlog, entry, **kw):
        """Ask (`ask`'s arguments) and take the answers until nothing due is left, the stream standing still: the next
        signal is asked as soon as any process is free, not when the slowest of a round is done"""
        while True:
            self.ask(position, backlog, entry, **kw)
            asked = [f for t in self.tracks.values() for f in (t.job, t.trial) if f is not None]
            if not asked:
                return
            first_of(asked, return_when=FIRST_COMPLETED)
            self.answers(position, entry)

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
        self._held(key, e)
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
        why = (got[0].get("demod") or {"unsolved": NOTHING}).get("unsolved") or ""
        track.unread, track.snr = why == NOTHING or why.startswith("identify:"), e.get("snr") or 0.0
        for n, s in enumerate(got):
            if s.get("demod") is None:
                s = {**s, "demod": {"profile": None, "solved": False, "unsolved": NOTHING}}
            if n == 0:
                e.update({k: s[k] for k in ("offset", "width", "demod") if k in s})
                mine = key
            else: # (carriers it was split into)
                mine = self.file._next_id()
                self.file.signals.append({**s, "id": mine})
                self.tracks[mine].since = position if track.since is None else track.since
            self._held(mine, e if n == 0 else self.file.signals[-1], of=key)
            self.tracks[mine].made = True
            self.tell("identified", mine, profile=s["demod"].get("profile"), unsolved=s["demod"].get("unsolved"),
                      analog=s["demod"].get("analog"))
        if (e.get("demod") or {}).get("analog"):
            self._fold(key)

    def _fold(self, key):
        """An FM station and what was tracked as signals of their own in its band are one signal"""
        keep, gone = self.file.fold(key)
        for k in gone:
            track = self.tracks.pop(k, None)
            for job in () if track is None else (track.job, track.trial):
                if job is not None:
                    job.cancel()
            if track is not None and track.since is not None:
                self.tell("gone", k, folded=True)
        if keep != key and key in gone and (kept := self.tracks.get(keep)) is not None:
            kept.made = True

    def close(self, wait):
        """wait: what was asked is finished first; else the processes end at once"""
        if self.cutter is not None:
            self.cutter.shutdown(wait=wait, cancel_futures=True)
        for pool in (self.tries, self.pool):
            pool.shutdown(wait=wait, cancel_futures=True)
        self._stop.close()
