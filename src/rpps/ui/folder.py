"""A monitor's folder (`rpps monitor --out`) followed as it grows: signals.json, status.jsonl, spectrum.jsonl, a folder
a signal

    f = Folder("run")
    f.poll()               # -> what changed since the last poll
    f.state()              # all of it
    tail = f.tail(7)       # signal 7's messages
    tail.read()            # -> the newest, then at each call what has come since
"""
import json
import math
import os
from collections import deque
from pathlib import Path

from .. import _strings
from . import settings

_s = _strings.of(__name__)

COUNTS = ("messages", "good", "failed", "bits", "dropped")
HEALTH = ("samples", "rate", "lost", "peak_dbfs", "overload", "gain_db", "unlocked", "paused") # of a "health" line

def plain(v):
    """`v` as JSON a browser can read: no NaN or infinity"""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, list):
        return [plain(x) for x in v]
    return v

class Lines:
    """The objects of a JSON lines file, those written since the last `read` (a line still being written waits)"""
    def __init__(self, path, pos=0):
        self.path, self.pos = Path(path), pos
        self.restarted = False # the last read found the file begun again

    def read(self):
        self.restarted = False
        try:
            with open(self.path, "rb") as f:
                size = f.seek(0, os.SEEK_END)
                if size < self.pos: # (a new run writes the file again)
                    self.pos, self.restarted = 0, True
                f.seek(self.pos)
                data = f.read(settings.folder.READ)
        except OSError:
            return []
        end = data.rfind(b"\n") + 1
        if not end and len(data) >= settings.folder.READ: # (one line longer than a read: passed over)
            end = len(data)
        self.pos += end
        out = []
        for line in data[:end].splitlines():
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict):
                out.append(plain(obj))
        return out

class Tail:
    """A signal's messages: `read` gives the newest TAIL first, then what came since"""
    def __init__(self, path):
        path = Path(path)
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        start = max(0, size - settings.folder.TAIL_BYTES)
        self.lines, self._first, self._cut = Lines(path, start), True, start > 0

    def read(self):
        if self._cut: # (begun in the middle of a line)
            self._cut = False
            try:
                with open(self.lines.path, "rb") as f:
                    f.seek(self.lines.pos - 1)
                    self.lines.pos += len(f.readline()) - 1
            except OSError:
                pass
        out = self.lines.read()
        if self._first or len(out) > settings.folder.TAIL:
            self._first = False
            out = out[-settings.folder.TAIL:]
        return out

class Folder:
    """A monitor's folder. `poll` takes up what was written; `state` and what `poll` returns are plain data:

        {"monitor": {"folder", "Fs", "cf", "time" (the stream's seconds), "ended", "written" (when, epoch seconds),
                     "health" (None until said: "samples" read, "rate" [S/s] of late, "lost", "peak_dbfs", "overload" (the
                     share at full scale), "gain_db", "unlocked", "paused"),
                     "controls" (the radio's, pysdrlib.controls' as data), "control" (what came of the last one set)},
         "signals": [{"id", "offset", "width", "snr", "baud", "duty", "present", "state", "profile", "unsolved", "analog" (what analog signal it is: "FM broadcast"), "folded" (an FM station took it in),
                      "why", "folder", "capture" (its samples are kept), "messages", "good", "failed", "bits",
                      "dropped"}],
         "spans": [{"n", "id", "from", "to" (None: still there), "offset", "width"}],
         "spectrum": [{"time", "lo", "hi", "mean", "peak"}]}    (rpps.analysis.monitor.spectrum; with --spectrum)
    """
    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_dir():
            raise ValueError(_s.not_a_folder(path=path))
        if not any((self.path/n).exists() for n in ("signals.json", "status.jsonl")):
            raise ValueError(_s.no_signals_json_or_status_jsonl(path=path))
        self._log = Lines(self.path/"status.jsonl")
        self._clear()

    def _clear(self):
        self.signals = {}
        self.spans = deque() # oldest first
        self._bursts = {}    # (id, from) -> the span of that burst
        self.spectrum = deque(maxlen=settings.folder.ROWS) # its newest rows
        self._rows = Lines(self.path/"spectrum.jsonl")
        self._open = {}      # id -> its span still running
        self._captures = {}  # id -> the file of its samples, as signals.json names it
        self._source = None  # the file the run read, as signals.json names it (None: a radio)
        self._n = 0
        self._stamp = None   # signals.json's time and size when last read
        self.monitor = {"folder": self.path.resolve().name, "Fs": None, "cf": 0.0, "time": 0.0, "ended": False, "written": None,
                        "health": None, "controls": None, "control": None}

    def _signal(self, key):
        if key not in self.signals:
            self.signals[key] = {"id": key, "offset": None, "width": None, "snr": None, "baud": None, "duty": None,
                                 "present": False, "state": None, "profile": None, "unsolved": None, "analog": None, "folded": False, "why": None,
                                 "folder": None, "capture": False, "source": False, **dict.fromkeys(COUNTS, 0)}
        return self.signals[key]

    def capture(self, key):
        """The recording of signal `key`'s samples (`rpps monitor --keep`). ValueError: none, or one outside the folder's
        captures (signals.json is a file anyone may have edited)"""
        name = self._captures.get(key)
        if not isinstance(name, str):
            raise ValueError(_s.signal_has_no_samples_kept_rpps(v_key=key))
        path = self.path/name
        if path.resolve().parent != (self.path/"captures").resolve() or not path.with_suffix(".sigmf-meta").is_file():
            raise ValueError(_s.signal_no_recording(v_key=key, name=name))
        return path

    def source_path(self):
        """The file the run read (a run of a radio has none: ValueError), as the workbench opens it"""
        if self._source is None:
            raise ValueError(_s.run_read_no_file_a_box())
        path = Path(self._source)
        if not path.is_absolute():
            path = self.path/path
        return path.with_suffix(".sigmf-meta") if path.suffix == ".sigmf-data" else path

    def source_cut(self, key):
        """Where signal `key` is in the file the run read, for a run with no samples kept: -> (the file, low, high [Hz
        from the center], from, to [s of the file]). ValueError: a radio's run, or a signal never seen"""
        s = self.signals.get(key)
        if self._source is None or s is None or s["offset"] is None or s["width"] is None:
            raise ValueError(_s.signal_has_no_samples_kept_rpps(v_key=key))
        path = self.source_path()
        times = [(e["from"], e["to"]) for e in self.spans if e["id"] == key and e["from"] is not None]
        first = min((a for a, _ in times), default=None)
        last = max((self.monitor["time"] if b is None else b for _, b in times), default=None)
        room = s["width"]*0.1 # (some round it, as a box a survey found is given)
        return path, s["offset"] - s["width"]/2 - room, s["offset"] + s["width"]/2 + room, first, last

    def poll(self):
        """-> what changed, as `state` gives it (only the signals and spans that did), or None; "reset": all of it, the
        run having begun again"""
        before = dict(self.monitor)
        events = self._log.read()
        reset = self._log.restarted
        if reset:
            self._clear()
        changed, spans = set(), {}
        rows = self._spectrum()
        self._file(changed)
        for e in events:
            self._event(e, changed, spans)
        try:
            self.monitor["written"] = self._log.path.stat().st_mtime
        except OSError:
            pass
        if reset:
            return {**self.state(), "reset": True}
        if not (changed or spans or rows or self.monitor != before):
            return None
        return {"monitor": dict(self.monitor), "signals": [dict(self.signals[k]) for k in sorted(changed)],
                "spans": [dict(s) for s in spans.values()], "spectrum": rows}

    def state(self):
        return {"monitor": dict(self.monitor), "signals": [dict(s) for _, s in sorted(self.signals.items())],
                "spans": [dict(s) for s in self.spans], "spectrum": list(self.spectrum)}

    def _spectrum(self):
        """-> the rows of spectrum.jsonl not had before (the file is written again, without its oldest, as it grows)"""
        last = self.spectrum[-1]["time"] if self.spectrum else -math.inf
        new = [r for r in self._rows.read() if isinstance(r.get("time"), (int, float)) and r["time"] > last
               and all(isinstance(r.get(k), (int, float)) for k in ("lo", "hi"))
               and all(isinstance(r.get(k), str) for k in ("mean", "peak"))]
        self.spectrum.extend(new)
        if new:
            self.monitor["time"] = max(self.monitor["time"], new[-1]["time"]) # (a row is the stream's own clock)
        return new[-self.spectrum.maxlen:]

    def _file(self, changed):
        """signals.json, when it has been written again (kept as it was while it can't be read: being edited)"""
        path = self.path/"signals.json"
        try:
            st = path.stat()
            if (st.st_mtime_ns, st.st_size) == self._stamp:
                return
            obj = plain(json.loads(path.read_text(encoding="utf-8")))
            source, entries = obj["source"], obj["signals"]
        except (OSError, ValueError, KeyError, TypeError):
            return
        self._stamp = (st.st_mtime_ns, st.st_size)
        self.monitor.update(Fs=source.get("Fs"), cf=source.get("cf") or 0.0)
        self._source = source.get("file") if isinstance(source.get("file"), str) else None
        for entry in entries:
            s = self._signal(entry["id"])
            was = dict(s)
            s["source"] = self._source is not None
            s.update({k: entry.get(k) for k in ("offset", "width", "snr", "baud", "duty")})
            kept = entry.get("capture")
            if kept:
                self._captures[entry["id"]] = kept.get("file") if isinstance(kept, dict) else None
                s["capture"] = True
            elif (found := Path("captures")/f"{entry['id']}.sigmf") and self.path.joinpath(found).with_suffix(".sigmf-meta").is_file():
                # (a run killed before it wrote signals.json again: the recording it made is there, and is the signal's)
                self._captures[entry["id"]] = found.as_posix()
                s["capture"] = True
            if demod := entry.get("demod"):
                s.update(profile=demod.get("profile"), unsolved=demod.get("unsolved"), analog=demod.get("analog"))
            for k, v in (entry.get("received") or {}).items():
                if k in COUNTS:
                    s[k] = max(s[k], v) # (over every time it was received: a running receiver's own may be less)
            if s != was:
                changed.add(entry["id"])

    def _event(self, e, changed, spans):
        kind, key, t = e.get("event"), e.get("id"), e.get("time")
        if t is not None:
            self.monitor["time"] = max(self.monitor["time"], t)
        if kind == "end":
            self.monitor["ended"] = True
        elif kind == "controls":
            self.monitor["controls"] = e.get("controls")
        elif kind == "control":
            self.monitor["control"] = {"ok": e.get("ok"), "text": e.get("text"), "time": t}
        elif kind == "health":
            self.monitor["health"] = {k: e.get(k) for k in HEALTH}
        if key is None:
            return
        s = self._signal(key)
        changed.add(key)
        received, state = self._received, self._state_of
        said = {"appeared": self._appeared, "burst": self._burst, "gone": self._gone, "identified": self._identified,
                "receiving": received, "status": received, "stopped": received, "end": received,
                "waiting": state, "pruned": state, "failed": state, "stalled": state}
        if kind in said:
            said[kind](s, key, e, spans)

    def _appeared(self, s, key, e, spans):
        t = e.get("time")
        self._close(key, t, spans)
        s.update(present=True, offset=e.get("offset"), width=e.get("width"), snr=e.get("snr"))
        self._n += 1
        span = {"n": self._n, "id": key, "from": t, "to": None, "offset": e.get("offset"), "width": e.get("width")}
        self.spans.append(span)
        self._open[key] = spans[span["n"]] = span
        while len(self.spans) > settings.folder.SPANS:
            self.spans.popleft()

    def _burst(self, s, key, e, spans):
        """A stretch it was on, as measured (told again as it grows): from then on these are its boxes"""
        s["bursty"] = True
        span = self._bursts.get((key, e.get("from")))
        if span is None:
            self._n += 1
            span = {"n": self._n, "id": key, "burst": True, "from": e.get("from")}
            self.spans.append(span)
            self._bursts[key, e.get("from")] = span
            while len(self.spans) > settings.folder.SPANS:
                old = self.spans.popleft()
                if old.get("burst"):
                    self._bursts.pop((old["id"], old["from"]), None)
        span.update(to=e.get("to"), offset=e.get("offset"), width=e.get("width"))
        spans[span["n"]] = span

    def _gone(self, s, key, e, spans):
        s["present"] = False
        if e.get("folded"): # (an FM station took it in: not a signal of its own)
            s["folded"] = True
        self._close(key, e.get("time"), spans)

    def _identified(self, s, key, e, spans):
        s.update(profile=e.get("profile"), unsolved=e.get("unsolved"), analog=e.get("analog"), summary=e.get("summary"))

    def _received(self, s, key, e, spans):
        if e.get("folder"): # (by name: the folder may have been copied from the machine that wrote it)
            s["folder"] = Path(e["folder"].replace("\\", "/")).name
        if e.get("profile"):
            s["profile"] = e["profile"]
        s.update({k: max(s[k], e[k]) for k in COUNTS if isinstance(e.get(k), int)})
        s["state"] = "stopped" if e["event"] in ("stopped", "end") and e.get("state") != "failed" else e.get("state")
        s["why"] = e.get("why")

    def _state_of(self, s, key, e, spans):
        s.update(state=e["event"], why=e.get("why"))

    def _close(self, key, t, spans):
        if (span := self._open.pop(key, None)) is not None:
            span["to"] = t
            spans[span["n"]] = span

    def tail(self, key):
        """Signal `key`'s messages (a `Tail`), or None where it has none"""
        name = (self.signals.get(key) or {}).get("folder")
        if not name or name in (".", ".."):
            return None
        return Tail(self.path/name/"messages.jsonl")
