"""What each view says over the socket (rpps.ui, **The socket**): `Server` gives a browser's words to `App`, which has
the views: the workbench, the bursts of its file, and the monitor, which follows a folder served or a run it starts"""
import asyncio
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rpps._compat import StrEnum

from .. import __version__, _strings, events
from ..analysis import Region
from ..analysis.chain import Kind
from . import download, previews, settings, work
from . import profiles as library
from ._log import refused
from .bursts import Finding
from .files import Folders
from .folder import Folder, plain
from .generator import Generator
from .work import From, Work
from .workbench import Workbench, forms, profiles, usually

_s = _strings.of(__name__)

class Ask(StrEnum):
    """What a browser says (its message's "type")"""
    UPLOAD = "upload"
    BROWSE = "browse"   # a folder of the server's
    PICK = "pick"       # and a file of it, for the workbench
    STOP = "stop"
    VIEW = "view"
    MESSAGES = "messages"
    SAVE = "save"
    SEARCH = "search"
    BUILD = "build"
    CUT = "cut"
    PROFILE = "profile"
    ROTATE = "rotate"
    DEMODULATE = "demodulate"
    SLICE = "slice"
    ERASE = "erase"
    LABEL = "label"
    SUGGEST = "suggest"
    CHECK = "check"
    SOURCE = "source"
    APPLY = "apply"
    ADD = "add"
    REPLACE = "replace"
    REMOVE = "remove"
    MOVE = "move"
    UNDO = "undo"
    REDO = "redo"
    OPEN_FOUND = "open_found"
    PREVIEW = "preview"
    DISCARD = "discard"
    SURVEY = "survey"
    TRACE = "trace"     # a span of a layer (or a message) where it is in the others
    OPEN = "open"       # a recording of the work folder's
    SELECT = "select"   # (the monitor's, from here: a signal chosen)
    TAKE = "take"       # a signal's samples into the workbench
    START = "start"     # a run
    HALT = "halt"
    PAUSE = "pause"     # a run held, and gone on with
    RETRY = "retry"     # a signal of the run going, identified again
    TUNE = "tune"       # a setting of the run going
    RENAME = "rename"   # a run
    DELETE = "delete"
    REOPEN = "reopen"   # the file a run was of
    RUN = "run"         # follow a run there is
    DEVICES = "devices"
    RECORD = "record"   # a stream, into a recording
    FIGURE = "figure"   # a plot of the run shown
    FIND_BURSTS = "bursts_find" # (the bursts view's, from here)
    BURSTS_PLAN = "bursts_plan"
    BURSTS_TRY = "bursts_try"
    BURSTS_SAVE = "bursts_save"
    BURSTS_OPEN = "bursts_open"
    BURSTS_DEMOD = "bursts_demod"
    BURSTS_ADD = "bursts_add" # (a system set up by hand)
    BURSTS_MEASURE = "bursts_measure" # (what the bursts in a box say of one)
    TAB = "tab"                 # the workbench's chain shown: one of those there are
    TAB_CLOSE = "tab_close"
    GEN_FORM = "gen_form"   # (the generator's, from here)
    GEN_MAKE = "gen_make"
    GEN_SEND = "gen_send"
    GEN_STEPS = "gen_steps"
    GEN_TAP = "gen_tap"
    GEN_UNTAP = "gen_untap"
    PROFILES = "profiles"   # (the profiles view's, from here: what there is)
    DEFINITION = "definition" # and one of them, or a definition one uses
    DEFINITIONS = "definitions" # the other definitions there are
    SOURCES = "sources"     # the files a definition is made of
    TRY = "try"             # a profile, run on what it transmits
    BEHAVIOR = "behavior"   # the charts of what a definition does, which run it
    BEHAVIOR_STOP = "behavior_stop" # ends that run: "ref"
    FRAME = "frame"         # where a decoded message's fields are among its bits
    NEAR = "near"           # which profiles a signal may be
    NEW_PROFILE = "new_profile" # one of your own, from one there is

class Say(StrEnum):
    """What the server says of the workbench"""
    STATE = "state"
    MOVED = "moved"
    BUSY = "busy"
    PROGRESS = "progress"
    IDLE = "idle"
    SAID = "said"
    DATA = "data"
    MESSAGES = "messages"
    FIGURE = "figure" # a plot of the run shown
    SAVED = "saved"
    EXISTS = "exists" # a profile to save is there already
    ERROR = "error"
    DEVICES = "devices"
    WORK = "work" # the recordings and runs there are
    SHOW = "show" # turn to a view
    RECORDED = "recorded" # a recording asked for is made
    BOXES = "boxes" # what a survey of a layer found
    PLAN = "plan"   # a system's burst time plan
    MEASURED = "measured" # what the bursts in a box say of a system
    TRIAL = "trial" # what a system is
    FILES = "files" # what a folder of the server's holds
    FORM = "form"   # what a profile's transmitter takes
    MADE = "made"   # a recording made of a message
    SENT = "sent"   # and sent
    STEPS = "steps" # a profile's, as transmitted
    TAP = "tap"     # how the TAP sender is doing
    CHECKED = "checked" # what bits picked are, as a check
    FIELDS = "fields" # the fields suggested for a layer's frames
    TRACED = "traced" # where a span is in every layer
    PROFILES = "profiles" # the profiles there are
    DEFINITION = "definition" # what one definition does and needs
    DEFINITIONS = "definitions" # the other definitions there are
    SOURCES = "sources" # the files a definition is made of, to read together
    TRIED = "tried" # how a profile did on what it transmits
    BEHAVED = "behaved" # what a definition does, once made
    BEHAVING = "behaving" # how far making it has come: "ref", "fraction", "text"
    FRAME = "frame" # a decoded message's fields, placed
    NEAR = "near" # the profiles a signal may be, and why not others
    CREATED = "created" # a profile of your own is made

# what of a "start" the page is told the run going was started with
STARTED = ("from", "via", "device", "servers", "host", "port", "fmt", "cf", "fs", "gain", "lo", "blind", "name")

class Monitor:
    """A monitor's folder: followed, and the messages of the signal each browser chose; and the runs of the work folder,
    started, stopped and chosen among"""
    def __init__(self, path, work_, bench_of, folders):
        self.folder = None if path is None else Folder(path)
        self.work, self.bench_of, self.folders = work_, bench_of, folders # (bench_of: browser -> its Bench)
        self._mine = {}      # browser -> what it was last told of its own workbench
        self.chosen = {}     # browser -> [signal, its Tail]
        self._wanted = None  # a run just started: followed once it has written
        self._settings = None # what the newest run here was started with, as the page said it, and changed by since
        self._paused = False
        self._told = None    # the work folder as the browsers last heard it
        self._lock = asyncio.Lock() # (one at the folder at a time, and a browser's state before its updates)
        self._looking = set()       # (tasks looking for radios)
        self._asked = {}            # browser -> the servers it named when it last looked for radios
        self._recording = None      # (the radio being recorded, the task)
        self._at = None             # (the loop, the server) of the last look
        self.finder = work.Finder(self._changed)

    async def start(self):
        if self.folder is not None:
            await asyncio.to_thread(self.folder.poll)

    def _state(self):
        state = {"monitor": None, "signals": [], "spans": []} if self.folder is None else self.folder.state()
        return {"type": Say.STATE, "view": "monitor", **state}

    def _work_state(self):
        self.work.poll()
        runs, unread = self.work.runs(), self.work.unread()
        about = {name: self.work.about(name) for name in (*runs, *unread)}
        return {"type": Say.WORK, "view": "monitor", "captures": self.work.captures(), "runs": runs, "unread": unread,
                "labels": {n: a["label"] for n, a in about.items() if a.get("label")},
                "started": {n: a["settings"] for n, a in about.items() if a.get("settings")},
                "summaries": {n: self.work.summary(n) for n in runs if n != self.work.running}, # (the one going changes all the time)
                "recording": self._recording and self._recording[0],
                "running": self.work.running, "code": self.work.code, "log": self.work.log(),
                "settings": self._settings if self.work.running else None, "paused": bool(self.work.running) and self._paused,
                "roots": self.folders.names()}

    def _of(self, ws):
        """What of the work state is a browser's own: the file its workbench holds"""
        bench = self.bench_of(ws)
        return {"file": bench.samples_file(), "opened": bench.opened()}

    async def join(self, ws, server):
        async with self._lock:
            await server.send(ws, self._state())
            self.chosen[ws] = [None, None]

    async def tell(self, ws, server):
        """The recordings and runs there are (after every view's state)"""
        now = self._work_state()
        if self._told is None: # (what `follow` says again only once it changes)
            self._told = now
        self._mine[ws] = mine = self._of(ws)
        await server.send(ws, {**now, **mine})

    def leave(self, ws):
        self.chosen.pop(ws, None)
        self._mine.pop(ws, None)
        looked = ws in self._asked
        self._asked.pop(ws, None)
        if looked and not self._asked: # (nobody is shown the radios)
            self.finder.idle()

    async def message(self, ws, msg, server):
        takes = {Ask.SELECT: self._select, Ask.START: self._start, Ask.HALT: self._halt, Ask.RUN: self._follow_run,
                 Ask.PAUSE: self._pause, Ask.RETRY: self._retry, Ask.TUNE: self._tune, Ask.RENAME: self._rename,
                 Ask.DELETE: self._delete, Ask.REOPEN: self._reopen, Ask.DEVICES: self._devices, Ask.TAKE: self._take,
                 Ask.RECORD: self._record, Ask.FIGURE: self._figure}
        try:
            await takes[msg.get("type")](ws, msg, server)
        except Exception as e: # (what the library refuses is for whoever asked: any of its errors)
            refused(f"monitor {msg.get('type')}", e)
            await server.send(ws, {"type": Say.ERROR, "view": "monitor", "text": str(e) or type(e).__name__})

    async def _figure(self, ws, msg, server):
        from . import figures
        plot, opts = str(msg.get("plot")), msg.get("opts")
        if plot not in figures.RUN_FIGURES:
            raise ValueError(_s.no_plot_of_a_run(plot=plot))
        async with self._lock:
            run = None if self.folder is None else self.folder.state()
        made = await asyncio.to_thread(figures.of_run, plot, run, opts if isinstance(opts, dict) else {})
        await server.send(ws, {"type": Say.FIGURE, "view": "monitor", "plot": plot, "figure": made})

    async def _select(self, ws, msg, server):
        key = msg.get("id")
        async with self._lock:
            tail = self.folder.tail(key) if isinstance(key, int) and self.folder is not None else None
            self.chosen[ws] = [key, tail]
            items = [] if tail is None else await asyncio.to_thread(tail.read)
            await server.send(ws, {"type": Say.MESSAGES, "view": "monitor", "id": key, "items": items, "reset": True})

    def _of_stream(self, msg):
        s = work.stream(msg)
        if s["fs"] is None:
            raise ValueError(_s.a_monitor_needs_the_sample_rate())
        args = [f"--device={s['device']}"]
        args += [f"--{key.replace('_', '-')}={s[key]}" for key in ("fs", "cf", "gain", "lo_offset", "fmt")
                 if s[key] is not None]
        return args, s["device"]

    def _of_capture(self, msg):
        path = self.work.capture(msg.get("name"))
        return [str(path.resolve())], path.stem

    def _of_file(self, ws, msg):
        return self.bench_of(ws).monitor_args()

    async def _start(self, ws, msg, server):
        bench = self.bench_of(ws)
        if From(msg.get("from")) is From.FILE and (opened := bench.opened()) and opened["kind"] != Kind.SAMPLES:
            await bench.process(ws, server) # (no spectrum to monitor: what codes and frames it holds is looked for)
            return
        of = {From.STREAM: self._of_stream, From.CAPTURE: self._of_capture, From.FILE: self._of_file}
        kind = From(msg.get("from"))
        args, name = of[kind](ws, msg) if kind is From.FILE else of[kind](msg)
        if msg.get("blind"):
            args.append("--blind")
        if bench.dest is not None and bench.dest.is_dir(): # (your own definitions, as the workbench has them)
            args.append(f"--config={bench.dest.resolve()}")
        started = {k: msg[k] for k in STARTED if k in msg}
        file = None
        if From(msg.get("from")) is From.FILE:
            file = bench.file_read()
            started["file"] = Path(file["path"]).name
        name = await asyncio.to_thread(self.work.start, args, name, started, file)
        self._settings, self._paused = started, False
        async with self._lock: # (the run shown is put away at once: this one writes nothing until its radio is open)
            self.folder, self._wanted = None, name
            for other in list(self.chosen):
                self.chosen[other] = [None, None]
                server.push(other, self._state())
        await self.follow(server)

    async def _halt(self, ws, msg, server):
        self.work.stop()

    async def _pause(self, ws, msg, server):
        self.work.tell({"pause": bool(msg.get("on"))})
        self._paused = bool(msg.get("on"))
        await self.follow(server)

    async def _retry(self, ws, msg, server):
        key = msg.get("id")
        if not isinstance(key, int):
            raise ValueError(_s.a_signal_s_number())
        self.work.tell({"retry": key})

    async def _tune(self, ws, msg, server):
        key, value = msg.get("key"), msg.get("value")
        if not isinstance(key, str) or not key or not isinstance(value, (str, int, float)):
            raise ValueError(_s.a_control_of_the_radio_and())
        self.work.tell({"set": key, "value": value})
        if key == "gain":
            self._settings = {**(self._settings or {}), "gain": str(value)}
            self.work.settings_are(self.work.running, self._settings)
        await self.follow(server)

    async def _rename(self, ws, msg, server):
        self.work.rename(msg.get("name"), msg.get("label"))
        await self.follow(server)

    async def _delete(self, ws, msg, server):
        names = msg.get("names")
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise ValueError(_s.the_runs_to_delete_as_names())
        async with self._lock:
            paths = {name: self.work.run(name) for name in names} # (all there are, and none going, before any goes)
            if self.work.running in paths:
                raise ValueError(_s.is_running_stop_it_first(work_running=self.work.running))
            for name, path in paths.items():
                if self.folder is not None and self.folder.path.resolve() == path.resolve():
                    self.folder = None
                    for other in list(self.chosen):
                        self.chosen[other] = [None, None]
                        server.push(other, self._state())
                await asyncio.to_thread(self.work.delete, name)
        await self.follow(server)

    async def _reopen(self, ws, msg, server):
        """The file run `name` was of, open in the workbench again, read as it was"""
        of = self.work.about(self.work.run(msg.get("name")).name).get("file")
        if of is None:
            raise ValueError(_s.that_run_was_not_of_a())
        await self.bench_of(ws).reopen(ws, server, of["path"], of["fs"], of["fmt"])

    async def _follow_run(self, ws, msg, server):
        path = self.work.run(msg.get("name"))
        async with self._lock:
            await self._show(path, server)

    async def _show(self, path, server):
        """Follow `path` instead, every browser told anew (the lock held)"""
        folder = Folder(path)
        await asyncio.to_thread(folder.poll)
        self.folder, self._wanted = folder, None
        for ws in list(self.chosen):
            self.chosen[ws] = [None, None]
            server.push(ws, self._state())

    async def _devices(self, ws, msg, server):
        self._asked[ws] = msg.get("servers")
        self._at = (asyncio.get_running_loop(), server)
        self._look(ws, server)

    def _look(self, ws, server):
        async def look(): # (it listens for a while: the browser's other messages don't wait for it)
            try:
                said = {"type": Say.DEVICES, **await asyncio.to_thread(self.finder, self._asked.get(ws))}
                if not self._asked: # (it left while this looked)
                    self.finder.idle()
            except Exception as e:
                refused("monitor devices", e)
                said = {"type": Say.ERROR, "text": str(e) or type(e).__name__}
            server.push(ws, {"view": "monitor", **said})
        task = asyncio.create_task(look())
        self._looking.add(task)
        task.add_done_callback(self._looking.discard)

    def _changed(self):
        """A radio or a server came, changed or went (on a thread of pysdrlib's): the browsers that look for radios are
        given the new list"""
        def tell():
            said = {"view": "monitor", "type": Say.DEVICES, **self.finder.found()}
            for ws in list(self._asked):
                self._at[1].push(ws, said)
        if self._at is not None:
            self._at[0].call_soon_threadsafe(tell)

    async def _record(self, ws, msg, server):
        """Record a stream into the work folder: a recording to monitor, or to open in the workbench"""
        radio, seconds = work.stream(msg), work.seconds(msg.get("seconds"), settings.work.SECONDS)
        if seconds > settings.work.RECORD:
            raise ValueError(_s.seconds_at_most(settings_work_record=settings.work.RECORD))
        if self._recording is not None:
            raise ValueError(_s.is_being_recorded_wait_for_it(recording=self._recording[0]))
        async def go():
            said = None
            try:
                path, text = await asyncio.to_thread(self.work.record, radio, seconds)
                said = {"type": Say.RECORDED, "name": path.name, "text": text}
            except Exception as e:
                refused("monitor record", e)
                said = {"type": Say.ERROR, "text": str(e) or type(e).__name__}
            finally:
                self._recording = None
            await self.follow(server) # (the recording is listed before it is said)
            server.push(ws, {"view": "monitor", **said})
        self._recording = (radio["device"], asyncio.create_task(go()))
        await self.follow(server)

    async def _take(self, ws, msg, server):
        if "recording" in msg:
            path = self.work.capture(msg["recording"])
            await self.bench_of(ws).take(ws, server, path, f"opened {path.name}")
            return
        key = msg.get("id")
        if self.folder is None:
            raise ValueError(_s.no_run_is_shown())
        if "region" in msg: # (a box drawn on the map, of a run of a file: that part of the file)
            low, high, first, last = (float(x) for x in msg["region"])
            path = self.folder.source_path()
            if not path.exists():
                raise ValueError(_s.run_read_no_file_a_box())
            await self.bench_of(ws).take(ws, server, path, "a box of " + self.folder.monitor["folder"],
                                         Region(low, high, first, last))
            return
        s = self.folder.signals.get(key, {})
        said = f"signal {key} of {self.folder.monitor['folder']}" + (
            f", identified as {s['profile']}: open that profile to receive it" if s.get("profile") else "")
        try:
            path = self.folder.capture(key)
        except ValueError: # (none kept: a run of a file of the server's is cut out of that file)
            path, low, high, first, last = self.folder.source_cut(key)
            if not self.folders.has(path):
                raise ValueError(_s.views_signal_has_no_samples_kept_rpps(v_key=key))
            await self.bench_of(ws).take(ws, server, path, said + ", cut out of its file", Region(low, high, first, last))
            return
        await self.bench_of(ws).take(ws, server, path, said)

    async def follow(self, server):
        async with self._lock:
            now = self._work_state()
            if self._wanted in now["runs"]:
                await self._show(self.work.run(self._wanted), server)
            update = None if self.folder is None else await asyncio.to_thread(self.folder.poll)
            told, self._told = self._told, now
            for ws, chosen in list(self.chosen.items()):
                if ws not in self.chosen: # (it left while another's messages were read)
                    continue
                mine = self._of(ws)
                if now != told or mine != self._mine.get(ws):
                    self._mine[ws] = mine
                    server.push(ws, {**now, **mine})
                key, tail = chosen
                if update is not None:
                    server.push(ws, {"type": Say.STATE if update.get("reset") else "update", "view": "monitor", **update})
                if self.folder is None:
                    continue
                if tail is None and key is not None: # (chosen before it was received)
                    tail = chosen[1] = self.folder.tail(key)
                if tail is not None and (items := await asyncio.to_thread(tail.read)):
                    server.push(ws, {"type": Say.MESSAGES, "view": "monitor", "id": key, "items": items, "reset": False})

@dataclass(frozen=True)
class _Work:
    """What a browser asks that changes the chain. what: as the page says it is doing; method: the Workbench's; args:
    its arguments from the browser's message; before, after: what to send ahead of and after the new state, from what
    the method returns; stopped: what to say of one stopped; stoppable; shared: an error is every browser's, and the
    state is sent after it too (a search leaves what it was); marks: set on the bench while it runs; own: the method
    is the Bench's (it opens a file: none need be open)"""
    what: str
    method: str
    args: Callable = lambda m: ()
    before: Callable = None
    after: Callable = None
    stopped: str = "stopped: nothing was changed"
    stoppable: bool = True
    shared: bool = False
    marks: tuple = ()
    own: bool = False

def _said(text):
    return {"type": Say.SAID, "text": text}

def _fields(found):
    return {"type": Say.FIELDS, **found}

def _checked(found):
    return {"type": Say.CHECKED, **found}

def _step(m):
    return int(m["step"]),

def _mod(m):
    return m.get("mod") or None,

WORK = {
    Ask.SEARCH: _Work("Search", "search", _mod, shared=True, marks=("searching",), stopped="stopped"),
    Ask.BUILD: _Work("Search and add", "build", _mod, after=_said, shared=True, marks=("searching", "building"),
                   stopped="stopped: what was found so far is kept (Undo takes it back)"),
    Ask.CUT: _Work("Cutting out", "select", lambda m: (int(m["layer"]), *(float(m[k]) for k in
                 ("f_low", "f_high", "t_low", "t_high")), bool(m.get("whole"))), after=_said),
    Ask.PROFILE: _Work("Opening a profile", "start_from", lambda m: (str(m["name"]),), after=_said),
    Ask.ROTATE: _Work("Rotating", "rotate", lambda m: (int(m["layer"]), float(m.get("degrees", 0)), bool(m.get("invert"))),
                    before=lambda moved: {"type": Say.MOVED, **moved}), # (before the state: the views follow the symbols)
    Ask.DEMODULATE: _Work("Demodulating", "demodulate", lambda m: (int(m["layer"]), str(m["mode"]), m.get("sps")), after=_said),
    Ask.SLICE: _Work("Slicing", "slice", lambda m: (int(m["layer"]), float(m["sps"]), float(m["offset"]), float(m["threshold"]), m.get("mode")),
                     after=_said),
    Ask.ERASE: _Work("Erasing", "erase", lambda m: (int(m["layer"]), [(int(a), None if b is None else int(b)) for a, b in m["spans"]],
                                                    bool(m.get("delete"))), after=_said),
    Ask.LABEL: _Work("Naming fields", "label", lambda m: (int(m["layer"]), list(m["fields"]), m.get("length")), after=_said),
    Ask.SUGGEST: _Work("Looking for fields", "suggest", lambda m: (int(m["layer"]), m.get("length")), after=_fields),
    Ask.CHECK: _Work("Looking for a check", "check", lambda m: (int(m["layer"]), int(m["start"]), int(m["bits"]), m.get("length")),
                     after=_checked),
    Ask.SOURCE: _Work("Reading again", "set_source", lambda m: (m.get("fs"), m.get("sps"), m.get("start"), m.get("seconds"))),
    Ask.APPLY: _Work("Adding", "apply", lambda m: (int(m["layer"]),)),
    Ask.OPEN_FOUND: _Work("Opening a profile", "open_found", lambda m: (int(m["layer"]),), after=_said),
    Ask.PREVIEW: _Work("Trying", "show", lambda m: (m.get("step"), None if m.get("found") is None else int(m["found"]))),
    Ask.DISCARD: _Work("Discarding", "unshow", stoppable=False),
    Ask.OPEN: _Work("Opening", "open_capture", lambda m: (str(m["name"]), m.get("profile") and str(m["profile"])), after=_said, own=True),
    Ask.ADD: _Work("Adding a step", "add", lambda m: tuple(m["steps"]) if "steps" in m else (m["step"],)),
    Ask.REPLACE: _Work("Changing a step", "replace", lambda m: (int(m["step"]), m["value"])),
    Ask.REMOVE: _Work("Removing a step", "remove", _step),
    Ask.MOVE: _Work("Moving a step", "move", lambda m: (int(m["step"]), int(m["to"]))),
    # (these move what undo holds first: not stopped part way)
    Ask.UNDO: _Work("Undo", "undo", stoppable=False),
    Ask.REDO: _Work("Redo", "redo", stoppable=False),
}

class _Stopped(BaseException):
    """Raised by the progress callback of work a browser stopped: not an Exception, so no handler on the way takes it"""

class Bench:
    """A page's workbench: one file at a time (the one given, the last the page sent or recorded, a signal a monitor
    kept); each page has its own (`App`)"""
    def __init__(self, work_, folders, shared, path=None, format=None, dest=None, **held):
        self.dest = None if dest is None else Path(dest)
        self.work, self.folders = work_, folders
        self._forms, self._usually, self._profiles = shared # (what every page is given of the library: read once)
        self._tabs, self._tab = [], 0 # the chains of the file: [workbench, name]; the one shown (the first is the file's own)
        self.bench = None if path is None else Workbench(path, format, dest, **held)
        self._fmt = held.get("fmt") # (the sample format of a raw file, for a monitor of it)
        self.browsers = set()
        self._surveys = set() # (tasks of surveys running)
        self._coming = {}    # browser -> {"name", "format", "kind", "fmt", "meta"} of the file whose bytes follow
        self._sent = None    # the folder the file a browser sent is in
        self._busy = set()   # (tasks of changes running)
        self._running = None # {"what", "stop": a threading.Event, "since"} of the change running

    @property
    def bench(self):
        """The workbench shown: the file's own or another chain of it (None: no file)"""
        return self._tabs[self._tab][0] if self._tabs else None

    @bench.setter
    def bench(self, bench):
        """A file: one chain, the file's own, in place of those there were (closed by `_replace`)"""
        self._tabs, self._tab = ([] if bench is None else [[bench, ""]]), 0

    @property
    def root(self):
        """The workbench of the file itself, whichever chain is shown"""
        return self._tabs[0][0] if self._tabs else None

    def close(self):
        if self._running is not None:
            self._running["stop"].set()
        for bench, _ in self._tabs:
            bench.close()
        if self._sent is not None:
            self._sent.cleanup()

    def _state(self):
        empty = {"file": None, "kind": None, "cf": None, "layers": [], "found": None, "searching": False, "mod": "qpsk",
                 "dest": None if self.dest is None else str(self.dest)}
        tabs = {"tabs": [name or (self.root.path.name if self.root else "") for _, name in self._tabs], "tab": self._tab}
        return {"type": Say.STATE, "view": "workbench", **(empty if self.bench is None else self.bench.state()), **tabs}

    def show_root(self):
        """The file's own chain shown (quietly: the change that follows tells the browsers)"""
        self._tab = 0

    async def _tab_shown(self, ws, server, msg):
        """Another chain of the file shown, for every browser"""
        if self._running is not None:
            raise ValueError(_s.is_running_wait_for_it_or(running_what=self._running['what']))
        k = int(msg["tab"])
        if not 0 <= k < len(self._tabs):
            raise ValueError(_s.no_such_tab())
        self._tab = k
        self._everyone(server)

    async def _tab_closed(self, ws, server, msg):
        if self._running is not None:
            raise ValueError(_s.is_running_wait_for_it_or(running_what=self._running['what']))
        k = int(msg["tab"])
        if not 1 <= k < len(self._tabs): # (the file's own stays)
            raise ValueError(_s.no_such_tab())
        self._tabs.pop(k)[0].close()
        self._tab = k - 1 if self._tab == k else self._tab - (self._tab > k)
        self._everyone(server)

    async def new_tab(self, ws, server, name, steps):
        """Another chain of the file, with what `steps()` gives for its steps, shown"""
        if self._running is not None:
            raise ValueError(_s.is_running_wait_for_it_or(running_what=self._running['what']))
        def call():
            tab = self.root.fork()
            try:
                tab.set_steps(steps())
            except BaseException:
                tab.close()
                raise
            self._tabs.append([tab, name])
            self._tab = len(self._tabs) - 1
        self._begin(ws, server, _Work("Demodulating", ""), call)

    async def join(self, ws, server):
        self.browsers.add(ws)
        await server.send(ws, {**self._state(), "forms": self._forms, "usually": self._usually, "profiles": self._profiles, "upload": settings.server.UPLOAD,
                               "version": __version__})
        if self._running is not None:
            await server.send(ws, self._busy_with(self._running))

    def leave(self, ws):
        self.browsers.discard(ws)
        self._coming.pop(ws, None)

    def _everyone(self, server):
        for ws in list(self.browsers):
            server.push(ws, self._state())

    async def _say(self, ws, server, obj):
        await server.send(ws, {"view": "workbench", **obj})

    def _open(self, coming, data):
        """The file a browser sent, in the workbench (the one there is stays when it can't be read)"""
        name = Path(str(coming["name"]).replace("\\", "/")).name
        if name in ("", ".", ".."):
            raise ValueError(_s.a_file_with_a_name())
        folder = tempfile.TemporaryDirectory(prefix="rpps-upload-")
        try:
            path = Path(folder.name)/name
            path.write_bytes(data)
            if coming["meta"] is not None: # (a SigMF recording: its data came as bytes, its metadata as text)
                meta = path.with_suffix(".sigmf-meta")
                meta.write_text(coming["meta"], encoding="utf-8")
                path = meta
            bench = Workbench(path, coming["format"], self.dest, kind=coming["kind"], fmt=coming["fmt"])
        except BaseException:
            folder.cleanup()
            raise
        self._replace(bench, folder, fmt=coming["fmt"])

    def _replace(self, bench, folder=None, fmt=None):
        """`bench` in place of the file there is"""
        for old, _ in self._tabs:
            old.close()
        if self._sent is not None:
            self._sent.cleanup()
        self.bench, self._sent, self._fmt = bench, folder, fmt

    def open_capture(self, name, profile=None):
        """The recording `name` of the work folder, open; with the steps of `profile` in its chain, if one is named"""
        self._replace(Workbench(self.work.capture(name), dest=self.dest))
        if profile:
            self.bench.start_from(profile)
            return f"opened {name} with {profile}"
        return f"opened {name}"

    def samples_file(self):
        """The name of the file open, when it is one a monitor can read"""
        b = self.root
        return b.path.name if b is not None and b.input.kind == "samples" else None

    def monitor_args(self):
        """-> (what `rpps monitor` is given to read the file open, a name for the run)"""
        from pysdrlib.file.sigmf import is_sigmf
        if self.samples_file() is None:
            raise ValueError(_s.open_a_file_of_samples_in())
        b = self.bench
        args = [str(b.path.resolve())]
        if not is_sigmf(args[0]):
            args += [f"--fs={b.input.Fs!r}"] + ([f"--fmt={self._fmt}"] if self._fmt else [])
        return args, b.path.stem

    def opened(self):
        """What is known of the file open: {"name", "kind", "fs" (None: the file says its own, or none is needed)}; None:
        no file"""
        from pysdrlib.file.sigmf import is_sigmf
        b = self.bench
        if b is None:
            return None
        said = b.input.kind == Kind.SAMPLES and not is_sigmf(str(b.path))
        return {"name": b.path.name, "kind": str(b.input.kind), "fs": b.input.Fs if said else None}

    async def process(self, ws, server):
        """Turn the browser to the workbench, and look for all that is in the file open (its codes, then its frames)"""
        if self._running is not None:
            raise ValueError(_s.is_running_wait_for_it_or(running_what=self._running['what']))
        await server.send(ws, {"type": Say.SHOW, "view": "workbench"})
        await self.message(ws, {"type": Ask.BUILD}, server)

    async def _browse(self, ws, server, msg):
        got = await asyncio.to_thread(self.folders.list, msg.get("root"), msg.get("path", ""))
        await server.send(ws, {"type": Say.FILES, "view": "workbench", **got})

    async def _pick(self, ws, server, msg):
        """A file of the server's folders, whole, in place of the one open"""
        path = self.folders.file(msg.get("root"), msg.get("path"))
        if self._running is not None:
            raise ValueError(_s.is_running_wait_for_it_or(running_what=self._running['what']))
        format, kind, fmt = (str(msg[k]) if msg.get(k) else None for k in ("format", "kind", "fmt"))
        def call():
            self._replace(Workbench(path, format, self.dest, kind=kind, fmt=fmt), fmt=fmt)
            return f"opened {path.name}"
        self._begin(ws, server, _Work("Opening", "", after=_said), call)

    def file_read(self):
        """-> the file open and how it is read: {"path", "fs" (None: the file says), "fmt" (None: too)}"""
        from pysdrlib.file.sigmf import is_sigmf
        b = self.bench
        path = str(b.path.resolve())
        return {"path": path, "fs": None if is_sigmf(path) else b.input.Fs, "fmt": self._fmt}

    async def reopen(self, ws, server, path, fs=None, fmt=None):
        """Open the file at `path` read as `file_read` said, unless it is the one open (whose steps stay)"""
        if self.samples_file() is not None and str(self.bench.path.resolve()) == path:
            return
        if not Path(path).is_file():
            raise ValueError(_s.is_gone_a_file_sent_from(path_path_name=Path(path).name))
        if self._running is not None:
            raise ValueError(_s.is_running_wait_for_it_or(running_what=self._running['what']))
        def call():
            self._replace(Workbench(path, dest=self.dest, fs=fs, fmt=fmt), fmt=fmt)
            return f"opened {Path(path).name}"
        self._begin(ws, server, _Work("Opening", "", after=_said), call)

    async def cut(self, ws, server, box):
        """Cut a box (Workbench.select's, of the whole file) out of the file open"""
        if self._running is not None:
            raise ValueError(_s.is_running_wait_for_it_or(running_what=self._running['what']))
        self._start(ws, server, Ask.CUT, {"layer": 0, "whole": True, **dict(zip(("f_low", "f_high", "t_low", "t_high"), box))})

    async def put(self, ws, server, what, steps):
        """Put what `steps()` gives in place of the chain's steps"""
        if self._running is not None:
            raise ValueError(_s.is_running_wait_for_it_or(running_what=self._running['what']))
        def call():
            self.bench.set_steps(steps())
        self._begin(ws, server, _Work(what, ""), call)

    async def take(self, ws, server, path, said, region=None):
        """Open the recording at `path` (a monitor's, of one signal) and turn the browser to it. region: the part of it
        to cut out (a signal of a run that kept no samples)"""
        if self._running is not None:
            raise ValueError(_s.is_running_wait_for_it_or(running_what=self._running['what']))
        def call():
            self._replace(Workbench(path, dest=self.dest))
            if region is not None:
                self.bench.cut(region)
            return said
        await server.send(ws, {"type": Say.SHOW, "view": "workbench"})
        self._begin(ws, server, _Work("Opening", "", after=_said), call)

    def _tell(self, server, obj):
        for ws in list(self.browsers):
            server.push(ws, {"view": "workbench", **obj})

    @staticmethod
    def _busy_with(running):
        return {"type": Say.BUSY, "view": "workbench", "what": running["what"], "seconds": time.monotonic() - running["since"]}

    async def _run(self, ws, server, running, asked, call):
        """One change of the chain, off the loop, so that what else a browser says (a stop among it) is heard: its
        events go to every browser, and `running["stop"]` set ends it at the next one"""
        loop = asyncio.get_running_loop()
        last = [0.0]
        def stop():
            if asked.stoppable and running["stop"].is_set():
                raise _Stopped
        def progress(ev):
            if (now := time.monotonic()) - last[0] >= settings.server.PROGRESS or ev.done == ev.total:
                last[0] = now
                loop.call_soon_threadsafe(self._tell, server, {"type": Say.PROGRESS, "text": ev.what, "done": ev.done,
                                                               "total": ev.total})
        def run():
            with events.stopping(stop), events.watching(progress):
                return call()
        self._tell(server, self._busy_with(running))
        after, changed = None, True
        try:
            done = await asyncio.to_thread(run)
        except _Stopped:
            after = _said(asked.stopped)
        except Exception as e: # (what the library refuses is for whoever asked: any of its errors)
            refused("workbench run", e)
            changed = asked.shared
            for to in list(self.browsers) if asked.shared else [ws]:
                server.push(to, {"type": Say.ERROR, "view": "workbench", "text": str(e) or type(e).__name__})
        else:
            if asked.before is not None:
                server.push(ws, {"view": "workbench", **asked.before(done)})
            if asked.after is not None:
                after = asked.after(done)
        finally:
            self._running = None
        if changed:
            self._everyone(server)
        if after is not None: # (queued after the state, which clears what was said)
            self._tell(server, after)
        self._tell(server, {"type": Say.IDLE})

    def _start(self, ws, server, kind, msg):
        asked = WORK[kind]
        method = getattr(self if asked.own else self.bench, asked.method)
        args = asked.args(msg) # (a message that lacks what it takes fails here)
        def call():
            return method(*args)
        self._begin(ws, server, asked, call)

    def _begin(self, ws, server, asked, call):
        self._running = running = {"what": asked.what, "stop": threading.Event(), "since": time.monotonic()}
        for mark in asked.marks:
            setattr(self.bench, mark, True)
        task = asyncio.create_task(self._run(ws, server, running, asked, call))
        self._busy.add(task)
        task.add_done_callback(self._busy.discard)

    async def _upload(self, ws, server, msg):
        self._coming[ws] = {"name": str(msg["name"]), **{k: str(msg[k]) if msg.get(k) else None
                                                         for k in ("format", "kind", "fmt", "meta")}}

    async def _stop(self, ws, server, msg):
        if self._running is not None:
            self._running["stop"].set()

    async def _view(self, ws, server, msg):
        layer = int(msg["layer"])
        if not 0 <= layer < len(self.bench.drawn()):
            return # (asked before the browser heard the chain got shorter, or another file came)
        head, data = await asyncio.to_thread(self.bench.view, layer, str(msg["plot"]), int(msg.get("start", 0)),
                                             int(msg.get("count", 0)), str(msg.get("mod") or "") or None,
                                             msg.get("opts") if isinstance(msg.get("opts"), dict) else None)
        await self._say(ws, server, {"type": Say.DATA, "pane": msg.get("pane"), **head})
        await ws.send(data) # (a browser's words are taken one at a time: these follow what says they are)

    async def _survey(self, ws, server, msg):
        """A survey takes a while: the browser's other messages don't wait for it"""
        layer = int(msg["layer"])
        if not 0 <= layer < len(self.bench.drawn()):
            return
        bench, start = self.bench, int(msg.get("start", 0))
        async def look():
            try:
                found = await asyncio.to_thread(bench.survey, layer, start)
                server.push(ws, {"view": "workbench", "type": Say.BOXES, "layer": layer, "items": plain(found)})
            except Exception as e: # (the chain may have changed under it, or what the library refuses)
                refused("workbench survey", e)
                server.push(ws, {"view": "workbench", "type": Say.ERROR, "text": str(e) or type(e).__name__})
        task = asyncio.create_task(look())
        self._surveys.add(task)
        task.add_done_callback(self._surveys.discard)

    async def _trace(self, ws, server, msg):
        layer = int(msg["layer"])
        if not 0 <= layer < len(self.bench.layers):
            return
        if msg.get("message") is None:
            spans = self.bench.trace(layer, int(msg["first"]), int(msg["stop"]))
        else:
            spans = self.bench.trace_message(layer, int(msg["message"]))
        await self._say(ws, server, {"type": Say.TRACED, "layer": layer, "spans": spans})

    async def _messages(self, ws, server, msg):
        layer = int(msg["layer"])
        if 0 <= layer < len(self.bench.drawn()):
            await self._say(ws, server, {"type": Say.MESSAGES, "pane": msg.get("pane"), "layer": layer,
                                         "items": plain(self.bench.messages(layer))})

    async def _save(self, ws, server, msg):
        if self._running is not None:
            raise ValueError(_s.is_running_wait_for_it_or(running_what=self._running['what']))
        name = str(msg["name"])
        try:
            files = await asyncio.to_thread(self.bench.save, name, None, bool(msg.get("replace")))
        except FileExistsError: # (the page asks whether to replace it, and asks again with "replace")
            await self._say(ws, server, {"type": Say.EXISTS, "name": name})
            return
        await self._say(ws, server, {"type": Say.SAVED, "files": [str(f) for f in files], "use": self.bench.use(name)})

    async def binary(self, ws, data, server):
        """The bytes of the file {"type": "upload"} announced"""
        if (coming := self._coming.pop(ws, None)) is None:
            return
        try:
            if self._running is not None:
                raise ValueError(_s.is_running_wait_for_it_or(running_what=self._running['what']))
            await asyncio.to_thread(self._open, coming, data)
        except Exception as e:
            refused("workbench upload", e)
            await self._say(ws, server, {"type": Say.ERROR, "text": str(e) or type(e).__name__})
            return
        self._everyone(server)

    async def message(self, ws, msg, server):
        kind = msg.get("type")
        anytime = {Ask.UPLOAD: self._upload, Ask.STOP: self._stop, # (these need no file open)
                   Ask.BROWSE: self._browse, Ask.PICK: self._pick}
        reads = {Ask.VIEW: self._view, Ask.MESSAGES: self._messages, Ask.SAVE: self._save, Ask.SURVEY: self._survey,
                 Ask.TRACE: self._trace, Ask.TAB: self._tab_shown, Ask.TAB_CLOSE: self._tab_closed}
        try:
            if kind in anytime:
                await anytime[kind](ws, server, msg)
                return
            if kind not in reads and kind not in WORK:
                return
            if self.bench is None and not (kind in WORK and WORK[kind].own):
                raise ValueError(_s.open_a_file_first())
            if kind in reads:
                await reads[kind](ws, server, msg)
            elif self._running is not None:
                raise ValueError(_s.is_running_wait_for_it_or(running_what=self._running['what']))
            else:
                self._start(ws, server, kind, msg)
        except Exception as e: # (what the library refuses is for whoever asked: any of its errors)
            refused(f"workbench {kind}", e)
            await self._say(ws, server, {"type": Say.ERROR, "text": str(e) or type(e).__name__})

class Bursts:
    """The bursts of the workbench's file (rpps.ui.bursts): every browser sees the same ones"""
    def __init__(self, bench):
        self.bench = bench
        self.browsers = set()
        self._of = None      # the Workbench whose file `found` is of
        self.found = None    # a bursts.Finding
        self._busy = None    # what is being done
        self._tasks = set()
        self._told = None    # the file as the browsers last heard it
        self._scan = None    # (the workbench, its Finding) of what `_measure` looked through

    async def start(self):
        pass

    def _file(self):
        return self.bench.samples_file()

    def _state(self):
        if self.bench.root is not self._of:
            self._of, self.found = self.bench.root, None
        return {"type": Say.STATE, "view": "bursts", "file": self._file(), "busy": self._busy,
                "found": None if self.found is None else self.found.state()}

    async def join(self, ws, server):
        self.browsers.add(ws)
        self._told = (self.bench.root, self._file())
        await server.send(ws, self._state())

    def leave(self, ws):
        self.browsers.discard(ws)

    def _tell(self, server, obj):
        for ws in list(self.browsers):
            server.push(ws, {"view": "bursts", **obj})

    async def follow(self, server):
        now = (self.bench.root, self._file())
        if now != self._told:
            self._told = now
            self._tell(server, self._state())

    def _find(self, msg):
        b = self.bench.root
        if self._file() is None:
            raise ValueError(_s.open_a_file_of_samples_in())
        by_hand = self.found.told if self.found is not None and b is self._of else []
        self._of, self.found = b, Finding(b.input, b.cf or 0.0)
        for told in by_hand: # (the systems set up by hand stay)
            self.found.add_by_hand(**told)
        return self._state()

    def _add(self, msg):
        b = self.bench.root
        if self._file() is None:
            raise ValueError(_s.open_a_file_of_samples_in())
        if self.found is None or b is not self._of:
            self._of, self.found = b, Finding.empty(b.input, b.cf or 0.0)
        f = lambda k, default=0.0: float(msg.get(k) or default) # (Hz and seconds, as the page converts them)
        self.found.add_by_hand(f("center"), f("width"), f("length"), f("period"), f("spacing"), int(msg.get("count") or 1),
                               f("start"), bool(msg.get("hops", True)))
        return self._state()

    def _measure(self, msg):
        b = self.bench.root
        if self._file() is None:
            raise ValueError(_s.open_a_file_of_samples_in())
        if self._scan is None or self._scan[0] is not b:
            have = self.found if self.found is not None and self._of is b and self.found.scanned else None
            self._scan = (b, have or Finding(b.input, b.cf or 0.0))
        first, last = msg.get("first"), msg.get("last")
        said = self._scan[1].measure(float(msg["low"]), float(msg["high"]), None if first is None else float(first),
                                     None if last is None else float(last))
        return {"type": Say.MEASURED, **said}

    def _plan(self, msg):
        return {"type": Say.PLAN, **self._have().plan(int(msg["group"]))}

    def _try(self, msg):
        return {"type": Say.TRIAL, **self._have().trial(int(msg["group"]))}

    def _save(self, msg):
        file = self._have().save(int(msg["group"]), str(msg["name"]), self.bench.dest)
        return {"type": Say.SAVED, "files": [str(file)]}

    def _have(self):
        if self.found is None or self.bench.root is not self._of:
            raise ValueError(_s.find_the_bursts_first())
        return self.found

    async def _work(self, ws, server, what, method, msg):
        self._busy = what
        self._tell(server, {"type": Say.BUSY, "what": what})
        try:
            said = await asyncio.to_thread(method, msg)
        except Exception as e: # (what the library refuses is for whoever asked: any of its errors)
            refused(f"bursts {what}", e)
            server.push(ws, {"type": Say.ERROR, "view": "bursts", "text": str(e) or type(e).__name__})
        else:
            self._busy = None
            if said["type"] == Say.STATE:
                said = self._state()
            self._tell(server, said)
        finally:
            self._busy = None
            self._tell(server, {"type": Say.IDLE})

    async def message(self, ws, msg, server):
        does = {Ask.FIND_BURSTS: ("finding the bursts", self._find), Ask.BURSTS_PLAN: ("learning the time plan", self._plan),
                Ask.BURSTS_TRY: ("trying what it is", self._try), Ask.BURSTS_SAVE: ("saving", self._save),
                Ask.BURSTS_ADD: ("setting up the system", self._add),
                Ask.BURSTS_MEASURE: ("looking in the box", self._measure)}
        try:
            if msg.get("type") == Ask.BURSTS_OPEN:
                region = self._have().region(int(msg["burst"]))
                self.bench.show_root() # (a burst is of the file: cut from its own chain)
                await self.bench.cut(ws, server, region)
                return
            if msg.get("type") == Ask.BURSTS_DEMOD:
                found, k = self._have(), int(msg["group"])
                await self.bench.new_tab(ws, server, f"System {k + 1}", lambda: found.steps(k))
                return
            if self._busy is not None:
                raise ValueError(_s.wait_for_it(busy=self._busy))
            task = asyncio.create_task(self._work(ws, server, *does[msg.get("type")], msg))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        except Exception as e:
            refused(f"bursts {msg.get('type')}", e)
            await server.send(ws, {"type": Say.ERROR, "view": "bursts", "text": str(e) or type(e).__name__})

class Compose:
    """The generator: a message composed for a profile's transmitter, made into a recording (opened in the workbench to
    look at), and, where the server was started to, sent (rpps.ui.generator)"""
    def __init__(self, work_, allow_tx=False):
        self.generator = Generator(work_, allow_tx)
        self.browsers = set()
        self._busy = False
        self._tasks = set()
        self.tap, self._told, self.dest = None, None, None

    async def start(self):
        self._profiles = await asyncio.to_thread(profiles)

    def _state(self):
        return {"type": Say.STATE, "view": "generator", "profiles": self._profiles, "tx": self.generator.allow_tx}

    def _tap(self):
        return {"type": Say.TAP, "view": "generator", "tap": None if self.tap is None else self.tap.state()}

    async def join(self, ws, server):
        self.browsers.add(ws)
        await server.send(ws, self._state())
        if self.tap is not None:
            await server.send(ws, self._tap())

    def leave(self, ws):
        self.browsers.discard(ws)

    async def follow(self, server):
        if self.tap is not None and (now := (self.tap, self.tap.version)) != self._told:
            self._told = now
            for ws in list(self.browsers):
                server.push(ws, self._tap())

    def close(self):
        if self.tap is not None:
            self.tap.stop()

    async def message(self, ws, msg, server):
        kind = msg.get("type")
        g = self.generator
        if kind == Ask.GEN_UNTAP:
            if self.tap is not None:
                await asyncio.to_thread(self.tap.stop)
                await self.follow(server)
            return
        asks = kind in (Ask.GEN_FORM, Ask.GEN_STEPS) # (what only reads is answered whatever else goes on)
        if not asks:
            if self._busy:
                await server.send(ws, {"type": Say.ERROR, "view": "generator", "text": "one thing at a time: wait for the last"})
                return
            self._busy = True
        task = asyncio.create_task(self._do(ws, kind, msg, server)) # (a long sweep holds up no other message)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _do(self, ws, kind, msg, server):
        g = self.generator
        try:
            steps = msg.get("steps") # (None: the profile as it is)
            if kind == Ask.GEN_FORM:
                got = await asyncio.to_thread(g.form, str(msg.get("profile", "")), steps)
                server.push(ws, {"type": Say.FORM, "view": "generator", "profile": msg.get("profile", ""), **got})
            elif kind == Ask.GEN_STEPS:
                name = str(msg.get("profile", ""))
                got = await asyncio.to_thread(g.steps, name) if name else []
                server.push(ws, {"type": Say.STEPS, "view": "generator", "profile": name, "steps": got,
                                 "forms": await asyncio.to_thread(forms)})
            elif kind == Ask.GEN_TAP:
                if self.tap is not None and self.tap.state()["running"]:
                    raise ValueError(_s.a_tap_is_being_sent_stop())
                fields = msg.get("fields") if isinstance(msg.get("fields"), dict) else {}
                config = [self.dest.resolve()] if self.dest is not None and self.dest.is_dir() else []
                self.tap = await asyncio.to_thread(
                    g.tap, str(msg.get("interface", "")), work.stream({**msg, "via": "radio"}), str(msg.get("profile", "")),
                    msg.get("rate"), fields, steps, msg.get("carry") != "rule", config)
                await self.follow(server)
            elif kind == Ask.GEN_MAKE:
                fields = msg.get("fields") if isinstance(msg.get("fields"), dict) else {}
                args = (str(msg.get("profile", "")), msg.get("rate"), str(msg.get("kind") or "hex"), str(msg.get("data", "")))
                fuzz = int(work.number(msg.get("fuzz") or 0, "made wrong", -1))
                sweeps = msg.get("sweeps") if isinstance(msg.get("sweeps"), dict) else {}
                if sweeps or fuzz:
                    name, said = await asyncio.to_thread(g.sweep, *args, sweeps, fields, fuzz, int(msg.get("seed") or 0), msg.get("gap"), steps)
                else:
                    name, said = await asyncio.to_thread(g.make, *args, fields, msg.get("repeat"), msg.get("gap"), int(msg.get("seed") or 0), steps)
                server.push(ws, {"type": Say.MADE, "view": "generator", "name": name, "text": said})
            elif kind == Ask.GEN_SEND:
                said = await asyncio.to_thread(g.send, str(msg["name"]), work.stream({**msg, "via": "radio"}), msg.get("repeat"))
                server.push(ws, {"type": Say.SENT, "view": "generator", "text": said})
        except Exception as e: # (what the library refuses is for whoever asked: any of its errors)
            refused(f"generator {kind}", e)
            server.push(ws, {"type": Say.ERROR, "view": "generator", "text": str(e) or type(e).__name__})
        finally:
            if kind not in (Ask.GEN_FORM, Ask.GEN_STEPS):
                self._busy = False

class Catalogue:
    """The profiles and definitions: which there are, what each does, and what can be asked of them (rpps.ui.profiles).
    Nothing is read until a page asks, and what takes a while holds up none of the browser's other messages"""
    def __init__(self, dest):
        self.dest = dest
        self._tasks = set()
        self._stopping = set() # (the definitions whose charts of what they do were given up on)

    async def start(self):
        pass

    async def join(self, ws, server):
        await server.send(ws, {"type": Say.STATE, "view": "profiles"})

    def leave(self, ws):
        pass

    def _created(self, msg):
        if self.dest is None:
            raise ValueError(_s.this_server_has_nowhere_to_save())
        return library.created(msg.get("ref"), msg.get("name"), self.dest)

    async def message(self, ws, msg, server):
        does = {Ask.PROFILES: (Say.PROFILES, lambda m: library.listing()),
                Ask.DEFINITION: (Say.DEFINITION, lambda m: library.shown(m.get("ref"))),
                Ask.DEFINITIONS: (Say.DEFINITIONS, lambda m: library.definitions()),
                Ask.SOURCES: (Say.SOURCES, lambda m: library.sources(m.get("ref"), m.get("uses") or ())),
                Ask.TRY: (Say.TRIED, lambda m: library.tried(m.get("ref"), m)),
                Ask.BEHAVIOR: (Say.BEHAVED, lambda m: library.behaved(m.get("ref"), progress(m))),
                Ask.FRAME: (Say.FRAME, lambda m: {"key": m.get("key"), "layout": library.laid_out(m.get("message"))}),
                Ask.NEAR: (Say.NEAR, lambda m: {"key": m.get("key"), **library.near(m)}),
                Ask.NEW_PROFILE: (Say.CREATED, self._created)}
        loop = asyncio.get_running_loop()
        if msg.get("type") == Ask.BEHAVIOR_STOP:
            self._stopping.add(msg.get("ref"))
            return
        if msg.get("type") == Ask.BEHAVIOR:
            self._stopping.discard(msg.get("ref"))
        def progress(m):
            def say(fraction, text):
                if m.get("ref") in self._stopping:
                    raise previews.Stopped()
                loop.call_soon_threadsafe(server.push, ws, {"view": "profiles", "type": Say.BEHAVING, "ref": m.get("ref"), "fraction": round(float(fraction), 3), "text": text})
            return say
        async def go():
            try:
                say, method = does[msg.get("type")]
                said = {"type": say, **await asyncio.to_thread(method, msg)}
            except Exception as e: # (what the library refuses is for whoever asked: any of its errors)
                refused(f"profiles {msg.get('type')}", e)
                said = {"type": Say.ERROR, "asked": msg.get("type"), "ref": msg.get("ref"), "key": msg.get("key"),
                        "text": str(e) or type(e).__name__}
            server.push(ws, {"view": "profiles", **said})
        task = asyncio.create_task(go())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

class _Session:
    """What a page has of its own (a tab: the id it connects with, kept over a reconnection): its workbench, and the
    bursts of that file. What is shared is the work folder and the monitor's run, not a chain"""
    def __init__(self, bench, anonymous):
        self.bench, self.bursts, self.anonymous = bench, Bursts(bench), anonymous
        self.left = None # when its last socket went (None: one is there)

    def close(self):
        self.bench.close()

class App:
    """The views of a path: a folder is a monitor's, a file opens in the workbench, None: nothing yet. Each page has a
    workbench of its own, kept for `settings.server.KEEP` seconds after it goes (a page that reconnects has it again)"""
    def __init__(self, path=None, format=None, dest=None, work_folder="rpps_work", allow_tx=False, files=(), **held):
        if path is not None:
            path = Path(path)
            if not path.exists():
                raise ValueError(_s.no_such_file_or_folder(path=path))
        self._folder = path is not None and path.is_dir()
        self.work = Work(work_folder)
        self.folders = Folders(files)
        self._first = (None if self._folder else path, format, dest, held) # (what a new page's workbench opens)
        self.sessions = {}   # id -> _Session
        self._joining = asyncio.Lock() # (two sockets of one page that come together are one session)
        self._held = []      # upload folders of pages that went, which a run still reads
        self._of = {}        # browser -> its _Session
        self.monitor = Monitor(path if self._folder else None, self.work, self.bench_of, self.folders)
        self.compose = Compose(self.work, allow_tx)
        self.compose.dest = None if dest is None else Path(dest)
        self.catalogue = Catalogue(None if dest is None else Path(dest))

    async def start(self):
        # (what every page's workbench is given of the library: seconds to read, so not before the address is up)
        self._reading = asyncio.create_task(asyncio.to_thread(lambda: (forms(), usually(), profiles())))
        for view in (self.monitor, self.compose, self.catalogue):
            await view.start()

    def close(self):
        for s in self.sessions.values():
            s.close()
        self.work.close()
        self._release(True)
        self.compose.close()
        self.monitor.finder.close()

    def bench_of(self, ws):
        """The Bench of a browser (a page's own)"""
        return self._of[ws].bench

    def _session(self, anonymous):
        path, format, dest, held = self._first
        return _Session(Bench(self.work, self.folders, self._shared, path, format, dest, **held), anonymous)

    async def join(self, ws, server, session=None):
        """`session`: the id the page keeps for its tab, so that a reconnection has its workbench back"""
        async with self._joining:
            s = self.sessions.get(session) if session else None
            if s is None:
                self._shared = await asyncio.shield(self._reading)
                s = await asyncio.to_thread(self._session, not session)
                self.sessions[session or f"ws{id(ws)}"] = s
            s.left = None
        self._of[ws] = s
        # (the page opens on the view of the first state it is sent)
        views = (self.monitor, s.bench) if self._folder else (s.bench, self.monitor)
        for view in views + (s.bursts, self.compose, self.catalogue):
            await view.join(ws, server)
        await self.monitor.tell(ws, server)

    def leave(self, ws):
        s = self._of.pop(ws, None)
        for view in (self.monitor, self.compose, self.catalogue) + (() if s is None else (s.bench, s.bursts)):
            view.leave(ws)
        if s is not None and not s.bench.browsers:
            s.left = time.monotonic()
            if s.anonymous:
                self._forget(s)

    def _reads(self, folder):
        """Whether the run going reads a file in the temporary `folder` (the page's upload)"""
        running = self.work.running
        of = (self.work.about(running).get("file") or {}).get("path") if running else None
        return of is not None and Path(of).resolve().is_relative_to(Path(folder.name).resolve())

    def _forget(self, s):
        for key in [k for k, v in self.sessions.items() if v is s]:
            del self.sessions[key]
        sent = s.bench._sent
        if sent is not None and self._reads(sent): # (a run goes on when its page is closed: its file stays until it ends)
            s.bench._sent = None
            self._held.append(sent)
        s.close()

    def _release(self, everything=False):
        for folder in list(self._held):
            if everything or not self._reads(folder):
                self._held.remove(folder)
                folder.cleanup()

    async def message(self, ws, msg, server):
        s = self._of[ws]
        of = {self.monitor: (Ask.SELECT, Ask.TAKE, Ask.START, Ask.HALT, Ask.PAUSE, Ask.RETRY, Ask.TUNE, Ask.RUN, Ask.RENAME, Ask.DELETE, Ask.REOPEN,
                           Ask.DEVICES, Ask.RECORD, Ask.FIGURE),
              s.bursts: (Ask.FIND_BURSTS, Ask.BURSTS_PLAN, Ask.BURSTS_TRY, Ask.BURSTS_SAVE, Ask.BURSTS_OPEN, Ask.BURSTS_DEMOD, Ask.BURSTS_ADD, Ask.BURSTS_MEASURE),
              self.compose: (Ask.GEN_FORM, Ask.GEN_MAKE, Ask.GEN_SEND, Ask.GEN_STEPS, Ask.GEN_TAP, Ask.GEN_UNTAP),
              self.catalogue: (Ask.PROFILES, Ask.DEFINITION, Ask.DEFINITIONS, Ask.SOURCES, Ask.TRY, Ask.BEHAVIOR, Ask.BEHAVIOR_STOP, Ask.FRAME, Ask.NEAR, Ask.NEW_PROFILE)}
        view = next((view for view, takes in of.items() if msg.get("type") in takes), s.bench)
        await view.message(ws, msg, server)

    async def binary(self, ws, data, server):
        await self._of[ws].bench.binary(ws, data, server)

    def download(self, kind, query):
        """A file the page asks for -> (its name, content type, bytes) (rpps.ui.download); ValueError: there is none.
        query["session"]: the page's, for what is of its workbench (the only page there is, where none is said)"""
        kind = download.Download(kind)
        if kind == download.Download.CAPTURE:
            name = str(query.get("name"))
            return download.recording(self.work.capture(name).with_suffix(".sigmf-meta"), Path(name).stem)
        if kind in (download.Download.PROFILE, download.Download.BITS, download.Download.MESSAGES, download.Download.PCAP,
                    download.Download.SAMPLES):
            s = self.sessions.get(query.get("session"))
            if s is None and len(self.sessions) == 1:
                s = next(iter(self.sessions.values()))
            if s is None or s.bench.bench is None:
                raise ValueError(_s.open_a_file_first())
            return download.of_workbench(s.bench.bench, kind, query)
        if self.monitor.folder is None:
            raise ValueError(_s.no_run_is_shown())
        return download.of_run(self.monitor.folder, kind, query)

    async def follow(self, server):
        await self.monitor.follow(server)
        for s in list(self.sessions.values()):
            await s.bursts.follow(server)
            if s.left is not None and time.monotonic() - s.left > settings.server.KEEP:
                self._forget(s)
        self._release()
        await self.compose.follow(server)
