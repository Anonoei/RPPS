"""What each view says over the socket (rpps.ui, **The socket**): `Server` gives a browser's words to `App`, which has
the views there are: the workbench always, and the monitor when a folder is served"""
import asyncio
import tempfile
import threading
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Callable

from .. import __version__, events
from . import settings
from .folder import Folder, plain
from .workbench import Workbench, forms, profiles

class Ask(StrEnum):
    """What a browser says (its message's "type")"""
    UPLOAD = "upload"
    STOP = "stop"
    VIEW = "view"
    MESSAGES = "messages"
    SAVE = "save"
    SEARCH = "search"
    BUILD = "build"
    CUT = "cut"
    PROFILE = "profile"
    ROTATE = "rotate"
    SOURCE = "source"
    APPLY = "apply"
    ADD = "add"
    REPLACE = "replace"
    REMOVE = "remove"
    MOVE = "move"
    UNDO = "undo"
    REDO = "redo"
    SELECT = "select" # (the monitor's: a signal chosen)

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
    SAVED = "saved"
    ERROR = "error"

class Monitor:
    """A monitor's folder: followed, and the messages of the signal each browser chose"""
    def __init__(self, path):
        self.folder = Folder(path)
        self.chosen = {} # browser -> [signal, its Tail]
        self._lock = asyncio.Lock() # (one at the folder at a time, and a browser's state before its updates)

    async def start(self):
        await asyncio.to_thread(self.folder.poll)

    async def join(self, ws, server):
        async with self._lock:
            await server.send(ws, {"type": Say.STATE, "view": "monitor", **self.folder.state()})
            self.chosen[ws] = [None, None]

    def leave(self, ws):
        self.chosen.pop(ws, None)

    async def message(self, ws, msg, server):
        if msg.get("type") != Ask.SELECT:
            return
        key = msg.get("id")
        async with self._lock:
            tail = self.folder.tail(key) if isinstance(key, int) else None
            self.chosen[ws] = [key, tail]
            items = [] if tail is None else await asyncio.to_thread(tail.read)
            await server.send(ws, {"type": Say.MESSAGES, "view": "monitor", "id": key, "items": items, "reset": True})

    async def follow(self, server):
        async with self._lock:
            update = await asyncio.to_thread(self.folder.poll)
            for ws, chosen in list(self.chosen.items()):
                key, tail = chosen
                if update is not None:
                    server.push(ws, {"type": Say.STATE if update.get("reset") else "update", "view": "monitor", **update})
                if tail is None and key is not None: # (chosen before it was received)
                    tail = chosen[1] = self.folder.tail(key)
                if tail is not None and (items := await asyncio.to_thread(tail.read)):
                    server.push(ws, {"type": Say.MESSAGES, "view": "monitor", "id": key, "items": items, "reset": False})

@dataclass(frozen=True)
class _Work:
    """What a browser asks that changes the chain. what: as the page says it is doing; method: the Workbench's; args:
    its arguments from the browser's message; before, after: what to send ahead of and after the new state, from what
    the method returns; stopped: what to say of one stopped; stoppable; shared: an error is every browser's, and the
    state is sent after it too (a search leaves what it was); marks: set on the bench while it runs"""
    what: str
    method: str
    args: Callable = lambda m: ()
    before: Callable = None
    after: Callable = None
    stopped: str = "stopped: nothing was changed"
    stoppable: bool = True
    shared: bool = False
    marks: tuple = ()

def _said(text):
    return {"type": Say.SAID, "text": text}

def _step(m):
    return int(m["step"]),

def _mod(m):
    return m.get("mod") or None,

WORK = {
    Ask.SEARCH: _Work("Search", "search", _mod, shared=True, marks=("searching",), stopped="stopped"),
    Ask.BUILD: _Work("Search all", "build", _mod, after=_said, shared=True, marks=("searching", "building"),
                   stopped="stopped: what was found so far is kept (Undo takes it back)"),
    Ask.CUT: _Work("Cutting out", "select", lambda m: (int(m["layer"]), *(float(m[k]) for k in
                 ("f_low", "f_high", "t_low", "t_high")), bool(m.get("whole"))), after=_said),
    Ask.PROFILE: _Work("Opening a profile", "start_from", lambda m: (str(m["name"]),), after=_said),
    Ask.ROTATE: _Work("Rotating", "rotate", lambda m: (int(m["layer"]), float(m.get("degrees", 0)), bool(m.get("invert"))),
                    before=lambda moved: {"type": Say.MOVED, **moved}), # (before the state: the views follow the symbols)
    Ask.SOURCE: _Work("Reading again", "set_source", lambda m: (m.get("fs"), m.get("sps"), m.get("start"), m.get("seconds"))),
    Ask.APPLY: _Work("Adding", "apply", lambda m: (int(m["layer"]),)),
    Ask.ADD: _Work("Adding a step", "add", lambda m: (m["step"],)),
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
    """The workbench: one file at a time, the one given or the last a browser sent; every browser sees the same one"""
    def __init__(self, path=None, format=None, dest=None, **source):
        self.dest = dest
        self.bench = None if path is None else Workbench(path, format, dest, **source)
        self.browsers = set()
        self._coming = {}    # browser -> {"name", "format", "kind", "fmt", "meta"} of the file whose bytes follow
        self._sent = None    # the folder the file a browser sent is in
        self._busy = set()   # (tasks of changes running)
        self._running = None # {"what", "stop": a threading.Event, "since"} of the change running

    async def start(self):
        self._forms = await asyncio.to_thread(forms)
        self._profiles = await asyncio.to_thread(profiles)

    def close(self):
        if self._running is not None:
            self._running["stop"].set()
        if self.bench is not None:
            self.bench.close()
        if self._sent is not None:
            self._sent.cleanup()

    def _state(self):
        empty = {"file": None, "kind": None, "layers": [], "found": None, "searching": False, "mod": "qpsk",
                 "dest": None if self.dest is None else str(self.dest)}
        return {"type": Say.STATE, "view": "workbench", **(empty if self.bench is None else self.bench.state())}

    async def join(self, ws, server):
        self.browsers.add(ws)
        await server.send(ws, {**self._state(), "forms": self._forms, "profiles": self._profiles, "upload": settings.server.UPLOAD,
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
            raise ValueError("a file with a name")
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
        self.close()
        self.bench, self._sent = bench, folder

    def _tell(self, server, obj):
        for ws in list(self.browsers):
            server.push(ws, {"view": "workbench", **obj})

    @staticmethod
    def _busy_with(running):
        return {"type": Say.BUSY, "view": "workbench", "what": running["what"], "seconds": time.monotonic() - running["since"]}

    async def _run(self, ws, server, running, work, call):
        """One change of the chain, off the loop, so that what else a browser says (a stop among it) is heard: its
        events go to every browser, and `running["stop"]` set ends it at the next one"""
        loop = asyncio.get_running_loop()
        last = [0.0]
        def stop():
            if work.stoppable and running["stop"].is_set():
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
            after = _said(work.stopped)
        except Exception as e: # (what the library refuses is for whoever asked: any of its errors)
            changed = work.shared
            for to in list(self.browsers) if work.shared else [ws]:
                server.push(to, {"type": Say.ERROR, "view": "workbench", "text": str(e) or type(e).__name__})
        else:
            if work.before is not None:
                server.push(ws, {"view": "workbench", **work.before(done)})
            if work.after is not None:
                after = work.after(done)
        finally:
            self._running = None
        if changed:
            self._everyone(server)
        if after is not None: # (queued after the state, which clears what was said)
            self._tell(server, after)
        self._tell(server, {"type": Say.IDLE})

    def _start(self, ws, server, kind, msg):
        work, b = WORK[kind], self.bench
        method, args = getattr(b, work.method), work.args(msg) # (a message that lacks what it takes fails here)
        self._running = running = {"what": work.what, "stop": threading.Event(), "since": time.monotonic()}
        for mark in work.marks:
            setattr(b, mark, True)
        task = asyncio.create_task(self._run(ws, server, running, work, lambda: method(*args)))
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
        if not 0 <= layer < len(self.bench.layers):
            return # (asked before the browser heard the chain got shorter, or another file came)
        head, data = await asyncio.to_thread(self.bench.view, layer, str(msg["plot"]), int(msg.get("start", 0)),
                                             int(msg.get("count", 0)), str(msg.get("mod") or "") or None)
        await self._say(ws, server, {"type": Say.DATA, "pane": msg.get("pane"), **head})
        await ws.send(data) # (a browser's words are taken one at a time: these follow what says they are)

    async def _messages(self, ws, server, msg):
        layer = int(msg["layer"])
        if 0 <= layer < len(self.bench.layers):
            await self._say(ws, server, {"type": Say.MESSAGES, "pane": msg.get("pane"), "layer": layer,
                                         "items": plain(self.bench.messages(layer))})

    async def _save(self, ws, server, msg):
        if self._running is not None:
            raise ValueError(f"{self._running['what']} is running: wait for it, or stop it")
        name = str(msg["name"])
        files = await asyncio.to_thread(self.bench.save, name)
        await self._say(ws, server, {"type": Say.SAVED, "files": [str(f) for f in files], "use": self.bench.use(name)})

    async def binary(self, ws, data, server):
        """The bytes of the file {"type": "upload"} announced"""
        if (coming := self._coming.pop(ws, None)) is None:
            return
        try:
            if self._running is not None:
                raise ValueError(f"{self._running['what']} is running: wait for it, or stop it")
            await asyncio.to_thread(self._open, coming, data)
        except Exception as e:
            await self._say(ws, server, {"type": Say.ERROR, "text": str(e) or type(e).__name__})
            return
        self._everyone(server)

    async def message(self, ws, msg, server):
        kind = msg.get("type")
        anytime = {Ask.UPLOAD: self._upload, Ask.STOP: self._stop} # (these need no file open)
        reads = {Ask.VIEW: self._view, Ask.MESSAGES: self._messages, Ask.SAVE: self._save}
        try:
            if kind in anytime:
                await anytime[kind](ws, server, msg)
                return
            if kind not in reads and kind not in WORK:
                return
            if self.bench is None:
                raise ValueError("open a file first")
            if kind in reads:
                await reads[kind](ws, server, msg)
            elif self._running is not None:
                raise ValueError(f"{self._running['what']} is running: wait for it, or stop it")
            else:
                self._start(ws, server, kind, msg)
        except Exception as e: # (what the library refuses is for whoever asked: any of its errors)
            await self._say(ws, server, {"type": Say.ERROR, "text": str(e) or type(e).__name__})

class App:
    """The views of a path: a folder is a monitor's, a file opens in the workbench, None: nothing yet"""
    def __init__(self, path=None, format=None, dest=None, **source):
        if path is not None:
            path = Path(path)
            if not path.exists():
                raise ValueError(f"{path}: no such file or folder")
        self.monitor = Monitor(path) if path is not None and path.is_dir() else None
        self.bench = Bench(None if self.monitor is not None else path, format, dest, **source)

    async def start(self):
        if self.monitor is not None:
            await self.monitor.start()
        await self.bench.start()

    def close(self):
        self.bench.close()

    async def join(self, ws, server):
        if self.monitor is not None:
            await self.monitor.join(ws, server) # (the first state: the view the page opens on)
        await self.bench.join(ws, server)

    def leave(self, ws):
        if self.monitor is not None:
            self.monitor.leave(ws)
        self.bench.leave(ws)

    async def message(self, ws, msg, server):
        if msg.get("type") == Ask.SELECT:
            if self.monitor is not None:
                await self.monitor.message(ws, msg, server)
        else:
            await self.bench.message(ws, msg, server)

    async def binary(self, ws, data, server):
        await self.bench.binary(ws, data, server)

    async def follow(self, server):
        if self.monitor is not None:
            await self.monitor.follow(server)
