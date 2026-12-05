"""Looking at files: listings, fingerprints, and the config tree kept as one file (`rpps cache`) (rpps._config)"""
from pathlib import Path
import contextlib
import json
import os
import sys
import time
from . import current
from . import paths
from .common import PATH_CONFIG
from .paths import roots
from .. import _env

SNAPSHOT_FORMAT = 1

class _Snap:
    """The definition files below some config directories, as read once: path -> (modification time, text)"""
    def __init__(self, roots, files):
        self.roots, self.files = tuple(roots), files
        self.dirs = {os.path.dirname(f) for f in files}
        for d in list(self.dirs): # (every directory above one with a file, up to a root)
            while d not in self.roots and os.path.dirname(d) != d:
                d = os.path.dirname(d)
                self.dirs.add(d)
        self.dirs.update(self.roots)
        self.kids: dict = {}
        for d in self.dirs:
            self.kids.setdefault(os.path.dirname(d), []).append(d)

    def below(self, base):
        pre = os.path.join(str(base), "")
        return [f for f in self.files if f.startswith(pre)]

def cache_dir():
    """The directory the snapshots are kept in ($RPPS_CACHE_DIR, else the user's cache directory: ~/.cache/rpps,
    $XDG_CACHE_HOME/rpps, %LOCALAPPDATA%/rpps/cache): local, so that the config's own directory may be anywhere"""
    if v := _env.get("RPPS_CACHE_DIR"):
        return Path(v)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "rpps" / "cache"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "rpps"

def _snapshot_file(roots):
    import hashlib
    from .. import __version__
    key = json.dumps([SNAPSHOT_FORMAT, __version__, [str(r) for r in roots]])
    return cache_dir() / f"config-{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"

def _read_tree(roots):
    """{path: (time, text)} of every .json below the directories, read IO_THREADS at a time"""
    wanted = {str(r) for r in paths.roots()}
    # (the shipped directory when it is not searched: its tags.json alone, which `tags` reads always)
    entries = [e for r in roots for e in _walk(r) if str(r) in wanted or e.name == "tags.json"] if roots else []
    def one(e):
        try:
            return e.path, (e.stat().st_mtime_ns, Path(e.path).read_text())
        except OSError:
            return None
    return dict(x for x in _pmap(one, entries) if x is not None)

def snapshot(rebuild=False):
    """The snapshot of the directories searched, read from the cache directory when it is there (else walked, read and
    written there); `rebuild`: walked and written again. Its file, and how many definition files it holds"""
    roots = tuple(str(r) for r in roots_all())
    snap = None if rebuild else _load_snapshot(roots)
    if snap is None:
        snap = _Snap(roots, _read_tree(roots))
        _save_snapshot(snap)
    current._SNAPS[roots] = snap
    current._UNBUILT.clear()
    return _snapshot_file(roots), len(snap.files)

def snapshot_status():
    """What the snapshot of the directories searched holds against the files now: {"file", "exists", "files", "bytes", "age"
    (seconds), "changed", "added", "removed" (paths)}"""
    roots = tuple(str(r) for r in roots_all())
    f = _snapshot_file(roots)
    out = {"file": f, "exists": f.is_file(), "files": 0, "bytes": 0, "age": None, "changed": [], "added": [], "removed": []}
    snap = _load_snapshot(roots) if out["exists"] else None
    if snap is None:
        return out
    st = f.stat()
    out.update(files=len(snap.files), bytes=st.st_size, age=max(0.0, time.time() - st.st_mtime))
    now = {x[0]: x[1] for r in roots for x in _pmap(_entry_mtime, _walk(r)) if x is not None}
    out["changed"] = sorted(p for p, mt in now.items() if p in snap.files and snap.files[p][0] != mt)
    out["added"] = sorted(set(now) - set(snap.files))
    out["removed"] = sorted(set(snap.files) - set(now))
    return out

def clear_snapshots():
    """Delete every snapshot in the cache directory; how many"""
    n = 0
    for f in cache_dir().glob("config-*.json"):
        try:
            f.unlink()
            n += 1
        except OSError:
            pass
    return n

def roots_all():
    """The directories the definitions are in: `roots()`, and the shipped one's tags.json always (`tags`)"""
    out = roots()
    return out if PATH_CONFIG in out else [*out, PATH_CONFIG]

def _load_snapshot(roots):
    f = _snapshot_file(roots)
    try:
        d = json.loads(f.read_text())
        if d.get("format") != SNAPSHOT_FORMAT or tuple(d.get("roots", ())) != roots:
            return None
        return _Snap(roots, {k: (v[0], v[1]) for k, v in d["files"].items()})
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None # (not there, or not one this RPPS wrote: walked afresh)

def _save_snapshot(snap):
    f = _snapshot_file(snap.roots)
    from .. import __version__
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"format": SNAPSHOT_FORMAT, "rpps": __version__, "roots": list(snap.roots),
                                   "files": {k: list(v) for k, v in snap.files.items()}}))
        tmp.replace(f)
    except OSError:
        pass # (a cache directory that can't be written: the snapshot is this process's alone)

def _snap():
    """The snapshot of the directories searched: while `config_cache(disk=True)` is on (loaded or made at the first look
    for these directories), or when `python -m rpps cache` has built one (`_auto`); else None"""
    if not current._DISK:
        return _auto() if current._AUTO else None
    roots = tuple(str(r) for r in roots_all())
    snap = current._SNAPS.get(roots)
    if snap is None:
        snapshot()
        snap = current._SNAPS[roots]
    return snap

def _auto():
    """The built snapshot of the directories searched, checked against the files once a process (a stale one is built
    again), or None when none was built (found once: one built while the process runs is not seen)"""
    if getattr(current._CHECKING, "on", False):
        return None
    roots = tuple(str(r) for r in roots_all())
    snap = current._SNAPS.get(roots)
    looked = (roots, _env.get("RPPS_CACHE_DIR"))
    if snap is None and looked not in current._UNBUILT:
        if not _snapshot_file(roots).is_file():
            current._UNBUILT.add(looked) # (asked at every definition looked up: the disk once)
            return None
        current._CHECKING.on = True
        try:
            st = snapshot_status()
            snapshot(rebuild=any(st[w] for w in ("changed", "added", "removed")))
        finally:
            current._CHECKING.on = False
        snap = current._SNAPS.get(roots)
    return snap

def _isdir(p):
    snap = _snap()
    return str(p) in snap.dirs if snap is not None and str(p).startswith(snap.roots) else Path(p).is_dir()

def _isfile(p):
    snap = _snap()
    return str(p) in snap.files if snap is not None and str(p).startswith(snap.roots) else Path(p).is_file()

def _subdirs(p):
    """The directories in a directory, sorted"""
    snap = _snap()
    if snap is not None and str(p).startswith(snap.roots):
        return [Path(d) for d in sorted(snap.kids.get(str(p), ()))]
    return sorted(q for q in Path(p).iterdir() if q.is_dir()) if Path(p).is_dir() else []
IO_THREADS = 32 # Reads and stats of a config tree at once: on slow storage (a disk, the network) each waits on its own round trip
IO_BATCH = 24 # Done one after another and timed, this many at a time
IO_SLOW = 2e-4 # Seconds an item: past it the rest are waiting on storage, and go IO_THREADS at a time

def _pmap(fn, items):
    """`fn` over `items`, in order: one after another while that is fast (a local disk, the system's cache: a thread
    pool costs many times what such a call does), the rest IO_THREADS at a time once a batch shows the storage is slow
    (a fresh pool: one made before a fork would not survive it). `fn` must not call this"""
    items = list(items)
    out = []
    while len(items) - len(out) >= IO_BATCH:
        start = time.perf_counter()
        out += [fn(x) for x in items[len(out):len(out) + IO_BATCH]]
        if time.perf_counter() - start > IO_BATCH*IO_SLOW and len(items) - len(out) >= IO_BATCH:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(min(IO_THREADS, len(items) - len(out)), thread_name_prefix="rpps-io") as ex:
                return out + list(ex.map(fn, items[len(out):]))
    return out + [fn(x) for x in items[len(out):]]

def _scan_dir(d):
    """([subdirectories], [.json entries]) of a directory"""
    subs, files = [], []
    try:
        with os.scandir(d) as it:
            for e in it:
                if e.is_dir(follow_symlinks=False):
                    subs.append(e.path)
                elif e.name.endswith(".json"):
                    files.append(e)
    except OSError:
        pass
    return subs, files

def _walk(root):
    """Every .json entry below `root`: a level of directories at a time, each level's listed at once"""
    out, level = [], [str(root)]
    while level:
        nxt = []
        for subs, files in _pmap(_scan_dir, level):
            nxt += subs
            out += files
        level = nxt
    return out

def _entry_mtime(e):
    try:
        return e.path, e.stat().st_mtime_ns
    except OSError:
        return None

def _fingerprint(root):
    """Every .json below root with its modification time (a walk, no parsing; on slow storage the listings and the stats
    go IO_THREADS at a time): what ls's answer depends on"""
    snap = _snap()
    if snap is not None and str(root).startswith(snap.roots):
        return tuple(sorted((f, snap.files[f][0]) for f in snap.below(root)))
    return tuple(sorted(x for x in _pmap(_entry_mtime, _walk(root)) if x is not None))

@contextlib.contextmanager
def recording():
    """The definitions looked up within, as a list of (domain, parts) in the order `locate` finds them: what building
    something reads (rp.profile.chart)"""
    found: list = []
    token = current._RECORDING.set(found)
    try:
        yield found
    finally:
        current._RECORDING.reset(token)

def is_recording():
    """Inside a `recording`: a cache that would skip loading a definition's own definitions is passed over"""
    return current._RECORDING.get() is not None
