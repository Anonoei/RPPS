import ast
import contextlib
import contextvars
import copy
import difflib
import os
import threading
import re
import sys
import time
import functools
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from .errors import ConfigError, ConfigWarning

BYTE_ORDER = ">" if sys.byteorder == "big" else "<"

# Definitions (mod/coding/scram/encap/chain) ship with the package. A directory in $RPPS_CONFIG, or
# one added with `add_config_path`, is searched first, so a project can add or override definitions.
# In a checkout that's config/ next to src/; an installed package carries a copy next to its modules (setup.py puts it there)
# $RPPS_CONFIG_SHIPPED=0 (`use_shipped(False)`) leaves the shipped ones out: only the user's directories are searched.
# $RPPS_SELECT_TAGS=dvb-s2,lte (`select_tags`) narrows what searches try (`ls(..., blind=True)`) to those tags.
# Each directory has a name ($RPPS_CONFIG="my-hf=/cfg/hf", else its folder's; the shipped one "builtin"):
# $RPPS_CONFIG_CACHE=1 (`config_cache`) reads each definition once and looks at the files no more (a changed one is not seen).
# $RPPS_SELECT_PATHS=my-hf (`select_paths`) narrows searches to those directories and what their definitions use.
_HERE = Path(__file__).resolve().parent
PATH_CONFIG = _HERE.parents[1] / "config" if (_HERE.parents[1] / "config").is_dir() else _HERE / "config"
BUILTIN = "builtin" # The shipped directory's name
_NAME = re.compile(r"[A-Za-z0-9_.\-]+")
_NAMES: dict = {} # str(directory) -> the name it was given (else its folder's)

def _env_paths(text):
    """The directories of $RPPS_CONFIG, each "path" or "name=path" """
    out = []
    for entry in filter(None, text.split(os.pathsep)):
        name, eq, rest = entry.partition("=")
        if eq and rest and _NAME.fullmatch(name):
            _NAMES[str(Path(rest))] = _check_name(name)
            entry = rest
        out.append(Path(entry))
    return out

def _check_name(name):
    if not _NAME.fullmatch(str(name)) or str(name) == BUILTIN:
        raise ConfigError(f"{name!r} is not a config path's name (letters, digits, _ - .; {BUILTIN!r} is the shipped one's)")
    return str(name)

_EXTRA: list = _env_paths(os.environ.get("RPPS_CONFIG", ""))
_SHIPPED = os.environ.get("RPPS_CONFIG_SHIPPED", "1").strip().lower() not in ("0", "false", "no", "off")
_SELECTED = tuple(t.strip().lower() for t in os.environ.get("RPPS_SELECT_TAGS", "").split(",") if t.strip()) or None
_CHECKED = False # The selected tags checked against tags() (an environment variable's are checked at first use)
_BLIND = tuple(n.strip() for n in os.environ.get("RPPS_SELECT_PATHS", "").split(",") if n.strip()) or None
SHIPPED_ONLY = ((), True, None, None, ()) # The `state` (for `restore`) that searches the shipped definitions alone

def add_config_path(path, name=None):
    """Search `path` (laid out like the shipped config/) before the packaged definitions. name: what `select_paths` and a
    `save`'s dest call it (default: the folder's name; several directories may share one)"""
    if name is not None:
        _NAMES[str(Path(path))] = _check_name(name)
    _EXTRA.insert(0, Path(path))

def path_name(root):
    """The name of a config directory (see `add_config_path`)"""
    root = Path(root)
    return BUILTIN if root == PATH_CONFIG else _NAMES.get(str(root), root.resolve().name)

def config_paths():
    """[(name, directory)] of the config directories searched, highest priority first"""
    return [(path_name(r), r) for r in roots()]

def select_paths(names=None):
    """Narrow what searches try (identify, survey, solve, the catalogue, profile even with blind=False:
    `ls(..., blind=True)`) to the definitions
    of the named config directories, plus whatever those definitions use from any other (a profile's codes, tables,
    headers and pulses, and what those use): `select_paths(["my-hf"])`. "builtin" is the shipped directory. None: every
    one again. With `select_tags` too, a definition must pass both ($RPPS_SELECT_PATHS, comma separated, at start).
    Loading by name searches every directory whichever are selected"""
    global _BLIND
    sel = None if names is None else tuple(dict.fromkeys([names] if isinstance(names, str) else names))
    if sel is not None:
        _check_paths(sel)
    _BLIND = sel or None

def selected_paths():
    """The names the blind tools are narrowed to (a tuple: `selecting`'s here, else `select_paths`'), or None for every
    directory"""
    sel = _effective()[1]
    if sel is not None:
        _check_paths(sel)
    return sel

KEEP = object() # `selecting`: leave this selection as it is
_LOCAL = contextvars.ContextVar("rpps_selection", default=(KEEP, KEEP)) # (tags, paths) of the innermost `selecting`

@contextlib.contextmanager
def selecting(paths=KEEP, tags=KEEP):
    """What the blind tools try, for the code within alone (this thread or task): `select_paths` and `select_tags` for
    one finder beside another with its own

        with rp.selecting(paths=["my-hf"]):
            hf = rp.analysis.profile(source)

    None: every directory (or tag) within, whatever is selected outside; left out: as outside. Nested, the inner one
    holds. Threads started within start from the program's own selection"""
    old_tags, old_paths = _LOCAL.get()
    if tags is not KEEP:
        old_tags = None if tags is None else _tag_tuple(tags) or None
        if old_tags is not None:
            _check_tags(old_tags)
    if paths is not KEEP:
        old_paths = None if paths is None else tuple(dict.fromkeys([paths] if isinstance(paths, str) else paths)) or None
        if old_paths is not None:
            _check_paths(old_paths)
    token = _LOCAL.set((old_tags, old_paths))
    try:
        yield
    finally:
        _LOCAL.reset(token)

def _effective():
    """(tags, paths) as selected here"""
    tags_, paths = _LOCAL.get()
    return (_SELECTED if tags_ is KEEP else tags_), (_BLIND if paths is KEEP else paths)

def _tag_tuple(tags):
    return tuple(dict.fromkeys(str(t).strip().lower() for t in ([tags] if isinstance(tags, str) else tags)))

def _check_paths(sel):
    have = [n for n, _ in config_paths()]
    if unknown := [n for n in sel if n not in have]:
        raise ConfigError(f"select_paths: no config path {unknown} ($RPPS_SELECT_PATHS or rp.select_paths){suggest(unknown[0], have)}; "
                          f"have {list(dict.fromkeys(have))}")

def use_shipped(on: bool = True):
    """Search the definitions shipped with RPPS (on, the default), or only the directories added with `add_config_path` /
    $RPPS_CONFIG (off; $RPPS_CONFIG_SHIPPED=0 at start). Off, a shipped name is not found and the blind tools try only
    the user's definitions; code that loads a shipped definition by name (the NR grid's codes, a profile's pulses) needs
    the user's directory to hold it"""
    global _SHIPPED
    _SHIPPED = bool(on)

def select_tags(tags=None):
    """What the blind tools try (identify, survey, solve, the catalogue: `ls(..., blind=True)`): only the definitions
    carrying one of `tags` (["dvb-s2", "lte"]), plus the untagged generic ones (a CRC-32, a K=7 code). None: every one
    ($RPPS_SELECT_TAGS, comma separated, at start). A definition loads by name whichever tags are selected"""
    global _SELECTED, _CHECKED
    sel = None if tags is None else _tag_tuple(tags)
    if sel is not None:
        _check_tags(sel)
    _SELECTED, _CHECKED = sel or None, True

def selected_tags():
    """The tags the blind tools are narrowed to (a tuple: `selecting`'s here, else `select_tags`'), or None for every one"""
    if _LOCAL.get()[0] is KEEP and _SELECTED is not None and not _CHECKED:
        select_tags(_SELECTED)
    return _effective()[0]

def _check_tags(sel):
    unknown = sorted(set(sel) - set(tags()))
    if unknown:
        raise ConfigError(f"select_tags: no tag {unknown} ($RPPS_SELECT_TAGS or rp.select_tags), have {sorted(tags())}")

def restore(saved):
    """Search as a `state()` taken in another process does (a spawned worker starts from the environment alone)"""
    global _SHIPPED, _SELECTED, _CHECKED, _BLIND
    extra, _SHIPPED, _SELECTED, _BLIND, names = saved
    _EXTRA[:] = extra
    _NAMES.update(names)
    _CHECKED = False

def roots():
    """The config directories searched, highest priority first: the user's, then the shipped one (unless `use_shipped(False)`)"""
    return [*_EXTRA, *([PATH_CONFIG] if _SHIPPED else [])]

def state():
    """What the definitions found and tried depend on: the directories, the shipped switch, the selected tags and paths,
    the directories' names (a cache key)"""
    return (tuple(_EXTRA), _SHIPPED, *_effective(),
            tuple((str(p), _NAMES[str(p)]) for p in _EXTRA if str(p) in _NAMES))

def layers(kind):
    """Directories holding definitions of a kind ("constellation", "fec", ...), highest priority first"""
    if _FROZEN:
        key = (kind, tuple(roots()))
        if (got := _LAYERS.get(key)) is None:
            got = _LAYERS[key] = tuple(d / kind for d in key[1] if _isdir(d / kind))
        return list(got)
    return [d / kind for d in roots() if _isdir(d / kind)]

def find_file(kind, *parts):
    """First existing config/<kind>/<parts...> across the layers, or None"""
    for d in layers(kind):
        if d.joinpath(*parts).exists():
            return d.joinpath(*parts)
    return None

def find_config(kind):
    """The directory of a kind in the highest layer that has it (use `layers` to see them all)"""
    ls = layers(kind)
    return ls[0] if ls else PATH_CONFIG / kind

# ---- Domains
# A domain is a folder of definitions, config/<domain>/<category>/[<group>/]<name>.json. The file's "base" is its category,
# which picks the loader. Names are unique within a domain, so a reference never needs the folders.
# New category: register a loader. New domain: `register_domain`. `ls`, `find` and `load` then work on it.

class Domain:
    def __init__(self, name, loaders=None):
        self.name = name
        self.loaders = {k.lower(): v for k, v in (loaders or {}).items()} # category -> loader(name, obj)

    def register(self, category, loader=None):
        """Add a category's loader: `domain.register("psk", fn)`, or as a decorator `@domain.register("psk")`"""
        def add(fn):
            self.loaders[category.lower()] = fn
            return fn
        return add(loader) if loader is not None else add

_DOMAINS: dict = {}

def register_domain(name, loaders=None) -> Domain:
    """Make (or get, adding `loaders` to it) the domain `name`"""
    d = _DOMAINS.setdefault(name, Domain(name))
    for k, v in (loaders or {}).items():
        d.register(k, v)
    return d

_LAZY_DOMAINS = {"system": "rpps.analysis", "profile": "rpps.profile", "table": "rpps.profile"} # Registered by a package that loads on first use

def _ensure(domain=None):
    """Import the package that registers `domain` (every lazy one: None) if it is not in yet"""
    import importlib
    for d, module in _LAZY_DOMAINS.items():
        if (domain is None or domain == d) and d not in _DOMAINS:
            importlib.import_module(module)

def domains():
    _ensure()
    return sorted(_DOMAINS)

def _roots(domain, path):
    return [Path(path)] if path else layers(domain)

EXAMPLE = "example" # The tag of a made-up definition (a demo, a docs example): loadable by name, never a blind candidate

def ls(domain, path=None, all=False, blind=False):
    """Definitions of a domain: {"<category>[/<group>]": [names]}, merged across layers (files straight in the domain are under the domain's name).
    all: also the abstract parents (definitions only children load).
    blind: only what the blind tools (identify, survey, solve, the catalogue) try: not the definitions tagged "example"
    (made up to show a feature, no system uses them), under `select_tags` only the tagged ones carrying a selected
    tag (untagged generic ones stay: QPSK, whose DVB-S2 map is tagged, is still a generic set), and under `select_paths`
    only those of the selected directories and what they use"""
    # (what the selected paths use depends on files of every resource, not this one's alone: part of the answer's key)
    used = _in_selected_paths() if blind and selected_paths() else None
    roots_ = _roots(domain, path)
    memo = search_memo()
    mkey = None if memo is None else ("ls", domain, str(path) if path else None, all, blind, state(),
                                      selected_tags() if blind else None, used)
    if mkey is not None and (got := memo.get(mkey)) is not None: # (a search: the files as first read, `search_memo`)
        return {k: list(v) for k, v in got.items()}
    key = (domain, str(path) if path else None, all, blind, state(), selected_tags() if blind else None, used,
           () if _FROZEN else tuple(_fingerprint(r) for r in roots_))
    hit = _LS.get(key)
    if hit is not None:
        if mkey is not None:
            memo[mkey] = hit
        return {k: list(v) for k, v in hit.items()}
    out = _ls(domain, roots_, all, blind, used)
    if len(_LS) > 256:
        _LS.clear()
    _LS[key] = out
    if mkey is not None:
        memo[mkey] = out
    return {k: list(v) for k, v in out.items()}

_LS: dict = {} # ls's answers, by its arguments, the config state and the files' fingerprint

# ---- The config tree as one file (`config_cache(disk=True)`, `python -m rpps cache`)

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

_SNAPS: dict = {} # the directories searched -> their `_Snap`

def cache_dir():
    """The directory the snapshots are kept in ($RPPS_CACHE_DIR, else the user's cache directory: ~/.cache/rpps,
    $XDG_CACHE_HOME/rpps, %LOCALAPPDATA%/rpps/cache): local, so that the config's own directory may be anywhere"""
    if v := os.environ.get("RPPS_CACHE_DIR"):
        return Path(v)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "rpps" / "cache"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "rpps"

def _snapshot_file(roots):
    import hashlib
    from . import __version__
    key = json.dumps([SNAPSHOT_FORMAT, __version__, [str(r) for r in roots]])
    return cache_dir() / f"config-{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"

def _read_tree(roots):
    """{path: (time, text)} of every .json below the directories, read IO_THREADS at a time"""
    wanted = {str(r) for r in globals()["roots"]()}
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
    _SNAPS[roots] = snap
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
    from . import __version__
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"format": SNAPSHOT_FORMAT, "rpps": __version__, "roots": list(snap.roots),
                                   "files": {k: list(v) for k, v in snap.files.items()}}))
        os.replace(tmp, f)
    except OSError:
        pass # (a cache directory that can't be written: the snapshot is this process's alone)

def _snap():
    """The snapshot of the directories searched: while `config_cache(disk=True)` is on (loaded or made at the first look
    for these directories), or when `python -m rpps cache` has built one (`_auto`); else None"""
    if not _DISK:
        return _auto() if _AUTO else None
    roots = tuple(str(r) for r in roots_all())
    snap = _SNAPS.get(roots)
    if snap is None:
        snapshot()
        snap = _SNAPS[roots]
    return snap

_CHECKING = threading.local() # (set while a snapshot is compared with the files: those are read themselves)

def _auto():
    """The built snapshot of the directories searched, checked against the files once a process (a stale one is built
    again), or None when none was built"""
    if getattr(_CHECKING, "on", False):
        return None
    roots = tuple(str(r) for r in roots_all())
    snap = _SNAPS.get(roots)
    if snap is None and _snapshot_file(roots).is_file():
        _CHECKING.on = True
        try:
            st = snapshot_status()
            snapshot(rebuild=any(st[w] for w in ("changed", "added", "removed")))
        finally:
            _CHECKING.on = False
        snap = _SNAPS.get(roots)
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

def _ls(domain, roots_, all, blind, used=None):
    out: dict = {}
    seen = set() # (a name a higher layer has decides, as `locate` does)
    sel = set(selected_tags() or ()) if blind else set()
    for root in roots_:
        for f in _files(root):
            rel = f.parent.relative_to(root).as_posix()
            key = domain if rel == "." else rel
            if (key, f.stem) in seen:
                continue
            seen.add((key, f.stem))
            if not all and _head(f).get("abstract"):
                continue
            if blind:
                if used is not None and str(f) not in used:
                    continue
                t = file_tags(f)
                if EXAMPLE in t or (sel and t and not sel & {*t, *(x for _, ts in map_tags(f) for x in ts)}):
                    continue
            out.setdefault(key, set()).add(f.stem)
    return {k: sorted(v) for k, v in sorted(out.items())}


# ---- Selected paths: their definitions, and what those use

_PATHS_USED: dict = {} # (state, the files' fingerprints) -> the files `select_paths` leaves the blind tools
# Keys whose strings name no definition: prose, and words that say what a thing is ("link": "frame", "type": "rect")
_NOT_REFS = ("comment", "ref", "title", "tags", "examples", "guess", "signal", "sync", "wave", "symbol", "code", "link",
             "grid", "branch", "type", "kind", "method", "id", "unit", "base", "extends", "order", "mode", "when", "if",
             "calc", "expr", "each", "message", "columns")

def _in_selected_paths():
    """str(file) of every definition of a selected directory (the one a lookup finds), and of every definition one of
    those names, and so on: through each variant its params' choices make, so a name put together from them counts.
    Within a search (`search_memo`) worked out once: the walk that tells whether a file changed is most of a narrowed
    search's time otherwise"""
    memo = search_memo()
    if memo is None:
        return _selected_used()
    key = ("selected", state())
    if key not in memo:
        memo[key] = _selected_used()
    return memo[key]

def _selected_used():
    key = (state(), () if _FROZEN else tuple(_fingerprint(r) for r in roots()))
    if (hit := _PATHS_USED.get(key)) is not None:
        return hit
    files: dict = {} # (domain, path below it) -> file, the first directory's
    for root in roots():
        for d in _subdirs(root):
            for f in _files(d):
                files.setdefault((d.name, f.relative_to(d).with_suffix("").as_posix().lower()), (f, root))
    names: dict = {} # how a definition may be named -> files
    profiles: dict = {} # a profile's reference ("<family>/<mode>") -> its file: named under a "profile" key alone
    bare: dict = {}
    for (domain, rel), (f, _) in files.items():
        if domain in ("profile", "system"): # (their names are everyday words: "ofdm", "burst")
            if domain == "profile":
                profiles[rel] = f
            continue
        for n in (rel, f"{domain}/{rel}", rel.partition("/")[2]): # (below the resource, the whole path, below the category)
            if n:
                names.setdefault(n, []).append(f)
        bare.setdefault((domain, rel.rsplit("/", 1)[-1]), []).append(f)
    for (_, n), hits in bare.items(): # (a bare name stands for the one file of its resource that has it)
        if len(hits) == 1:
            names.setdefault(n, []).append(hits[0])
    queue = [f for f, root in files.values() if path_name(root) in selected_paths()]
    used = {str(f) for f in queue}
    while queue:
        said, said_profiles = _named(queue.pop())
        for f in [f for s in said for f in names.get(s.lower(), ())] + [profiles[s] for s in said_profiles if s in profiles]:
            if str(f) not in used:
                used.add(str(f))
                queue.append(f)
    used = frozenset(used)
    if len(_PATHS_USED) > 32:
        _PATHS_USED.clear()
    _PATHS_USED[key] = used
    return used

def _named(file):
    """(the strings of a definition that may name another, those that name a profile): as written (parents applied), and
    as each choice fills it in. A bare word the definition also uses for a step of its own (its kind or id: a control's
    {"step": "frame"}) or a field names nothing"""
    out, said_profiles, own = set(), set(), set()
    def walk(v, key=None):
        if isinstance(v, str):
            out.add(v)
            if key == "profile":
                said_profiles.add(v.lower())
        elif isinstance(v, dict):
            own.update(str(v[k]).lower() for k in (*STEP_KINDS, "id") if isinstance(v.get(k), str))
            if "bits" in v and isinstance(v.get("name"), str):
                own.add(v["name"].lower())
            for k, x in v.items():
                if k not in _NOT_REFS:
                    walk(x, k)
        elif isinstance(v, list):
            for x in v:
                walk(x, key)
    try:
        obj = expand(file)
    except (ConfigError, OSError, ValueError):
        return out, said_profiles # (a broken file names nothing; loading it says why)
    walk(obj)
    base = {k: v for k, v in examples(obj).items() if v is not None}
    choices = [(k, c) for k, spec in (obj.get("params") or {}).items() if isinstance(spec, dict)
               for c in spec.get("choices") or ()]
    for given in (base, *({**base, k: c} for k, c in choices[:256])): # (a choice at a time)
        try:
            walk(resolve(obj, given, str(file), strict=False))
        except Exception: # (params the file needs and gives no example of)
            pass
    return {s for s in out if "/" in s or s.lower() not in own}, said_profiles

def in_path(name, all=False):
    """{resource: [references]} of the definitions a lookup finds in the config directories called `name`"""
    _check_paths((name,))
    out: dict = {}
    seen = set()
    for root in roots():
        for d in _subdirs(root):
            for f in _files(d):
                rel = f.relative_to(d).with_suffix("").as_posix()
                if (d.name, rel) in seen:
                    continue
                seen.add((d.name, rel))
                if path_name(root) == name and (all or not _head(f).get("abstract")):
                    out.setdefault(d.name, []).append(rel)
    return dict(sorted((k, sorted(v)) for k, v in out.items()))

def _files(base):
    """The definitions below `base`: its files, and the variants their parents hold, each as the file it would be
    (<the parent's folder>/<name>.json, which `read_raw` knows; see `variants`)"""
    if not _isdir(base):
        return []
    snap = _snap()
    files = sorted(Path(f) for f in snap.below(base)) if snap is not None and str(base).startswith(snap.roots) else \
        sorted(Path(e.path) for e in _walk(base))
    _pmap(_prefetch, files) # (every file's head is read below: the reads wait on the storage, so all at once)
    out = []
    try:
        for f in files:
            out.append(f)
            out += [f.parent / f"{n}.json" for n in _head(f).get("variants", ())]
    finally:
        for f in files:
            _PRE.pop(str(f), None)
    return out

_INDEX = {} # str(directory) -> its definitions by path and by name
@functools.lru_cache(maxsize=4096)
def _resolved(path) -> Path:
    return Path(path).resolve()

def _real(path) -> Path:
    """Path(path).resolve(), once a path: resolving is a stat a part, and loading a step reads the same files again. In a
    snapshot's directories the absolute path (no stat a part)"""
    snap = _snap()
    if snap is not None and str(path).startswith(snap.roots):
        return Path(os.path.abspath(path))
    return _resolved(path)

_LOCATED: dict = {} # str(resolved file) -> (domain, parts): where `locate` found it, for files below a `path` given to it

def _index(base, fresh=False):
    """The definitions below `base`, scanned once and again when `fresh` (a miss: a file may have been written since)
    finds one added, removed or changed"""
    key = str(base)
    stamp = _fingerprint(base) if (fresh and not _FROZEN) or key not in _INDEX else None
    if stamp is not None and (key not in _INDEX or _INDEX[key]["stamp"] != stamp):
        files = _files(base)
        names = {}
        for f in files:
            names.setdefault(f.stem.lower(), []).append(f)
        cut = len(base.as_posix()) + 1 # (the names below `base`; relative_to is slow over hundreds of files)
        _INDEX[key] = {"stamp": stamp, "files": files, "names": names,
                       "rel": {f.as_posix()[cut:-len(".json")].lower(): f for f in files}}
    return _INDEX[key]

def _lookup(domain, ref, ref_l, base, fresh):
    idx = _index(base, fresh)
    hit = idx["rel"].get(ref_l)
    if hit is None and "/" not in ref_l:
        same = idx["names"].get(ref_l, [])
        if len(same) > 1:
            raise ConfigError(f"{domain}/{ref} is ambiguous, use one of {sorted(f.relative_to(base).with_suffix('').as_posix() for f in same)}")
        hit = same[0] if same else None
    return hit

_RECORDING = contextvars.ContextVar("rpps_definitions_looked_up", default=None)

@contextlib.contextmanager
def recording():
    """The definitions looked up within, as a list of (domain, parts) in the order `locate` finds them: what building
    something reads (rp.profile.chart)"""
    found: list = []
    token = _RECORDING.set(found)
    try:
        yield found
    finally:
        _RECORDING.reset(token)

def is_recording():
    """Inside a `recording`: a cache that would skip loading a definition's own definitions is passed over"""
    return _RECORDING.get() is not None

# ---- Names that are not there

def close(name, have):
    """The names in `have` a misspelt `name` may have meant, closest first: whole, else by their last part"""
    name, have = str(name).lower(), [str(h) for h in have]
    lower = {h.lower(): h for h in have}
    hits = difflib.get_close_matches(name, lower, 3, 0.75)
    if not hits:
        last = name.rsplit("/", 1)[-1]
        tails: dict = {}
        for h in lower:
            tails.setdefault(h.rsplit("/", 1)[-1], []).append(h)
        hits = [h for t in difflib.get_close_matches(last, tails, 3, 0.6) for h in tails[t]][:3]
    return [lower[h] for h in hits]

def suggest(name, have):
    """"; did you mean 'x'?" for a name not among `have`, or "" when none is close"""
    hits = close(name, have)
    return f"; did you mean {' or '.join(repr(h) for h in hits)}?" if hits else ""

LISTED = 20 # Names an error lists in full; past that it names the close ones and how to list them

def hint(domain, ref, have):
    """What an error says after "no definition `ref`": the close names, and all of them or how to list them.
    have: `ls`'s answer ({folder: [names]}), or a list of references"""
    if isinstance(have, dict):
        have = [n if key == domain else f"{key}/{n}" for key, names in have.items() for n in names]
    more = f"; have {have}" if len(have) <= LISTED else f" (python -m rpps ls {domain} lists them)"
    return suggest(ref, have) + more

@functools.lru_cache(maxsize=16384)
def _parts(hit, root):
    """The path of definition file `hit` below its layer `root`, without ".json" (pathlib's relative_to is slow, and a
    load asks for the same files again and again)"""
    return hit.relative_to(root).with_suffix("").parts

_SEARCH = contextvars.ContextVar("rpps_search_memo", default=None) # The memo of the search (rpps.code.sharing) running, else None

def search_memo():
    """The memo of the search running (`rpps.code.sharing`), else the process's while `config_cache` is on, else None.
    Within a search the config is taken as it is when first read: a definition changed on disk meanwhile is not looked
    for again, which is what lets a search that loads many profiles find and resolve each definition once"""
    memo = _SEARCH.get()
    if memo is not None or not _FROZEN:
        return memo
    if len(_PROCESS) > _PROCESS_KEPT:
        _PROCESS.clear()
    return _PROCESS

_ENV_CACHE = os.environ.get("RPPS_CONFIG_CACHE", "0").strip().lower()
_FROZEN = _ENV_CACHE in ("1", "true", "yes", "on", "disk") # `config_cache` is on
_DISK = _ENV_CACHE == "disk" # ... and keeps the config tree in a file of its own (`_snap`): the files are taken as they were when first read, never looked at again
_AUTO = "RPPS_CONFIG_CACHE" not in os.environ # A built snapshot is used without being asked for
_PROCESS: dict = {} # The memo `search_memo` gives outside a search while frozen
_PROCESS_KEPT = 20000 # Entries it holds before it starts over (a header's values choose the arguments of some)
_LAYERS: dict = {} # (kind, the directories) -> `layers`' answer, while frozen

def config_cache(on=True, *, disk=False):
    """Take the config as it is, and look at its files no more (off by default: every call checks them, which is slow on
    slow storage). On, a definition is read, resolved and built once and kept for the process: a file changed (or added,
    or removed) outside RPPS is not seen until `config_cache()` is called again, which drops what was kept and reads afresh;
    `config_cache(False)` goes back to checking. What RPPS writes itself (`save`) is seen.

    disk: also keep the config tree as one file in a local cache directory (`cache_dir`), which the next process reads
    instead of walking and reading every definition file: a tree on a network disk or a slow one is read once, ever, not
    at the start of every run. $RPPS_CONFIG_CACHE=1 turns the memory cache on at start, =disk both, =0 neither.

    `python -m rpps cache` builds the file ahead, and it is then used without any of these: a process compares it with
    the files' times at its first look (building it again if they changed) and reads no definition after. A change made
    while that process runs is not seen. Returns whether it is on"""
    global _FROZEN, _DISK, _AUTO
    _AUTO = False # (the program's choice now)
    _drop()
    _FROZEN, _DISK = bool(on), bool(on) and bool(disk)
    return _FROZEN

def frozen():
    """Whether `config_cache` is on"""
    return _FROZEN

def _drop():
    """What a frozen config kept, forgotten (the files are read again at the next look)"""
    _SNAPS.clear()
    _PROCESS.clear()
    _LAYERS.clear()
    for d in (_EXPANDED, _HEAD, _RESOLVED, _INDEX, _LS, _PATHS_USED, _PRE, _RAW):
        d.clear()

def shared(kind, file, params, build):
    """`build()` (the definition in `file` with `params`, built as the loader of `kind` does), once within a search
    (`search_memo`): each caller gets a shallow copy of its own, so what it rebinds on it (a bit map chosen, a header's
    values) is its own, and what is shared (the points, the maps, the fields) is read only. Outside a search, `build()`"""
    memo = search_memo()
    if memo is None:
        return build()
    try:
        key = ("built", kind, state(), str(file), json.dumps(params or {}, sort_keys=True))
    except (TypeError, ValueError):
        return build()
    obj = memo.get(key)
    if obj is None:
        obj = memo[key] = build()
    return copy.copy(obj)

def locate(domain, ref, category=None, path=None):
    """Find a definition by reference: (file, parts) or (None, None). `parts` is the file's path below the domain, without ".json",
    e.g. ("block", "rs", "204_188"): the category, the group folders, the name.

    ref is the path below the category ("rs/204_188", case-insensitive); without folders it's a bare name, which must match one file.
    Tried in each layer, user layers first: the exact path, then a bare name. (Which standard uses a definition is its
    "tags", not another name: `tagged("dvb-s")`.)
    category: only look under that folder"""
    memo = search_memo()
    if memo is not None:
        key = ("locate", state(), domain, ref, category, str(path) if path else None)
        if (got := memo.get(key)) is not None:
            hit, parts = got
            _LOCATED[str(_real(str(hit)))] = (domain, parts)
            if (found := _RECORDING.get()) is not None:
                found.append((domain, parts))
            return got
    ref_l = ref.lower().strip("/")
    for root in _roots(domain, path):
        base = root / category if category and not (category == domain and not _isdir(root / category)) else root
        hit = _lookup(domain, ref, ref_l, base, False)
        if memo is None and (hit is None or not _exists(hit)): # Not there when the folder was scanned, or gone since (a search: taken as first read)
            hit = _lookup(domain, ref, ref_l, base, True)
        if hit is not None:
            parts = _parts(hit, root)
            _LOCATED[str(_real(str(hit)))] = (domain, parts)
            if (found := _RECORDING.get()) is not None:
                found.append((domain, parts))
            if memo is not None:
                memo[key] = (hit, parts)
            return hit, parts
    return None, None

def find(domain, ref, category=None, path=None):
    """File of the definition `ref` in the first layer that has it, or None (see `locate`)"""
    return locate(domain, ref, category, path)[0]

def read_raw(path):
    """The definition in a file as written (no "extends" applied): what `fmt` formats and `save` writes. A variant (a row
    of its parent's "variants") as the child file it stands for: {"extends": <the parent>, <its columns>}"""
    v = _variant(path)
    if v is not None:
        return json.loads(json.dumps(v[1]))
    return _json(path)

_PRE: dict = {} # str(file) -> (its time, its text): read ahead for `_head` (`_prefetch`)
_RAW: dict = {} # str(file) -> (its time, the JSON in it): `_head` read it, and `read_raw` does not read it again

def _prefetch(f):
    """Read a file (its time and text) ahead of `_head`, unless `_head` has it already"""
    key = str(f)
    if (got := _snap_file(key)) is not None:
        _PRE[key] = got
        return
    try:
        mt = Path(f).stat().st_mtime_ns
        hit = _HEAD.get(key)
        if hit is not None and (_FROZEN or hit[0] == mt):
            return
        _PRE[key] = (mt, Path(f).read_text())
    except OSError:
        pass

def _snap_file(key):
    """(time, text) of a file in the snapshot, else None"""
    snap = _snap()
    return None if snap is None else snap.files.get(key)

def _json(path, text=None):
    """The JSON in a file (`text`: what it holds, read already); a mistake in it is a ConfigError naming the file, line and
    column. Read once while the file's time is the same"""
    key = str(path)
    if text is None and (got := _snap_file(key)) is not None:
        text = got[1]
    if text is None:
        hit = _RAW.get(key)
        if hit is not None:
            try:
                if _FROZEN or Path(path).stat().st_mtime_ns == hit[0]:
                    return _copy(hit[1])
            except OSError:
                pass
    try:
        return json.loads(Path(path).read_text() if text is None else text)
    except json.JSONDecodeError as e:
        raise ConfigError(f"{path}:{e.lineno}:{e.colno}: {e.msg}") from None

# ---- Variants: a parent's children written as rows of it, each a definition named as a file next to the parent would be

_VARIANTS: dict = {} # str(file a variant stands for, as `_files` made it) -> (its parent's file, the child it is)
_KIDS: dict = {} # str(parent file) -> the keys of its variants in _VARIANTS

def _variant(f):
    """(parent file, child) of the variant `f` stands for, its parent read again if it changed; None for any other file"""
    v = _VARIANTS.get(str(f))
    if v is None or (not _FROZEN and not v[0].exists()):
        return None
    _head(v[0])
    return _VARIANTS.get(str(f))

def _exists(f):
    """A definition file is there, or the parent holding the variant it stands for is"""
    return _variant(f) is not None or _isfile(f)

def variants(f, raw):
    """{name: child} of a parent file's "variants" as written: one child (what a file extending the parent would hold)
    a row. "columns" name the keys ("name" first: the variant's file name next to the parent's), a dotted one a key in a
    dict ("params.gamma"); each row gives their values, as a child file would (null deletes a parent's key)"""
    v = raw.get("variants")
    if v is None:
        return {}
    if (not isinstance(v, dict) or set(v) - {"columns", "rows", "comment"} or not isinstance(v.get("columns"), list)
            or not v["columns"] or v["columns"][0] != "name" or not isinstance(v.get("rows"), list)):
        raise ConfigError(f'{f}: "variants" takes {{"columns": ["name", ...], "rows": [[...], ...]}}')
    cols, out = v["columns"], {}
    for c in cols[1:]:
        if c in ("extends", "abstract", "base", "variants") or not all(c.split(".")):
            raise ConfigError(f"{f}: variants: {c!r} is not a column a variant can set")
    for row in v["rows"]:
        if not isinstance(row, list) or len(row) != len(cols):
            raise ConfigError(f"{f}: variants: the row {row!r} does not have the {len(cols)} values of {cols}")
        name = str(row[0]).lower()
        if not re.fullmatch(r"[a-z0-9_.\-]+", name) or name.startswith("."):
            raise ConfigError(f"{f}: variants: {row[0]!r} is not a name (lowercase letters, digits, _ - .)")
        if name in out or name == Path(f).stem.lower():
            raise ConfigError(f"{f}: variants: {name!r} twice")
        child = {"extends": Path(f).stem}
        for c, x in zip(cols[1:], row[1:]):
            *head, last = c.split(".")
            at = child
            for h in head:
                at = at.setdefault(h, {})
                if not isinstance(at, dict):
                    raise ConfigError(f"{f}: variants: {c!r} goes inside {h!r}, which another column sets")
            at[last] = x
        out[name] = child
    return out

def read(path):
    """The definition in a file, its "extends" applied (see `expand`). An abstract definition (a parent only children load) is an error"""
    obj = expand(path)
    if obj.get("abstract"):
        raise ConfigError(f"{path}: abstract (a parent for other definitions to extend), load one of its children")
    return obj

# ---- A branch chosen before the chain is built: {"branch": name, "from": measurement, "branches": {...}}

_CHOSEN_KEYS = ("branch", "from", "default", "blind", "comment", "when", "branches")

def chosen_branches(obj, where="definition"):
    """`obj` with each branch step that says "from" written out as what it stands for: a param of the branch's name whose
    choices are the branches (rpps.profile.matched picks one by the measurement), and every branch's steps in its place,
    each kept "when" its branch is the one chosen

        {"branch": "psk", "from": "mod", "default": "qpsk",
         "branches": {"qpsk": [...], "8psk": [...]}}

    "default": the branch taken otherwise (the first where not said); "blind": false: a search leaves it there; "when"
    holds for every step in it. Unlike a branch step without "from" (rpps.profile.branch), which runs them all, it may
    be anywhere in the chain, and a branch may have no steps. Nothing to do: `obj` itself"""
    steps = obj.get("steps")
    if not isinstance(steps, list):
        return obj
    params = dict(obj.get("params") or {})
    out = _branched(steps, params, where)
    return obj if out is steps else {**obj, "params": params, "steps": out}

def _branched(steps, params, where):
    """`steps` with the chosen branches written out (their params added to `params`): `steps` itself with none"""
    out, changed = [], False
    for step in steps:
        if not isinstance(step, dict) or "branch" not in step:
            out.append(step)
        elif "from" in step:
            out += _written_out(step, params, where)
            changed = True
        else:
            chains = step.get("branches")
            new = {k: _branched(v, params, where) if isinstance(v, list) else v for k, v in chains.items()} \
                if isinstance(chains, dict) else chains
            same = not isinstance(chains, dict) or all(new[k] is chains[k] for k in chains)
            out.append(step if same else {**step, "branches": new})
            changed = changed or not same
    return out if changed else steps

def _written_out(step, params, where):
    name = step["branch"]
    where = f"{where}: branch {name!r} with \"from\""
    if not (isinstance(name, str) and name.isidentifier()):
        raise ConfigError(f"{where}: its name is a param's name (letters, digits, _)")
    if name in params:
        raise ConfigError(f"{where}: {name!r} is taken by a param or another branch")
    if extra := sorted(set(step) - set(_CHOSEN_KEYS)):
        raise ConfigError(f"{where}: takes {list(_CHOSEN_KEYS)}, not {extra}")
    chains = step.get("branches")
    if not isinstance(chains, dict) or not chains or not all(
            isinstance(v, list) and all(isinstance(x, dict) for x in v) for v in chains.values()):
        raise ConfigError(f"{where}: needs \"branches\": {{name: [steps]}}")
    if bad := [k for k in chains if "'" in k]:
        raise ConfigError(f"{where}: the branch names {bad} hold a quote")
    default = str(step.get("default", next(iter(chains))))
    if default not in chains:
        raise ConfigError(f"{where}: its default {default!r} is not one of the branches {list(chains)}")
    params[name] = {"default": default, "from": step["from"], "choices": {k: {"branch": k} for k in chains},
                    **{k: step[k] for k in ("blind", "comment") if k in step}}
    out = []
    for choice, chain in chains.items():
        for x in _branched(chain, params, where):
            when = [w for w in (f"{name}.branch == '{choice}'", step.get("when"), x.get("when")) if w is not None]
            out.append({**x, "when": " and ".join(f"({w})" for w in when)})
    return out

# ---- Inheritance: a definition that "extends" another is that one with its own keys changed

_NOT_INHERITED = ("comment", "ref", "abstract", "extends", "variants")

_HEAD: dict = {} # str(file) -> (mtime, the keys `ls` and `tagged` need)

def _head(f):
    """{"abstract", "tags", "extends", "variants": [names]} of a file as written, cached until it changes (a variant's: of
    the child it is)"""
    f = Path(f)
    key = str(f)
    if key in _VARIANTS:
        v = _variant(f)
        if v is not None:
            return {k: v[1][k] for k in ("tags", "extends") if k in v[1]}
    if _FROZEN and key in _HEAD:
        return _HEAD[key][1]
    pre = _PRE.pop(key, None) or _snap_file(key)
    mt = pre[0] if pre is not None else f.stat().st_mtime_ns
    hit = _HEAD.get(key)
    if hit is None or hit[0] != mt:
        raw = _json(f, None if pre is None else pre[1])
        _RAW[key] = (mt, _copy(raw))
        kids = variants(f, raw)
        for k in _KIDS.pop(key, ()):
            _VARIANTS.pop(k, None)
        for name, child in kids.items():
            vf = f.parent / f"{name}.json"
            if _isfile(vf):
                raise ConfigError(f"{f}: the variant {name!r} is also a file, {vf}")
            _VARIANTS[str(vf)] = (f, child)
        _KIDS[key] = [str(f.parent / f"{name}.json") for name in kids]
        maps = {"maps": [[m.get("comment", ""), list(m["tags"])] for m in raw["maps"] if isinstance(m, dict) and m.get("tags")]} \
            if isinstance(raw.get("maps"), list) else {} # (a constellation's maps that carry tags of their own)
        hit = (mt, {k: raw[k] for k in ("abstract", "tags", "extends") if k in raw} | ({"variants": list(kids)} if kids else {}) | maps)
        _HEAD[key] = hit
    return hit[1]

def place(path):
    """(domain, parts below the domain without ".json") of a definition file, or (None, None) outside every config layer"""
    path = _real(str(path))
    for root in (*_EXTRA, PATH_CONFIG):
        try:
            rel = path.relative_to(_real(str(root)))
        except ValueError:
            continue
        if len(rel.parts) > 1:
            return rel.parts[0], rel.with_suffix("").parts[1:]
    return _LOCATED.get(str(path), (None, None)) # (below a `path` given to `locate`)

def base_of(domain, parts):
    """The loader ("base") of the definition at `parts` below `domain`: the folder it is in says it. The first folder below
    the resource when that is one of its loaders (fec/block, fec/conv, filter/fir, plan/builder), else the resource itself"""
    _ensure(domain)
    d = _DOMAINS.get(domain)
    if d is None:
        raise ConfigError(f"{domain}/{'/'.join(parts)}: no resource {domain!r}, have {domains()}")
    if len(parts) > 1 and parts[0].lower() in d.loaders:
        return parts[0].lower()
    if domain in d.loaders:
        return domain
    raise ConfigError(f"{domain}/{'/'.join(parts)}: a {domain} definition is in one of the folders {sorted(d.loaders)}")

def file_base(path):
    """The loader ("base") of a definition file, from where it is (`base_of`)"""
    domain, parts = place(path)
    if domain is None:
        raise ConfigError(f"{path}: not in a config folder (rp.add_config_path), so the folder can't say what it is")
    return base_of(domain, parts)

def _parent(path, ref):
    """The file a definition at `path` extends: `ref` below the definition's category first (fec/block: "rs/p25"), then below
    its domain. A variant's is the parent holding it"""
    v = _variant(path)
    if v is not None:
        return v[0]
    domain, parts = place(path)
    if domain is None:
        raise ConfigError(f"{path}: extends {ref!r}, but the file is not in a config folder, so there is nowhere to look")
    first = str(ref).split("/")[0]
    _ensure(first)
    if "/" in str(ref) and first in _DOMAINS and first != domain:
        raise ConfigError(f"{domain}/{'/'.join(parts)}: extends {ref!r} in another resource; a definition extends one of its own kind")
    hit = None
    if len(parts) > 1:
        hit, _ = locate(domain, ref, parts[0])
    if hit is None:
        hit, _ = locate(domain, ref)
    if hit is None:
        raise ConfigError(f"{domain}/{'/'.join(parts)}: extends {ref!r}, which is not a {domain} definition")
    return hit

def merge(parent, child):
    """A child definition over its parent: dicts merge key by key, lists and values replace, null deletes. comment and ref
    are the child's own; tags add to the parent's; params merge by name (a bare value pins the parent's default); "steps"
    given as a dict patches the parent's steps by id (see `patch_steps`)"""
    out = {k: v for k, v in parent.items() if k not in _NOT_INHERITED}
    for k, v in child.items():
        if k == "extends":
            continue
        if v is None:
            out.pop(k, None)
        elif k == "tags":
            out[k] = list(dict.fromkeys([*out.get(k, []), *v]))
        elif k == "params" and isinstance(out.get(k), dict) and isinstance(v, dict):
            ps = dict(out[k])
            for name, pv in v.items():
                old = ps.get(name)
                if pv is None:
                    ps.pop(name, None)
                elif isinstance(old, dict) and not isinstance(pv, dict):
                    ps[name] = {**old, "default": pv}
                elif isinstance(old, dict) and isinstance(pv, dict):
                    ps[name] = {**old, **pv}
                else:
                    ps[name] = pv
            out[k] = ps
        elif k == "steps" and isinstance(v, dict) and isinstance(out.get(k), list):
            out[k] = patch_steps(out[k], v)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep(out[k], v)
        else:
            out[k] = v
    return out

STEP_KINDS = ("signal", "sync", "wave", "symbol", "code", "link", "grid", "branch") # The keys that say what a step is

def step_id(step):
    """A profile step's id: its "id", else its kind ({"sync": "timing"}: "timing"), as a profile names it"""
    if "id" in step:
        return str(step["id"])
    return next((str(step[k]) for k in STEP_KINDS if k in step and isinstance(step[k], str)), None)

def patch_steps(steps, patch):
    """A parent's steps with a child's changes, by step id (`step_id`), in the order given:
        "<id>": {...}           merged into that step (as dicts merge: null deletes a key)
        "<id>": null            the step taken out
        "+before:<id>": [...]   steps put in before it; "+after:<id>" after it
        "+start": [...]         steps put first; "+end" last
    An id two steps share is an error: give them "id"s"""
    out = [dict(s) for s in steps]
    def at(sid):
        hits = [i for i, s in enumerate(out) if step_id(s) == sid]
        if len(hits) != 1:
            have = [step_id(s) for s in out]
            raise ConfigError(f"steps: {'no' if not hits else 'more than one'} step {sid!r} to patch (have {have}"
                              + ("; give them \"id\"s)" if hits else ")"))
        return hits[0]
    def new(v, key):
        if not isinstance(v, list) or not all(isinstance(x, dict) for x in v):
            raise ConfigError(f"steps: {key!r} takes a list of steps, not {v!r}")
        return [dict(x) for x in v]
    for key, v in patch.items():
        if key == "comment":
            continue
        if key == "+start":
            out[:0] = new(v, key)
        elif key == "+end":
            out += new(v, key)
        elif key.startswith(("+before:", "+after:")):
            where, _, sid = key[1:].partition(":")
            i = at(sid) + (where == "after")
            out[i:i] = new(v, key)
        elif v is None:
            del out[at(key)]
        elif isinstance(v, dict):
            i = at(key)
            out[i] = _deep(out[i], v)
        else:
            raise ConfigError(f"steps: {key!r} takes a dict (merged into the step) or null (taken out), not {v!r}")
    return out

def _deep(a, b):
    out = dict(a)
    for k, v in b.items():
        if v is None:
            out.pop(k, None)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep(out[k], v)
        else:
            out[k] = v
    return out

def join_comments(v, where="definition"):
    """`v` with every "comment" written as a list of lines made one string (the lines joined by spaces), at any depth"""
    if isinstance(v, dict):
        out = {}
        for k, x in v.items():
            if k == "comment" and isinstance(x, list):
                if not all(isinstance(s, str) for s in x):
                    raise ConfigError(f"{where}: a comment is a string or a list of strings, not {x!r}")
                out[k] = " ".join(x)
            else:
                out[k] = join_comments(x, where)
        return out
    if isinstance(v, list):
        return [join_comments(x, where) for x in v]
    return v

_EXPANDED: dict = {} # str(file) -> (what it depends on: the config state and each file's of its chain mtime, the definition)

def _stamp(path):
    """When a definition file last changed (a variant's: its parent's)"""
    v = _variant(path)
    if (got := _snap_file(str(v[0] if v is not None else path))) is not None:
        return got[0]
    try:
        return Path(v[0] if v is not None else path).stat().st_mtime_ns
    except OSError:
        return None

def expand(path, _chain=()):
    """The definition in a file with its "extends" chain applied (abstract or not), comments one string each, and its
    "base" from the folder it is in (`base_of`). Worked out once and kept until a file of its chain or the config
    directories change (a step built per burst or per frame reads its definitions again): each call gets its own copy"""
    key = str(path)
    hit = _EXPANDED.get(key)
    if hit is not None and _current(hit[0]):
        return _copy(hit[1])
    files = []
    obj = _expand(Path(path), _chain, files)
    if obj.get("base") == "profile": # (after "extends": a child patches the steps as written)
        obj = chosen_branches(obj, str(path))
    _EXPANDED[key] = ((state(), tuple(files)), obj)
    return _copy(obj)

def _copy(v):
    """A definition's own copy: its dicts and lists new, the numbers and strings in them shared (what JSON holds, many
    times faster than copy.deepcopy)"""
    if v.__class__ is dict:
        return {k: _copy(x) for k, x in v.items()}
    if v.__class__ is list:
        return [_copy(x) if x.__class__ is dict or x.__class__ is list else x for x in v]
    return v

def _current(seen):
    """Whether what an `expand` was worked out from (the config state, its files' times) still holds"""
    return seen[0] == state() and (_FROZEN or all(_stamp(f) == t for f, t in seen[1]))

def stamp(file):
    """What the definition `read(file)` gives was worked out from: compare it to tell whether an object built from it
    still holds (the config state, each file of its "extends" chain and its time)"""
    read(file)
    return _EXPANDED[str(file)][0]

def _expand(path, _chain, files):
    files.append((str(path), _stamp(path)))
    raw = read_raw(path)
    base = file_base(path)
    if "base" in raw:
        raise ConfigError(f"{path}: \"base\" is the folder the file is in ({base!r}), take the key out (python -m rpps fmt <config dir> does)")
    obj = {"base": base, **join_comments(raw, str(path))}
    ref = obj.get("extends")
    if ref is None:
        return spliced(obj, str(path))
    parent = _parent(path, ref)
    chain = (*_chain, _real(str(path)))
    if _real(str(parent)) in chain:
        raise ConfigError(f"extends loops: {' -> '.join(str(p) for p in (*chain, _real(str(parent))))}")
    above = _expand(Path(parent), chain, files)
    obj = spliced(obj, str(path), above.get("define")) # (a child may use its parents' values in what it writes)
    try:
        return {**merge(above, obj), "base": base}
    except ConfigError as e:
        if str(path) in str(e):
            raise
        raise ConfigError(f"{path}: {e}") from None

# ---- Values written once and used in several places: "define" and "$use"

def spliced(obj, where="definition", inherited=None):
    """`obj` with every {"$use": name} replaced by that name's value under "define" (or `inherited`'s, a parent's)

        "define": {"cells": {"map": "x/1k", "args": {"cp": {"param": "cp"}}}, "chain{n}": [...]},
        "steps": [{"$use": "cells", "symbol": "carriers"},                 an object: the other keys put over it
                  {"$use": "chain", "$with": {"n": "_a"}}]                 a list in a list: its items spliced in

    In an object, the value must be an object: the object's other keys go over its keys (one given null takes a key
    out). "$use" may be a list of names, or of {"$use": name, "$with": {...}}, merged in order. In a list, a value
    that is a list puts its items there. "$with" gives text for each "{x}" in the value's strings and keys (a string that
    is "{x}" alone takes the value as it is, whatever it is). A value may use others"""
    defs = {**(inherited or {}), **(obj.get("define") or {})}
    out = {k: (v if k == "define" else _splice(v, defs, where, ())) for k, v in obj.items()}
    if defs:
        out["define"] = defs
    return out

def _splice(v, defs, where, using):
    if v.__class__ is list:
        out = []
        for x in v:
            if x.__class__ is dict and "$use" in x:
                y = _use(x, defs, where, using)
                out.extend(y) if y.__class__ is list else out.append(y)
            else:
                out.append(_splice(x, defs, where, using))
        return out
    if v.__class__ is dict:
        if "$use" in v:
            return _use(v, defs, where, using)
        return {k: _splice(x, defs, where, using) for k, x in v.items()}
    return v

def _use(v, defs, where, using):
    """What {"$use": ..., "$with": ..., other keys} stands for"""
    own = {k: _splice(x, defs, where, using) for k, x in v.items() if k not in ("$use", "$with", "when")}
    names = v["$use"] if isinstance(v["$use"], list) else [v["$use"]]
    got = []
    for n in names:
        given = v.get("$with") or {}
        if isinstance(n, dict):
            if set(n) - {"$use", "$with"}:
                raise ConfigError(f"{where}: \"$use\" takes names, or {{\"$use\": name, \"$with\": {{...}}}}, not {n!r}")
            given, n = {**given, **(n.get("$with") or {})}, n.get("$use")
        if not isinstance(n, str) or n not in defs:
            raise ConfigError(f"{where}: \"$use\" {n!r} is not under \"define\" ({sorted(defs)})")
        if n in using:
            raise ConfigError(f"{where}: \"define\" uses itself: {' -> '.join((*using, n))}")
        got.append(_splice(_filled(defs[n], given), defs, where, (*using, n)))
    if len(got) == 1 and not own and got[0].__class__ is not dict:
        out = got[0]
    else:
        if any(g.__class__ is not dict for g in got):
            raise ConfigError(f"{where}: \"$use\" {v['$use']!r}: only objects merge, with each other or with other keys")
        out = {}
        for g in got:
            out.update(g)
        for k, x in own.items():
            if x is None:
                out.pop(k, None)
            else:
                out[k] = x
    if "when" in v: # (the item's own condition: on an object, or on each item it splices into a list)
        both = lambda x: {**x, "when": v["when"] if "when" not in x else f"({v['when']}) and ({x['when']})"}
        out = [both(x) for x in out] if out.__class__ is list else both(out)
    return out

def _filled(v, given):
    """A defined value with "{x}" replaced in its strings by `given`'s x"""
    if not given:
        return _copy(v)
    if v.__class__ is str:
        if v[:1] == "{" and v[-1:] == "}" and v[1:-1] in given:
            return _copy(given[v[1:-1]])
        for k, x in given.items():
            v = v.replace("{" + k + "}", str(x))
        return v
    if v.__class__ is dict:
        return {_filled(k, given): _filled(x, given) for k, x in v.items()}
    if v.__class__ is list:
        return [_filled(x, given) for x in v]
    return v

# ---- Tags: who uses a definition (a standard, a system), from the list in config/tags.json

def tags():
    """{tag: {"comment", "ref"}} of every config layer's tags.json (user layers win). The shipped one is read even with
    `use_shipped(False)`: it names tags, it holds no definitions"""
    out: dict = {}
    for root in (PATH_CONFIG, *reversed(_EXTRA)):
        f = Path(root) / "tags.json"
        if _isfile(f):
            out.update(read_raw(f).get("tags", {}))
    return dict(sorted(out.items()))

def file_tags(f, _chain=()):
    """The tags of a definition file, its parents' included"""
    h = _head(f)
    own = list(h.get("tags", []))
    if "extends" not in h:
        return own
    parent = _parent(f, h["extends"])
    if _real(str(parent)) in _chain:
        return own
    return list(dict.fromkeys([*file_tags(parent, (*_chain, _real(str(f)))), *own]))

def map_tags(f, _chain=()):
    """[(map name, its tags)] of the maps of a definition file that carry tags of their own (a constellation map a
    standard labels the set by: `{"map": [...], "comment": "DVB-S2", "tags": ["dvb-s2"]}`); a child that writes no
    "maps" has its parent's"""
    h = _head(f)
    if "maps" in h:
        return [tuple(m) for m in h["maps"]]
    if "extends" not in h:
        return []
    parent = _parent(f, h["extends"])
    if _real(str(parent)) in _chain:
        return []
    return map_tags(parent, (*_chain, _real(str(f))))

def tagged(tag=None, all=False):
    """Definitions carrying `tag`: {resource: [refs below it]}. No tag: {tag: {resource: [refs]}} for every tag in use.
    A map that carries a tag of its own lists as "<ref> (<map>)", e.g. "psk/qpsk (DVB-S2)": `rp.symbol.load(ref, map)`.
    all: abstract parents too"""
    found: dict = {}
    for root in roots():
        root = Path(root)
        if not _isdir(root):
            continue
        for d in _subdirs(root):
            for f in _files(d):
                if not all and _head(f).get("abstract"):
                    continue
                ref = f.relative_to(d).with_suffix("").as_posix()
                own = [(ref, t) for t in file_tags(f)] + [(f"{ref} ({name})", t) for name, ts in map_tags(f) for t in ts]
                for r, t in own:
                    lst = found.setdefault(t, {}).setdefault(d.name, [])
                    if r not in lst:
                        lst.append(r)
    if tag is None:
        return dict(sorted(found.items()))
    t = str(tag).lower()
    if t not in found and t not in tags():
        raise ConfigError(f"No tag {tag!r}, have {sorted(tags())}")
    return found.get(t, {})

_RESOLVED: dict = {} # (file, its params) -> (what it was worked out from, the definition resolved)
_RESOLVED_KEPT = 256

def resolve_file(file, params=None, name="definition", strict=True):
    """`resolve(read(file), params, name, strict)`, kept until a file of its "extends" chain or the config directories
    change (a profile loads the same long interleaver for each of its branches): each call gets its own copy.
    Params JSON can't say, and a definition filled from a table, are worked out each time"""
    try:
        key = (str(file), json.dumps(params or {}, sort_keys=True), strict)
    except (TypeError, ValueError):
        return resolve(read(file), params, name, strict)
    memo = search_memo()
    if memo is not None and (got := memo.get(("resolved", state(), *key))) is not None:
        return _copy(got) # (a search takes the config as it first read it: `search_memo`)
    obj = read(file) if (hit := _RESOLVED.get(key)) is None or not _current(hit[0]) else None
    if obj is None:
        if memo is not None:
            memo[("resolved", state(), *key)] = hit[1]
        return _copy(hit[1])
    out = resolve(obj, params, name, strict)
    if not any(isinstance(v, dict) and "table" in v for v in (obj.get("params") or {}).values()):
        if len(_RESOLVED) >= _RESOLVED_KEPT:
            _RESOLVED.clear()
        _RESOLVED[key] = (_EXPANDED[str(file)][0], out)
        if memo is not None:
            memo[("resolved", state(), *key)] = out
    return _copy(out)

def load(domain, name, category=None, path=None, params=None, example=False):
    """Load `name` of a domain: find the file, then hand its object to the loader of its "base" category.
    params: values for the definition's parameters (see `resolve`). example: fill the others with their examples"""
    file = find(domain, name, category, path)
    if file is None:
        have = ls(domain, path)
        if category and category != domain: # (references below the category, as `name` is)
            have = {k.partition("/")[2] or domain: v for k, v in have.items() if k.partition("/")[0] == category}
        raise FileNotFoundError(f"{domain}/{name}: not found{hint(domain, name, have)}")
    if example:
        params = {**examples(read(file)), **(params or {})}
    return load_obj(domain, name, resolve_file(file, params, f"{domain}/{name}"), None, resolved=True)

def load_ref(ref, **params):
    """Any definition by its path below config/: `rp.load("fec/block/rs/204_188")`, `rp.load("crc/crc32_mpeg2")`,
    `rp.load("profile/ieee802154/2450", sps=8)`. The first part is the resource (`rp.domains()` lists them), the rest the
    reference within it (a bare name works when it is unique). params: values for the definition's "params" """
    domain, _, rest = str(ref).strip("/").partition("/")
    _ensure(domain)
    if domain not in _DOMAINS:
        raise ConfigError(f"{ref}: no resource {domain!r}, have {domains()}")
    if not rest:
        raise ConfigError(f"{ref}: name a definition below {domain}/, have {ls(domain)}")
    return load(domain, rest, params=params)

# ---- Keys nothing read: a definition's or a step's settings, checked after it is built

class Keys(dict):
    """A dict that records which keys were asked for (`read`), so the keys nothing used can be reported. Going over it
    (iterating, items(), copying) counts as using every key: whatever took the whole dict decides. `read` can be one set
    shared by several Keys (a sync step and the settings merged into its method)"""
    allowed = None # The keys that may be asked for (a step's declared ones, while the tests build it), None: any

    def __init__(self, *args, read=None, **kw):
        super().__init__(*args, **kw)
        self.read = set() if read is None else read
        self.whole = False

    def _note(self, k):
        if self.allowed is not None and k not in self.allowed:
            raise AssertionError(f"a step builder reads the key {k!r}, which its declaration lacks (rpps.profile.steps)")
        self.read.add(k)

    def __getitem__(self, k):
        self._note(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        self._note(k)
        return super().get(k, default)

    def __contains__(self, k):
        self._note(k)
        return super().__contains__(k)

    def pop(self, k, *default):
        self._note(k)
        return super().pop(k, *default)

    def setdefault(self, k, default=None):
        self._note(k)
        return super().setdefault(k, default)

    def _all(self):
        self.whole = True

    def __iter__(self):
        self._all()
        return super().__iter__()

    def keys(self):
        self._all()
        return super().keys()

    def items(self):
        self._all()
        return super().items()

    def values(self):
        self._all()
        return super().values()

    def copy(self):
        self._all()
        return dict(super().items())

def unused(obj, exempt=()):
    """The keys of a `Keys` nothing read (none when it was gone over whole, or is a plain dict)"""
    if not isinstance(obj, Keys) or obj.whole:
        return []
    return sorted(k for k in dict.keys(obj) if k not in obj.read and k not in exempt)

def warn_unused(obj, where, exempt=(), stacklevel=3, known=()):
    """A ConfigWarning naming the keys of `obj` nothing read. known: the keys it could have said, to suggest from"""
    import warnings
    keys = unused(obj, exempt)
    if keys:
        near = "".join(suggest(k, known) for k in keys if k not in known)
        warnings.warn(f"{where}: {', '.join(repr(k) for k in keys)} not used (misspelt, or not a setting of what it names){near}",
                      ConfigWarning, stacklevel=stacklevel)
    return keys

# What a definition carries for the loaders around it, never read by its own loader ("guess": what a blind tool that
# found it measured)
DEFINITION_KEYS = ("base", "comment", "ref", "extends", "abstract", "tags", "params", "derive", "examples", "guess",
                   "variants", "define")

def load_obj(domain, name, obj, params=None, resolved=False):
    """Build a definition already read from JSON (or made in code) with the loader of its "base" (resolved: its
    parameters are filled in already, `resolve_file`)"""
    if not resolved:
        obj = resolve(join_comments(obj, f"{domain}/{name}"), params, f"{domain}/{name}")
    _ensure(domain)
    d = _DOMAINS.get(domain)
    base = str(obj.get("base", "")).lower()
    if d is None or base not in d.loaders:
        raise ConfigError(f"No {domain} loader for base {obj.get('base')!r} in {name}, have {sorted(d.loaders) if d else []}")
    if domain == "profile": # (a profile checks its own keys and its steps': rpps.profile.Profile)
        return d.loaders[base](name, obj)
    obj = Keys(obj)
    kind = dict.get(obj, "type", dict.get(obj, "kind"))
    keys = definition_keys(domain, base, kind if kind is None or isinstance(kind, str) else None)
    if keys is not None:
        validate_keys(obj, keys, f"{domain}/{name}", (*DEFINITION_KEYS, "type", "kind"))
        if STRICT:
            obj.allowed = frozenset((*keys, *DEFINITION_KEYS, "type", "kind"))
    try:
        out = d.loaders[base](name, obj)
    except ConfigError:
        raise
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise _bad_definition(f"{domain}/{name}", obj, keys or (), e) from e
    finally:
        obj.allowed = None
    warn_unused(obj, f"{domain}/{name}", DEFINITION_KEYS, known=keys or ())
    return out

class _BadValue(ConfigError, ValueError):
    """A loader's ValueError, of a definition"""

def _bad_definition(where, obj, declared, e):
    """What a loader raised, as the ConfigError that names the definition: a key it takes and the definition lacks, else
    the loader's own words"""
    if isinstance(e, KeyError) and e.args and isinstance(e.args[0], str):
        k = e.args[0]
        if k in declared and not dict.__contains__(obj, k):
            return ConfigError(f"{where}: needs {k!r}")
        return ConfigError(f"{where}: no {k!r}")
    if isinstance(e, ValueError):
        return _BadValue(f"{where}: {e}")
    return ConfigError(f"{where}: {type(e).__name__}: {e}")

# ---- Declared keys: what a definition or a profile step takes

TYPES = {"int": "a whole number", "float": "a number", "str": "a string", "bool": "true or false", "list": "a list",
         "dict": "an object", "any": "any value"}

@dataclass(frozen=True)
class Key:
    """A key a step kind or sync method takes. type: of `TYPES`, alternatives joined by "|" ("float|list"); null is
    always accepted (the operator's default). choices: the values it takes, when only some"""
    type: str = "any"
    help: str = ""
    required: bool = False
    choices: tuple = ()

    @classmethod
    def of(cls, v):
        """A Key, or its short form: "<type>[!][{a,b}] help", "!" for a required one ("int! decimation ratio")"""
        if isinstance(v, Key):
            return v
        head, _, text = str(v).partition(" ")
        head, brace, choices = head.partition("{")
        out = cls(head.rstrip("!"), text.strip(), head.endswith("!"), tuple(choices.rstrip("}").split(",")) if brace else ())
        if bad := [t for t in out.type.split("|") if t not in TYPES]:
            raise ValueError(f"key {v!r}: no type {bad[0]!r} (have {sorted(TYPES)})")
        return out

    def wrong(self, value):
        """What is wrong with a value ("takes a number, not 'four'"), None when it will do"""
        if value is None:
            return None
        if not any(_is(value, t) for t in self.type.split("|")):
            return f"takes {' or '.join(TYPES[t] for t in self.type.split('|'))}, not {value!r}"
        if self.choices and str(value) not in self.choices:
            return f"is one of {', '.join(self.choices)}, not {value!r}"
        return None

def _is(v, t):
    if getattr(v, "ndim", None) == 0: # (a numpy scalar: a spec made in code)
        v = v.item()
    if t == "any":
        return True
    if t == "bool":
        return isinstance(v, bool) or (isinstance(v, int) and v in (0, 1))
    if t in ("int", "float"):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and (t == "float" or float(v).is_integer())
    if t == "str":
        return isinstance(v, str)
    if t == "dict":
        return isinstance(v, dict)
    return isinstance(v, (list, tuple)) or getattr(v, "ndim", 0) > 0

DEFINITION_TYPES = {} # (resource, base, type) -> {key: Key}; type "*": every type of that base
STRICT = False        # The tests' switch: a loader or step builder reading a key its declaration lacks is an error
_DECLARED = False     # rpps._definition_keys read

def declare_definition(domain, keys, type=None, base=None):
    """The keys of a kind of definition: {name: Key or "<type>[!] help"} (see `Key.of`) for `domain`'s definitions of
    `type` (its "type", a pulse's "kind"; None: those that say none; "*": any) in the folder `base` (default: the
    resource's own). Checked when one loads: a missing required key or a value of the wrong type is a ConfigError, and
    an unused key's warning suggests from them"""
    _shipped_keys() # (so a declaration made now goes over a shipped one, not under it)
    DEFINITION_TYPES[(domain, base or domain, type)] = {k: Key.of(v) for k, v in keys.items()}

def definition_keys(domain, base=None, type=None):
    """{key: Key} a definition of that resource, folder and type takes, None when that kind is not declared"""
    _shipped_keys()
    base = base or domain
    return DEFINITION_TYPES.get((domain, base, type), DEFINITION_TYPES.get((domain, base, "*")))

def _shipped_keys():
    global _DECLARED
    if not _DECLARED:
        _DECLARED = True
        from . import _definition_keys # noqa: F401 (declares the shipped kinds)

def validate_keys(values, keys, where, common=()):
    """The missing required keys and wrong values of a definition or step, all in one ConfigError (values read without
    being recorded as used: `Keys`). common: keys that are not its own, left out of the suggestions"""
    missing = [k for k, key in keys.items() if key.required and not dict.__contains__(values, k)]
    wrong = [f"{k!r} {why}" for k, key in keys.items()
             if dict.__contains__(values, k) and (why := key.wrong(dict.__getitem__(values, k)))]
    if missing:
        near = "".join(suggest(k, missing) for k in dict.keys(values) if k not in keys and k not in common)
        wrong.insert(0, f"needs {', '.join(repr(k) for k in missing)}{near}")
    if wrong:
        raise ConfigError(f"{where}: {'; '.join(wrong)}")

# ---- Parameters given when a definition is loaded

def declared(obj):
    """{name: default (None: required)} of a definition's "params": {"pci": {"default": 0, "example": 7, "comment": ...}} or {"pci": 0}"""
    out = {}
    for k, v in (obj.get("params") or {}).items():
        out[k] = v.get("default") if isinstance(v, dict) else v
    return out

def examples(obj):
    """Example values for a definition's parameters: each one's "example", else its default (tests and docs load with these)"""
    return {k: (v.get("example", v.get("default")) if isinstance(v, dict) else v) for k, v in (obj.get("params") or {}).items()}

def resolve(obj, params=None, name="definition", strict=True):
    """The definition with its parameters filled in

    A definition declares what it takes under "params" and uses them anywhere in its values:
        {"param": "channel"}                                     the value given (or its default)
        {"expr": "((ns//2 + 1)*(2*pci + 1) << 9) + pci"}        integer arithmetic over the parameters
        {"each": "(i*181) % 196", "n": 196}                       a list: the expression for i = 0 .. n-1
        {..., "when": "modulation == '16qam'"}                  in a list: the item only where the expression holds
    ("each" lists and "when" are applied even in a definition without parameters.)
    An expression may use + - * // % ** << >> & | ^ ~, comparisons, `a if c else b`, and/or, number, string and list
    literals, indexing, min / max / abs / len / ceil / floor / round / log2 / popcount (ones of an integer): no calls beyond those, no attributes but a
    choice's fields.

    "derive": {name: expression, ...} names values worked out from the parameters, in order (each may use those before
    it), for a definition whose values share long expressions; they are used as parameters are, and are not given.

    A param may say its "type" (int, float, str, bool), "min" and "max": a value outside them is an error at load.

    A parameter may name a "table" (config/table, one key column): its value picks a row, whose columns are the values
    of the other parameters that were not given and default to null (a reference waveform's id filling in its numbers).

    A parameter may list its "choices": the values it takes, each with a bundle of fields one choice sets together
        "modulation": {"default": "qpsk", "choices": {"qpsk": {"constellation": "qpsk", "bits": 2},
                                                      "16qam": {"constellation": "qam/16", "bits": 4}}}
    then {"param": "modulation.constellation"}, or `modulation.bits` in an expression, is the chosen bundle's field
    ("choices": [2, 4, 8] only checks the value). A value that is not one of them is an error.
    strict: a parameter the definition does not declare is an error (a typo); a chain passes its parameters on
    with strict=False, so each stage takes the ones it knows.
    """
    if "define" in obj: # (a definition made in code: one read from a file is spliced already)
        obj = {k: v for k, v in spliced(obj, name).items() if k != "define"}
    obj = chosen_branches(obj, name) # (likewise)
    params = dict(params or {})
    decl = declared(obj)
    unknown = [k for k in params if k not in decl]
    if unknown and strict:
        near = "".join(suggest(k, decl) for k in unknown)
        raise ConfigError(f"{name}: unknown parameter(s) {unknown}; it takes {sorted(decl) or 'none'}{near}")
    values = {k: params.get(k, v) for k, v in decl.items()}
    _from_table(obj, values, name)
    missing = [k for k, v in values.items() if v is None]
    if missing and _uses_params(obj):
        raise ConfigError(f"{name}: parameter(s) {missing} needed, e.g. load(..., {missing[0]}=...)")
    derive = obj.get("derive") or {}
    if not (decl or derive or _uses_params(obj)):
        return obj
    typed(obj, values, name)
    values = chosen(obj, values, name)
    for k, e in derive.items():
        if k in decl:
            raise ConfigError(f"{name}: derive {k!r} is a parameter's name")
        values[k] = evaluate(e, values, f"{name}: derive {k}")
    out = _subst(obj, values, name)
    if decl: # The filled-in definition says what it was given: `declared` of it gives the values used, not the defaults
        out = dict(out)
        out["params"] = {k: ({**v, "default": values[k]} if isinstance(v, dict) else values[k]) for k, v in obj["params"].items()}
    return out

def _from_table(obj, values, name):
    """A param with "table": its value picks a row of that table (config/table, one key column), whose columns fill the
    other params that have no value (not given, default null)"""
    for k, spec in (obj.get("params") or {}).items():
        if not isinstance(spec, dict) or "table" not in spec or values.get(k) is None:
            continue
        file = find("table", spec["table"])
        if file is None:
            raise ConfigError(f"{name}: param {k}: no table {spec['table']!r}")
        t = read(file)
        key, columns = t.get("key"), t.get("columns", [])
        key = key[0] if isinstance(key, list) and len(key) == 1 else key
        if key not in columns:
            raise ConfigError(f"{name}: param {k}: table {spec['table']!r} needs one key column")
        at = columns.index(key)
        for row in t.get("rows", []):
            if row[at] == values[k]:
                values.update({c: v for c, v in zip(columns, row) if c != k and c in values and values[c] is None})
                break

def _choice(choices, value):
    """The key of `choices` (a list, or a dict of bundles) that is `value`: equal, or its text (JSON keys are strings)"""
    for c in choices:
        if c == value or (isinstance(c, str) and not isinstance(value, str) and c == str(value)):
            return c
    raise KeyError(value)

_TYPES = {"int": (int,), "float": (int, float), "str": (str,), "bool": (bool,)}

def typed(obj, values, name="definition"):
    """Check each param against its "type" (int, float, str, bool), "min" and "max", where it says them: a value of the
    wrong kind is an error when loading, not a failure later in a step"""
    for k, spec in (obj.get("params") or {}).items():
        v = values.get(k)
        if not isinstance(spec, dict) or v is None:
            continue
        t = spec.get("type")
        if t is not None:
            if t not in _TYPES:
                raise ConfigError(f"{name}: param {k}: type is one of {sorted(_TYPES)}, not {t!r}")
            if not isinstance(v, _TYPES[t]) or (t != "bool" and isinstance(v, bool)):
                raise ConfigError(f"{name}: {k}={v!r} is not {'an' if t == 'int' else 'a'} {t}")
        if "min" in spec and v < spec["min"]:
            raise ConfigError(f"{name}: {k}={v!r} is below its minimum {spec['min']}")
        if "max" in spec and v > spec["max"]:
            raise ConfigError(f"{name}: {k}={v!r} is above its maximum {spec['max']}")

def chosen(obj, values, name="definition"):
    """The parameter values with each choice checked and its bundle's fields added as "<param>.<field>" """
    out = dict(values)
    for k, spec in (obj.get("params") or {}).items():
        if not isinstance(spec, dict) or "choices" not in spec or values.get(k) is None:
            continue
        choices = spec["choices"]
        try:
            c = _choice(choices, values[k])
        except KeyError:
            raise ConfigError(f"{name}: {k}={values[k]!r} is not one of its choices {list(choices)}") from None
        if isinstance(choices, dict):
            for f, v in (choices[c] or {}).items():
                if f != "comment":
                    out[f"{k}.{f}"] = v
    return out

def _uses_params(v):
    if isinstance(v, dict):
        return "param" in v or "expr" in v or "each" in v or "when" in v or any(_uses_params(x) for k, x in v.items() if k not in ("params", "derive"))
    if isinstance(v, list):
        return any(_uses_params(x) for x in v)
    return False

def _subst(v, values, name):
    if isinstance(v, dict):
        if set(v) == {"param"}:
            if v["param"] not in values:
                raise ConfigError(f"{name}: {v['param']!r} is not a parameter or a choice's field ({sorted(values)})")
            return values[v["param"]]
        if set(v) <= {"expr", "comment"} and "expr" in v:
            return evaluate(v["expr"], values, name)
        if set(v) <= {"each", "n", "comment"} and "each" in v: # A list: the expression at i = 0 .. n-1
            n = _subst(v["n"], values, name)
            at = dict(values) # (one copy, `i` set in it: a list can be thousands long)
            out = []
            for at["i"] in range(int(n)):
                out.append(evaluate(v["each"], at, name))
            return out
        return {k: (x if k in ("params", "derive") else _subst(x, values, name)) for k, x in v.items()}
    if isinstance(v, list):
        out = []
        for x in v:
            if isinstance(x, dict) and "when" in x:
                if not evaluate(x["when"], values, name):
                    continue # Not in this variant
                x = {k: y for k, y in x.items() if k != "when"}
            out.append(_subst(x, values, name))
        return out
    return v

import math as _math
_FUNCS = {"min": min, "max": max, "abs": abs, "len": len, "ceil": _math.ceil, "floor": _math.floor, "round": round,
          "log2": _math.log2, "popcount": lambda v: bin(v).count("1")}

def evaluate(expr, values, name="expression"):
    """Value of a small integer expression over `values` (see `resolve`): parsed and checked node by node, then compiled
    (never handed to eval() as written)"""
    try:
        fn, used = _compile(str(expr))
    except SyntaxError as e:
        raise ConfigError(f"{name}: can't parse {expr!r}: {e.msg}") from None
    try:
        r = fn(values)
        if getattr(r, "ndim", None) == 0 and r.dtype.kind == "b": # (a numpy scalar's comparison)
            return bool(r)
        return r
    except _Refused as e:
        raise ConfigError(f"{name}: {expr!r}: {e} is not allowed in a definition expression") from None
    except KeyError as e:
        # A name the values don't have, told only when it is reached (`flags and flags & 16` with no flags field)
        k = e.args[0] if e.args else None
        if k in used and k not in values:
            what = "a choice's field" if used[k] else "a parameter"
            raise ConfigError(f"{name}: {expr!r} uses {k!r}, which is not {what} ({sorted(values)})") from None
        raise

class _Refused(Exception):
    """A node an expression may not have, reached"""

def _refuse(what):
    raise _Refused(what)

_BINS = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.Pow, ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor, ast.Div)
_UNARY = (ast.USub, ast.UAdd, ast.Invert, ast.Not)
_CMPS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn)
_GLOBALS = {"__builtins__": {}, "_refuse": _refuse, **{f"_{k}": v for k, v in _FUNCS.items()}}

@functools.lru_cache(maxsize=4096)
def _compile(expr):
    """(function of the values, {name it may look up: is a choice's field}), once per text

    The tree is rebuilt from the allowed nodes alone: every name becomes a look-up in the values, every call one of
    `_FUNCS`, and anything else a refusal raised if it is reached."""
    used = {}
    call = lambda f, *args: ast.Call(ast.Name(f, ast.Load()), list(args), [])
    def look(key, attribute):
        used[key] = attribute
        return ast.Subscript(ast.Name("_v", ast.Load()), ast.Constant(key), ast.Load())
    def walk(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float, bool, str, type(None))):
            return ast.Constant(n.value)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name): # A choice's field
            return look(f"{n.value.id}.{n.attr}", True)
        if isinstance(n, ast.Name):
            return look(n.id, False)
        if isinstance(n, ast.BinOp) and isinstance(n.op, _BINS):
            return ast.BinOp(walk(n.left), n.op, walk(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, _UNARY):
            return ast.UnaryOp(n.op, walk(n.operand))
        if isinstance(n, ast.Compare) and all(isinstance(o, _CMPS) for o in n.ops):
            return ast.Compare(walk(n.left), n.ops, [walk(x) for x in n.comparators])
        if isinstance(n, ast.BoolOp):
            return ast.BoolOp(n.op, [walk(x) for x in n.values])
        if isinstance(n, ast.IfExp):
            return ast.IfExp(walk(n.test), walk(n.body), walk(n.orelse))
        if isinstance(n, (ast.List, ast.Tuple)):
            return ast.List([walk(x) for x in n.elts], ast.Load())
        if isinstance(n, ast.Subscript) and not isinstance(n.slice, ast.Slice):
            return ast.Subscript(walk(n.value), walk(n.slice), ast.Load())
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return call(f"_{n.func.id}", *[walk(a) for a in n.args])
        what = n.slice if isinstance(n, ast.Subscript) else n
        return call("_refuse", ast.Constant(type(what).__name__))
    body = walk(ast.parse(expr, mode="eval").body)
    args = ast.arguments(posonlyargs=[], args=[ast.arg("_v")], kwonlyargs=[], kw_defaults=[], defaults=[])
    tree = ast.fix_missing_locations(ast.Expression(ast.Lambda(args, body)))
    return eval(compile(tree, "<definition>", "eval"), _GLOBALS), used

# ---- Writing definitions

_FIRST = ("base", "extends", "abstract", "type", "comment", "ref", "tags") # Header keys, in this order ("base" only in code: a file's folder says it)

WIDTH = 120 # Columns a line of a definition file fills before what is on it is spread over several

def format_json(v, ind=0, used=0, spread=False):
    """The style of every file in config/: header keys first; whatever fits on its line (`WIDTH`) on one line, a list of
    numbers always on one; table and variant "rows" and a param's "choices" bundles one a line, however long.
    used: columns already taken on the line this value starts on. spread: never on one line"""
    pad = "  " * ind
    if isinstance(v, list) and not any(isinstance(x, (list, dict)) for x in v):
        return json.dumps(v)
    if not isinstance(v, (list, dict)) or not v:
        return json.dumps(v)
    if ind > 0 and not spread and not _has_bundles(v):
        one = json.dumps(v)
        if used + len(one) + 1 <= WIDTH: # (+1: the comma after it)
            return one
    if isinstance(v, dict):
        keys = [k for k in _FIRST if k in v] + [k for k in v if k not in _FIRST] if ind == 0 else list(v)
        lines = []
        for k in keys:
            head = f"{pad}  {json.dumps(k)}: "
            x = v[k]
            if k == "comment" and isinstance(x, (str, list)) and all(isinstance(s, str) for s in x if isinstance(x, list)):
                lines.append(head + _format_comment(" ".join(x) if isinstance(x, list) else x, pad, len(head)))
                continue
            if k == "choices" and isinstance(x, dict) and x:
                lines.append(head + "{\n" + ",\n".join(f"{pad}    {json.dumps(c)}: {json.dumps(b)}" for c, b in x.items())
                             + f"\n{pad}  }}")
                continue
            lines.append(head + format_json(x, ind + 1, len(head), spread=k == "rows" and isinstance(x, list)))
        return "{\n" + ",\n".join(lines) + f"\n{pad}}}"
    if spread: # (table rows: one a line, whatever they hold)
        return "[\n" + ",\n".join(f"{pad}  {json.dumps(x)}" for x in v) + f"\n{pad}]"
    return "[\n" + ",\n".join(f"{pad}  {format_json(x, ind + 1, len(pad) + 2)}" for x in v) + f"\n{pad}]"

def _has_bundles(v):
    """Whether a value holds "choices" bundles, which are spread: what holds them is then not put on one line"""
    if isinstance(v, dict):
        return isinstance(v.get("choices"), dict) and bool(v["choices"]) or any(_has_bundles(x) for x in v.values())
    return isinstance(v, list) and any(_has_bundles(x) for x in v)

def comment_lines(text, width):
    """`text` cut at spaces into lines of at most `width` characters as JSON strings (a word longer is a line of its own),
    each line ending a sentence or clause (". ", "; ", ": ") where one ends in its second half: " ".join gives `text` back"""
    words, lines, cur = text.split(" "), [], []
    size = lambda ws: len(json.dumps(" ".join(ws)))
    for w in words:
        if cur and size([*cur, w]) > width:
            cut = next((i + 1 for i in range(len(cur) - 1, len(cur)//2 - 1, -1) if cur[i].endswith((".", ";", ":"))), len(cur))
            lines.append(" ".join(cur[:cut]))
            cur = cur[cut:]
        cur.append(w)
    return lines + [" ".join(cur)]

def _format_comment(text, pad, used):
    """A comment on one line when it fits, else a list of lines (`comment_lines`), one a line"""
    if used + len(json.dumps(text)) + 1 <= WIDTH:
        return json.dumps(text)
    lines = comment_lines(text, WIDTH - len(pad) - 4 - 1)
    return "[\n" + ",\n".join(f"{pad}    {json.dumps(s)}" for s in lines) + f"\n{pad}  ]"

def save(domain, category, ref, obj, dest=None, overwrite=False):
    """Write a definition to <dest>/<domain>/<category>/<ref>.json and return the file. Its "base" is not written: the
    folder says it, and must say the same (`base_of`)

    ref: the name, with any group folders ("taps/my_filter"): lowercase letters, digits, "_", "-" and "." in each part, never absolute or "..".
    dest: a config directory laid out like config/, or the name of one searched (`add_config_path`); default the first one
    added with `add_config_path`. Never the shipped
    config/ by default: pass dest=_config.PATH_CONFIG to write there on purpose. Refuses to replace an existing file unless `overwrite`"""
    ref = str(ref).lower()
    if not ref or not all(re.fullmatch(r"[a-z0-9_.\-]+", part) and not part.startswith(".") for part in ref.split("/")):
        raise ValueError(f"{ref!r} is not a definition name: use lowercase letters, digits, _ - . in folders and name")
    if not dest and not _EXTRA:
        raise ConfigError("save: no destination; pass dest=<config dir> or add one with rp.add_config_path(dir)")
    root = _destination(dest) if dest else _EXTRA[0]
    parts = (*([category] if category and category != domain else []), *ref.split("/"))
    out = file_obj(domain, parts, _plain(obj))
    file = root.joinpath(domain, *parts[:-1], f"{parts[-1]}.json")
    if file.exists() and not overwrite:
        raise FileExistsError(f"{file} exists (overwrite=True replaces it)")
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(format_json(out) + "\n")
    if _FROZEN:
        snap = _snap()
        _drop() # (what was kept does not know this file)
        if snap is not None: # (the snapshot is the files as RPPS read them: this one too)
            snap.files[str(file)] = (file.stat().st_mtime_ns, file.read_text())
            _SNAPS[snap.roots] = snap = _Snap(snap.roots, snap.files)
            _save_snapshot(snap)
    return file

def _plain(v):
    """A definition made in code as JSON holds it: numpy's arrays and numbers as lists and numbers, tuples and sets as lists"""
    if isinstance(v, dict):
        return {_plain(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_plain(x) for x in v]
    return v.tolist() if hasattr(v, "tolist") else v

def _destination(dest):
    """The directory a `save`'s dest means: the config directory of that name, else the path itself"""
    hits = [r for n, r in config_paths() if n == str(dest)]
    if len(hits) > 1:
        raise ConfigError(f"save: {dest!r} names several config directories ({', '.join(map(str, hits))}): give the path")
    return hits[0] if hits else Path(dest)

def file_obj(domain, parts, obj):
    """A definition made in code as its file at `parts` below `domain` holds it: without "base", which the folder says,
    and which must be the one it has (`base_of`)"""
    base = base_of(domain, parts)
    if str(obj.get("base", base)).lower() != base:
        raise ConfigError(f"a {obj['base']!r} definition does not go in {domain}/{'/'.join(parts)}, whose folder says {base!r}")
    return {k: v for k, v in obj.items() if k != "base"}


LOG_CODING = logging.INFO
LOG_CODING_TYPES = logging.WARNING

LOG_SCRAM = logging.INFO

LOG_MOD = logging.INFO
LOG_MOD_CONST = logging.WARNING
