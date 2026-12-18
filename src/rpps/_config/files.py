"""Where a name is found among the config paths, and what is cached of it (rpps._config)"""
import copy
import functools
import json
import os
import warnings
from pathlib import Path

from .. import _strings
from ..errors import ConfigError
from . import current
from .common import PATH_CONFIG
from .current import search_memo
from .disk import _fingerprint, _isdir, _pmap, _snap, _walk
from .paths import roots
from .reading import _exists, _head, _prefetch
from .selection import state

_s = _strings.of(__name__)

def layers(kind):
    """Directories holding definitions of a kind ("constellation", "fec", ...), highest priority first"""
    if current._FROZEN:
        key = (kind, tuple(roots()))
        if (got := current._LAYERS.get(key)) is None:
            got = current._LAYERS[key] = tuple(d / kind for d in key[1] if _isdir(d / kind))
        return list(got)
    memo = search_memo()
    if memo is None:
        return [d / kind for d in roots() if _isdir(d / kind)]
    key = ("layers", kind, state())  # (a search takes the directories as first looked at: a stat each otherwise, at every lookup)
    if key not in memo:
        memo[key] = tuple(d / kind for d in roots() if _isdir(d / kind))
    return list(memo[key])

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

def _roots(domain, path):
    return [Path(path)] if path else layers(domain)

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
            current._PRE.pop(str(f), None)
    return out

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

def _index(base, fresh=False):
    """The definitions below `base`, scanned once and again when `fresh` (a miss: a file may have been written since)
    finds one added, removed or changed"""
    key = str(base)
    stamp = _fingerprint(base) if (fresh and not current._FROZEN) or key not in current._INDEX else None
    if stamp is not None and (key not in current._INDEX or current._INDEX[key]["stamp"] != stamp):
        files = _files(base)
        names = {}
        for f in files:
            names.setdefault(f.stem.lower(), []).append(f)
        cut = len(base.as_posix()) + 1 # (the names below `base`; relative_to is slow over hundreds of files)
        below = {f: f.as_posix()[cut:-len(".json")] for f in files}
        current._INDEX[key] = {"stamp": stamp, "files": files, "names": names,
                       "rel": {r.lower(): f for f, r in below.items()},
                       "parts": {f: tuple(r.split("/")) for f, r in below.items()}}
    return current._INDEX[key]

@functools.lru_cache(maxsize=16384)
def _parts(hit, root, base=None):
    """The path of definition file `hit` below its layer `root`, without ".json" (pathlib's relative_to is slow, and a
    load asks for the same files again and again: the scan of `base`, the folder looked in, has it)"""
    idx = _index(base) if base is not None else None
    parts = None if idx is None else idx["parts"].get(hit)
    if parts is None: # (a file the scan did not list: by its path)
        return hit.relative_to(root).with_suffix("").parts
    if root != base: # (below a category's folder: the folders between)
        above = idx.setdefault("above", {})
        if root not in above:
            above[root] = base.relative_to(root).parts
        parts = above[root] + parts
    return parts

def _lookup(domain, ref, ref_l, base, fresh):
    idx = _index(base, fresh)
    hit = idx["rel"].get(ref_l)
    if hit is None and "/" not in ref_l:
        same = idx["names"].get(ref_l, [])
        if len(same) > 1:
            raise ConfigError(_s.is_ambiguous_use_one_of(domain=domain, ref=ref, sorted_f_relative_to=sorted((f.relative_to(base).with_suffix('').as_posix() for f in same))))
        hit = same[0] if same else None
    return hit

def config_cache(on=True, *, disk=False):
    """Take the config as it is, and look at its files no more (off by default: every call checks them, which is slow on
    slow storage). On, a definition is read, resolved and built once and kept for the process: a file changed (or added,
    or removed) outside RPPS is not seen until `config_cache()` is called again, which drops what was kept and reads afresh;
    `config_cache(False)` goes back to checking. What RPPS writes itself (`save`) is seen.

    disk: also keep the config tree as one file in a local cache directory (`cache_dir`), which the next process reads
    instead of walking and reading every definition file: a tree on a network disk or a slow one is read once, ever, not
    at the start of every run. $RPPS_CONFIG_CACHE=1 turns the memory cache on at start, =disk both, =0 neither.

    The memory-only mode (`disk` off) is deprecated: a search looks at the files once now, so it saves little; it goes in
    the release after this one. `disk=True` stays: it is for storage that is slow to read.

    `python -m rpps cache` builds the file ahead, and it is then used without any of these: a process compares it with
    the files' times at its first look (building it again if they changed) and reads no definition after. A change made
    while that process runs is not seen. Returns whether it is on"""
    if on and not disk:
        warnings.warn(_s.config_cache_in_memory_is_not_needed(), DeprecationWarning, stacklevel=2)
    current._AUTO = False # (the program's choice now)
    _drop()
    current._FROZEN, current._DISK = bool(on), bool(on) and bool(disk)
    return current._FROZEN

def frozen():
    """Whether `config_cache` is on"""
    return current._FROZEN

def _drop():
    """What a frozen config kept, forgotten (the files are read again at the next look)"""
    current._SNAPS.clear()
    current._UNBUILT.clear()
    current._PROCESS.clear()
    current._LAYERS.clear()
    for d in (current._EXPANDED, current._HEAD, current._RESOLVED, current._INDEX, current._LS, current._PATHS_USED, current._PRE, current._RAW):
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
    key = None
    if memo is not None:
        key = ("locate", state(), domain, ref, category, str(path) if path else None)
        if (got := memo.get(key)) is not None:
            hit, parts = got
            current._LOCATED[str(_real(str(hit)))] = (domain, parts)
            if (found := current._RECORDING.get()) is not None:
                found.append((domain, parts))
            if (files := current._WATCHING.get()) is not None:
                files.append(hit)
            return got
    ref_l = ref.lower().strip("/")
    for root in _roots(domain, path):
        base = root / category if category and not (category == domain and not _isdir(root / category)) else root
        hit = _lookup(domain, ref, ref_l, base, False)
        if memo is None and (hit is None or not _exists(hit)): # Not there when the folder was scanned, or gone since (a search: taken as first read)
            hit = _lookup(domain, ref, ref_l, base, True)
        if hit is not None:
            parts = _parts(hit, root, base)
            current._LOCATED[str(_real(str(hit)))] = (domain, parts)
            if (found := current._RECORDING.get()) is not None:
                found.append((domain, parts))
            if (files := current._WATCHING.get()) is not None:
                files.append(hit)
            if memo is not None:
                memo[key] = (hit, parts)
            return hit, parts
    return None, None

def find(domain, ref, category=None, path=None):
    """File of the definition `ref` in the first layer that has it, or None (see `locate`)"""
    return locate(domain, ref, category, path)[0]
