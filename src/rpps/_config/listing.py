"""What there is: `ls`, tags per file, and what selected paths use (rpps._config)"""
from ..errors import ConfigError
from . import current
from .current import search_memo
from .definitions import STEP_KINDS, _parent, expand
from .disk import _fingerprint, _subdirs
from .files import _files, _real, _roots
from .params import examples, resolve
from .paths import _check_paths, path_name, roots
from .reading import _head
from .registry import EXAMPLE
from .selection import expand_tags, selected_paths, selected_tags, state


def ls(domain, path=None, all=False, blind=False):
    """Definitions of a domain: {"<category>[/<group>]": [names]}, merged across layers (files straight in the domain are under the domain's name).
    all: also the abstract parents (definitions only children load).
    blind: only what the blind tools (identify, survey, solve, the catalog) try: not the definitions tagged "example"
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
           () if current._FROZEN else tuple(_fingerprint(r) for r in roots_))
    hit = current._LS.get(key)
    if hit is not None:
        if mkey is not None:
            memo[mkey] = hit
        return {k: list(v) for k, v in hit.items()}
    out = _ls(domain, roots_, all, blind, used)
    if len(current._LS) > 256:
        current._LS.clear()
    current._LS[key] = out
    if mkey is not None:
        memo[mkey] = out
    return {k: list(v) for k, v in out.items()}

def _ls(domain, roots_, all, blind, used=None):
    out: dict = {}
    seen = set() # (a name a higher layer has decides, as `locate` does)
    sel = expand_tags(selected_tags() or ()) if blind else set()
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
                if EXAMPLE in t or (sel and t and not sel & {*t, *(x for _, ts in map_tags(f) for x in ts)}):  # pyright: ignore[reportUnhashable]
                    continue
            out.setdefault(key, set()).add(f.stem)
    return {k: sorted(v) for k, v in sorted(out.items())}
# Keys whose strings name no definition: prose, and words that say what a thing is ("link": "frame", "type": "rect")
_NOT_REFS = ("comment", "ref", "title", "tags", "examples", "guess", "signal", "sync", "wave", "symbol", "code", "link",
             "branch", "type", "kind", "method", "id", "unit", "base", "extends", "order", "mode", "when", "if",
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
    key = (state(), () if current._FROZEN else tuple(_fingerprint(r) for r in roots()))
    if (hit := current._PATHS_USED.get(key)) is not None:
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
    if len(current._PATHS_USED) > 32:
        current._PATHS_USED.clear()
    current._PATHS_USED[key] = used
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
