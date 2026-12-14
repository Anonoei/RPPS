"""A definition put together: inheritance (`extends`), values written once (`$use`), branches (rpps._config)"""
import contextlib
from pathlib import Path
from ..errors import ConfigError
from . import current
from .common import PATH_CONFIG, _copy
from .registry import _ensure, domains
from .reading import _snap_file, _variant, read_raw
from .selection import state
from .files import _real, locate

def read(path):
    """The definition in a file, its "extends" applied (see `expand`). An abstract definition (a parent only children load) is an error"""
    if path is None: # (what `find` gives for a definition no config path has)
        raise ConfigError("a definition that is needed is in none of the config paths (rpps.config_paths); the shipped ones are "
                          "left out by use_shipped(False) or $RPPS_CONFIG_SHIPPED=0")
    obj = expand(path)
    if obj.get("abstract"):
        raise ConfigError(f"{path}: abstract (a parent for other definitions to extend), load one of its children")
    return obj
def table_rows(ref):
    """The "rows" of the table `ref`, a list of what a search tries: empty where no config path has it (the shipped ones
    left out)"""
    path = locate("table", ref)[0]
    return [] if path is None else read(path)["rows"]

_CHOSEN_KEYS = ("branch", "from", "default", "identify", "comment", "when", "branches")

def chosen_branches(obj, where="definition"):
    """`obj` with each branch step that says "from" written out as what it stands for: a param of the branch's name whose
    choices are the branches (rpps.profile.matched picks one by the measurement), and every branch's steps in its place,
    each kept "when" its branch is the one chosen

        {"branch": "psk", "from": "mod", "default": "qpsk",
         "branches": {"qpsk": [...], "8psk": [...]}}

    "default": the branch taken otherwise (the first where not said); "identify": false: a search leaves it there; "when"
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
                    **{k: step[k] for k in ("identify", "comment") if k in step}}
    out = []
    for choice, chain in chains.items():
        for x in _branched(chain, params, where):
            when = [w for w in (f"{name}.branch == '{choice}'", step.get("when"), x.get("when")) if w is not None]
            out.append({**x, "when": " and ".join(f"({w})" for w in when)})
    return out
_NOT_INHERITED = ("comment", "ref", "abstract", "extends", "variants")

def place(path):
    """(domain, parts below the domain without ".json") of a definition file, or (None, None) outside every config layer"""
    path = _real(str(path))
    for root in (*current._EXTRA, PATH_CONFIG):
        try:
            rel = path.relative_to(_real(str(root)))
        except ValueError:
            continue
        if len(rel.parts) > 1:
            return rel.parts[0], rel.with_suffix("").parts[1:]
    return current._LOCATED.get(str(path), (None, None)) # (below a `path` given to `locate`)

def base_of(domain, parts):
    """The loader ("base") of the definition at `parts` below `domain`: the folder it is in says it. The first folder below
    the resource when that is one of its loaders (fec/block, fec/conv, filter/fir, plan/builder), else the resource itself"""
    _ensure(domain)
    d = current._DOMAINS.get(domain)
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
    if "/" in str(ref) and first in current._DOMAINS and first != domain:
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
STEP_KINDS = ("signal", "sync", "wave", "symbol", "code", "link", "branch") # The keys that say what a step is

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
    hit = current._EXPANDED.get(key)
    if hit is not None and _current(hit[0]):
        return _copy(hit[1])
    files = []
    obj = _expand(Path(path), _chain, files)
    if obj.get("base") == "profile": # (after "extends": a child patches the steps as written)
        obj = chosen_branches(obj, str(path))
    current._EXPANDED[key] = ((state(), tuple(files)), obj)
    return _copy(obj)

def _current(seen):
    """Whether what an `expand` was worked out from (the config state, its files' times) still holds"""
    return seen[0] == state() and (current._FROZEN or all(_stamp(f) == t for f, t in seen[1]))

def peek(path):
    """`read(path)` without a copy of its own, for a reader that changes nothing of it (a table looked up a row at a time)"""
    hit = current._EXPANDED.get(str(path))
    if hit is None or not _current(hit[0]) or hit[1].get("abstract"):
        read(path)
        hit = current._EXPANDED[str(path)]
    return hit[1]

def stamp(file):
    """What the definition `read(file)` gives was worked out from: compare it to tell whether an object built from it
    still holds (the config state, each file of its "extends" chain and its time)"""
    peek(file)
    return current._EXPANDED[str(file)][0]

@contextlib.contextmanager
def watching():
    """The definition files looked up within (`locate`, a search's memo hits too), as a list: `seen(files)` of it is a
    token that `unchanged` later compares, to keep something built from them (a profile) past the search that built it.
    A file added since in a layer that would now be found first is not seen"""
    files: list = []
    token = current._WATCHING.set(files)
    try:
        yield files
    finally:
        current._WATCHING.reset(token)

def seen(files):
    """What the definitions in `files` are worked out from now (`stamp` of each): for `unchanged`"""
    return tuple((str(f), stamp(f)) for f in dict.fromkeys(str(f) for f in files))

def unchanged(token):
    """Whether every definition of a `seen` token is as it was (the config state, each file of its chain, their times)"""
    try:
        return all(stamp(f) == s for f, s in token)
    except Exception: # (a file gone, or no longer a definition)
        return False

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
