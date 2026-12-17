"""Definitions loaded into objects (rpps._config)"""
import json
from pathlib import Path
from typing import Any

from .. import _strings
from ..errors import ConfigError
from . import current
from .common import _copy, hint
from .current import search_memo
from .definitions import _current, read, stamp, watching
from .disk import _isdir, _subdirs
from .files import _files, find
from .keys import load_obj
from .listing import file_tags, ls, map_tags
from .params import examples, resolve
from .paths import roots
from .reading import _head
from .registry import _ensure, domains
from .selection import expand_tags, state, tags

_s = _strings.of(__name__)

def tagged(tag=None, all=False):
    """Definitions carrying `tag`: {resource: [refs below it]}. A tag can be an umbrella (`"wifi"`: tags.json says which tags
    are `in` it): everything under it counts. Several tags, a list or comma separated: any of them. No tag:
    {tag: {resource: [refs]}} for every tag in use (each as the definitions name it).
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
    wanted = [t.strip().lower() for t in (tag.split(",") if isinstance(tag, str) else tag) if t.strip()]
    unknown = [t for t in wanted if t not in found and t not in tags()]
    if unknown:
        raise ConfigError(_s.no_tag_have(unknown=unknown[0], sorted_tags=sorted(tags())))
    out: dict = {}
    for t in sorted(expand_tags(wanted)):
        for res, refs in found.get(t, {}).items():
            lst = out.setdefault(res, [])
            lst.extend(r for r in refs if r not in lst)
    return {res: sorted(refs) if len(wanted) > 1 or len(expand_tags(wanted)) > 1 else refs for res, refs in out.items()}
_RESOLVED_KEPT = 256

def resolve_file(file, params=None, name="definition", strict=True) -> Any:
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
    obj = read(file) if (hit := current._RESOLVED.get(key)) is None or not _current(hit[0]) else None
    if obj is None:
        if memo is not None:
            memo[("resolved", state(), *key)] = hit[1]
        return _copy(hit[1])
    with watching() as used: # (a profile's steps may be another file's: kept until that changes too)
        out = resolve(obj, params, name, strict)
    if not any(isinstance(v, dict) and "table" in v for v in (obj.get("params") or {}).values()):
        if len(current._RESOLVED) >= _RESOLVED_KEPT:
            current._RESOLVED.clear()
        at, chain = current._EXPANDED[str(file)][0]
        if _composes(obj):
            chain = (*chain, *(f for u in dict.fromkeys(map(str, used)) for f in stamp(u)[1]))
        current._RESOLVED[key] = ((at, chain), out)
        if memo is not None:
            memo[("resolved", state(), *key)] = out
    return _copy(out)

def _composes(obj):
    steps = obj.get("steps")
    return isinstance(steps, list) and any(s.__class__ is dict and "profile" in s for s in steps)

def load_given(domain, kind, ref, params):
    """What a loader of one kind of definition takes as `ref`: a `kind` (given back), a definition as a dict (loaded as the
    domain's own, its name "inline"), or a definition's name (see `load`)"""
    if isinstance(ref, kind):
        return ref
    if isinstance(ref, dict):
        return load_obj(domain, "inline", {"base": domain, **ref}, params or None)
    return load(domain, ref, params=params)

def load(domain, name, category=None, path=None, params=None, example=False):
    """Load `name` of a domain: find the file, then hand its object to the loader of its "base" category.
    params: values for the definition's parameters (see `resolve`). example: fill the others with their examples"""
    file = find(domain, name, category, path)
    if file is None:
        have = ls(domain, path)
        if category and category != domain: # (references below the category, as `name` is)
            have = {k.partition("/")[2] or domain: v for k, v in have.items() if k.partition("/")[0] == category}
        raise FileNotFoundError(_s.loading_not_found(domain=domain, name=name, hint_domain_name=hint(domain, name, have)))
    if example:
        params = {**examples(read(file)), **(params or {})}
    return load_obj(domain, name, resolve_file(file, params, f"{domain}/{name}"), None, resolved=True)

def load_ref(ref, **params):
    """Any definition by its path below config/: `rp.load("fec/block/rs/204_188")`, `rp.load("crc/crc32_mpeg2")`,
    `rp.load("profile/ieee802154/2450", sps=8)`. The first part is the resource (`rp.domains()` lists them), the rest the
    reference within it (a bare name works when it is unique). params: values for the definition's "params" """
    domain, _, rest = str(ref).strip("/").partition("/")
    _ensure(domain)
    if domain not in current._DOMAINS:
        raise ConfigError(_s.loading_no_resource_have(ref=ref, domain=domain, domains=domains()))
    if not rest:
        raise ConfigError(_s.name_a_definition_below_have(ref=ref, domain=domain, ls_domain=ls(domain)))
    return load(domain, rest, params=params)
