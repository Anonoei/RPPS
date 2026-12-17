"""What links are by design: the fields of a profile's or a system's "link", and what has which (rpps._config)

    "link": {"access": "mf-tdma", "role": "return", "topology": "star", "adaptation": "per-burst", "duplex": "fdd",
             "hopping": "none", "pairs": ["dvbrcs2/forward"]}

The fields and their values are config/link.json's (a user directory's own link.json adds to them). A field is a value or
a list of them; "pairs" lists the profiles of the other direction. A profile inherits its parent's per field ("extends"),
and a system has its profile's, with its own "link" over it.
"""
from pathlib import Path

from .. import _strings
from ..errors import ConfigError
from . import current
from .current import search_memo
from .definitions import read
from .disk import _isdir, _isfile, _subdirs
from .files import _files, find
from .paths import PATH_CONFIG, roots
from .reading import _head, read_raw
from .selection import state

_s = _strings.of(__name__)

PAIRS = "pairs"
DOMAINS = ("profile", "system")

def links():
    """{field: {"comment", "values": {value: {"comment", "in", ...}}}} of every config layer's link.json (user layers
    add values and win). The shipped one is read even with `use_shipped(False)`: it names values, it holds no definitions"""
    memo = search_memo()
    key = ("links", state())
    if memo is not None and key in memo:
        return memo[key]
    out: dict = {}
    for root in (PATH_CONFIG, *reversed(current._EXTRA)):
        f = Path(root) / "link.json"
        if _isfile(f):
            for field, spec in read_raw(f).get("fields", {}).items():
                had = out.get(field, {})
                out[field] = {**had, **spec, "values": {**had.get("values", {}), **spec.get("values", {})}}
    if memo is not None:
        memo[key] = out
    return out

def _list(v):
    return list(v) if isinstance(v, (list, tuple)) else [v]

def check_link(link, where):
    """`link` as {field: [values]}. ConfigError: a field or a value link.json doesn't have, or "pairs" that are no names"""
    if link is None:
        return {}
    if not isinstance(link, dict):
        raise ConfigError(_s.link_is_not(where=where, link=link))
    known, out = links(), {}
    for field, v in link.items():
        if v is None or field == "comment":
            continue
        vs = _list(v)
        if field == PAIRS:
            if not vs or not all(isinstance(x, str) for x in vs):
                raise ConfigError(_s.link_pairs_is_a_list_of(where=where, v=v))
        elif field not in known:
            raise ConfigError(_s.link_has_no_field_has(where=where, field=field, join_known_pairs=', '.join([*known, PAIRS])))
        elif not vs or (bad := [x for x in vs if not isinstance(x, str) or x not in known[field]["values"]]):
            raise ConfigError(_s.link_is_one_or_more_of(where=where, field=field, join_known_field=', '.join(known[field]['values']), v=v))
        out[field] = vs
    return out

def link_of(domain, name):
    """The link of a profile or a system, {field: [values]}, its parents' and (a system) its profile's included; {} for
    one that says none"""
    file = find(domain, name)
    if file is None:
        raise ConfigError(_s.not_found(domain=domain, name=name))
    return _file_link(domain, file, f"{domain}/{name}")

def _file_link(domain, file, where):
    obj = read(file)
    out = check_link(obj.get("link"), where)
    if domain == "system" and isinstance(obj.get("profile"), str):
        profile = find("profile", obj["profile"])
        if profile is not None:
            out = {**check_link(read(profile).get("link"), f"profile/{obj['profile']}"), **out}
    return out

def link_properties(link, field, prop):
    """What `prop` is for each value of `link`'s `field` that says it, a set: link.json's properties, which code goes by
    in a value's place (link_properties(link_of("profile", "dect/rfp"), "duplex", "other") -> {"same-channel"})"""
    values = links().get(field, {}).get("values", {})
    return {p for v in link.get(field, ()) if (p := values.get(v, {}).get(prop)) is not None}

def _within(field, value, known):
    """`value` and every value it is in, as far up as it goes"""
    out, stack = set(), [value]
    while stack:
        v = stack.pop()
        if v not in out:
            out.add(v)
            stack.extend(known[field]["values"].get(v, {}).get("in", ()))
    return out

def linked(query=None, all=False, **fields):
    """The profiles and systems whose link matches: {"profile": [names], "system": [names]}

        rp.linked(access="tdma", role="return")        # every field given must match; access=tdma finds mf-tdma too
        rp.linked(access=["scpc", "tdm"])              # a list: any of them

    No field: {field: {value: {"profile": [...], "system": [...]}}}, each value as the definitions say it.
    query: the fields as a dict. all: abstract parents too"""
    wanted = {k: _list(v) for k, v in {**(query or {}), **fields}.items()}
    known = links()
    for field, vs in wanted.items():
        if field == PAIRS:
            continue
        if field not in known:
            raise ConfigError(_s.no_link_field_have(field=field, join_known_pairs=', '.join([*known, PAIRS])))
        if bad := [v for v in vs if v not in known[field]["values"]]:
            raise ConfigError(_s.no_link_have(field=field, bad=bad[0], join_known_field=', '.join(known[field]['values'])))
    found: dict = {}
    seen = set()
    for root in roots():
        for d in _subdirs(Path(root)) if _isdir(Path(root)) else ():
            if d.name not in DOMAINS:
                continue
            for f in _files(d):
                ref = f.relative_to(d).with_suffix("").as_posix()
                if (d.name, ref) in seen: # (a name a higher layer has decides)
                    continue
                seen.add((d.name, ref))
                if not all and _head(f).get("abstract"):
                    continue
                found.setdefault(d.name, {})[ref] = _file_link(d.name, f, f"{d.name}/{ref}")
    if not wanted:
        out: dict = {}
        for domain, refs in found.items():
            for ref, link in refs.items():
                for field, vs in link.items():
                    if field != PAIRS:
                        for v in vs:
                            out.setdefault(field, {}).setdefault(v, {}).setdefault(domain, []).append(ref)
        return {f: {v: {k: sorted(r) for k, r in d.items()} for v, d in vals.items()} for f, vals in out.items()}
    def matches(link):
        for field, vs in wanted.items():
            has = link.get(field, [])
            if field != PAIRS:
                has = set().union(set(), *(_within(field, x, known) for x in has))
            if not set(vs) & set(has):
                return False
        return True
    out = {domain: sorted(r for r, link in refs.items() if matches(link)) for domain, refs in found.items()}
    return {k: v for k, v in sorted(out.items()) if v}
