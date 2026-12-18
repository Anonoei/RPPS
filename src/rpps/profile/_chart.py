"""What a definition does and needs, as a flow chart: rp.profile.chart, `python -m rpps graph` (rpps.profile)

    c = rp.profile.chart("gsm/downlink")          # a profile; any definition by its path: "fec/block/rs/204_188"
    print(c)                                      # a tree: needs, steps, branches, controls, the definitions used
    c.mermaid()                                   # a Mermaid flowchart (renders in Markdown viewers)
    c.html()                                      # one self-contained page
    c.data                                        # the same as plain dicts and lists (JSON)

It is made by building the definition, so it shows what these parameters load: steps, their operators, every
definition each one reads (and the definitions those read), where branches take their frames from and which header
drives which step. A parameter without a default takes its example. Parents ("extends"), the definitions extending
this one and the ones naming it are listed too.
"""
import gc
import json
import re
import types

import numpy as np

from .. import _config, _strings
from ..errors import ConfigError
from . import settings
from ._chart_render import graph, html, mermaid, text

_s = _strings.of(__name__)

class Chart:
    """A definition charted (see module). data: {"ref", "file", "comment", "standard", "tags", "link", "parents", "children",
    "named_by", "params", "requires", "steps", "left_out", "controls", "kinds", "capture", "detect", "uses",
    "definitions"}, and a profile's "parallel" and "memory" (bytes of the arrays its receiving steps hold as built). A step also says its operator, what it takes and gives, and its spec; keys a definition has nothing for are empty"""
    def __init__(self, data):
        self.data = data

    def text(self, width=110):
        return text(self.data, width)

    def mermaid(self):
        return mermaid(self.data)

    def html(self):
        return html(self.data)

    def graph(self):
        """The flow chart as data, laid out: {"width", "height", "parts", "steps"} (rpps.profile._chart_render.graph)"""
        return graph(self.data)

    def json(self):
        return json.dumps(self.data, indent=1, default=str)

    def __str__(self):
        return self.text()

    def __repr__(self):
        return f"<Chart {self.data['ref']}>"

def split_ref(ref):
    """(domain, name) of a reference: "<resource>/<name>", or a profile's name alone"""
    ref = str(ref).strip("/")
    domain, _, rest = ref.partition("/")
    if domain in _config.domains() and rest and _config.find(domain, rest) is not None:
        return domain, rest
    if _config.find("profile", ref) is not None:
        return "profile", ref
    raise FileNotFoundError(_s.no_definition_a_profile_s_name(ref=ref, config_domains=_config.domains()))

def chart(ref, **params):
    """The Chart of a definition: a profile by name ("dvbs2/normal"), any other by its path ("crc/crc32_ieee").
    params: values of its "params" """
    import rpps  # noqa: F401 (every domain registered)
    domain, name = split_ref(ref)
    file = _config.find(domain, name)
    obj = _config.expand(file)
    full = _ref(domain, name)
    declared = obj.get("params") or {}
    unknown = sorted(set(params) - set(declared))
    if unknown:
        raise ConfigError(_s.no_params_it_takes(full=full, unknown=unknown, sorted_declared_or=sorted(declared) or 'none'))
    values = {k: v for k, v in {**_config.examples(obj), **params}.items() if v is not None}
    data = {"ref": full, "file": file_name(file), "comment": obj.get("comment", ""), "standard": obj.get("ref", ""),
            "tags": list(obj.get("tags") or []), "link": _config.check_link(obj.get("link"), "link"), "abstract": bool(obj.get("abstract")),
            "parents": parents(file), "children": _children(domain, file), "named_by": _named_by(domain, name, full),
            "params": [_param(k, v, values) for k, v in declared.items()],
            "requires": {}, "steps": [], "left_out": [], "controls": [], "kinds": {}, "capture": {}, "detect": {},
            "uses": [], "definitions": {}}
    definitions = data["definitions"]
    if data["abstract"]:
        return Chart(data)
    if domain == "profile":
        _profile(data, name, obj, values)
    else:
        with _config.recording() as found:
            try:
                _config.load(domain, name, params=values)
            except Exception as e:
                data["error"] = f"{type(e).__name__}: {e}"
        data["uses"] = _others(found, full)
        for u in data["uses"]:
            _follow(u, definitions, settings.chart.DEPTH)
    return Chart(data)

def _ref(domain, name):
    file, parts = _config.locate(domain, name)
    return "/".join((domain, *parts)) if parts else f"{domain}/{name}"

def file_name(file):
    """A definition's file as it is said: a shipped one below config/, another as its path"""
    f = str(file)
    for root in _config.roots():
        if f.startswith(str(root)):
            return "config" + f[len(str(root)):].replace("\\", "/") if root == _config.PATH_CONFIG else f
    return f

def first_sentence(comment, most=160):
    """A comment's first sentence"""
    s = re.split(r"(?<=[a-z0-9)\]])[.:;] ", " ".join(str(comment or "").split()), maxsplit=1)[0].rstrip(".")
    return s if len(s) <= most else s[:most - 3].rsplit(" ", 1)[0] + "..."

def parents(file):
    """The files a definition extends, nearest first, as references"""
    out, seen = [], set()
    while file is not None and str(file) not in seen:
        seen.add(str(file))
        ref = _config._head(file).get("extends")
        if ref is None:
            break
        file = _config._parent(file, ref)
        out.append(_of(file))
    return out

def _of(file):
    """The reference of a definition file"""
    for root in _config.roots():
        try:
            return file.relative_to(root).with_suffix("").as_posix()
        except ValueError:
            pass
    return str(file)

def _files(domain):
    seen, out = set(), []
    for root in _config.layers(domain):
        for f in _config._files(root):
            key = f.relative_to(root).as_posix()
            if key not in seen:
                seen.add(key)
                out.append(f)
    return out

def _children(domain, file):
    out = []
    for f in _files(domain):
        ref = _config._head(f).get("extends")
        if ref is not None and _config._parent(f, ref).resolve() == file.resolve():
            out.append(_of(f))
    return sorted(out)

def _named_by(domain, name, full, most=40):
    """Definitions whose files write this one's name as a value (by its path below the resource or the category)"""
    parts = full.split("/")[1:]
    names = {name.lower(), "/".join(parts).lower(), full.lower()}
    if len(parts) > 1 and domain != "profile":
        names.add("/".join(parts[1:]).lower())
    pattern = re.compile("|".join(re.escape(f'"{n}"') for n in sorted(names)), re.IGNORECASE)
    out = []
    for root in _config.roots():
        for f in sorted(root.rglob("*.json")):
            if f.name != "tags.json" and pattern.search(f.read_text()):
                ref = _of(f)
                if ref != full:
                    out.append(ref)
    return out[:most] + ([f"... and {len(out) - most} more"] if len(out) > most else [])

def _param(k, spec, values):
    spec = spec if isinstance(spec, dict) else {"default": spec}
    out = {"name": k, "default": spec.get("default"), "value": values.get(k, spec.get("default")),
           "comment": spec.get("comment", "")}
    for key in ("type", "min", "max", "table"):
        if key in spec:
            out[key] = spec[key]
    if "choices" in spec:
        out["choices"] = list(spec["choices"])
    return out

def _others(found, own=None):
    return [r for r in dict.fromkeys("/".join((d, *p)) for d, p in found) if r != own]

def _follow(ref, definitions, depth):
    """definitions[ref] = what `ref` is and the definitions it reads, and theirs"""
    if ref in definitions:
        return
    domain, _, name = ref.partition("/")
    file = _config.find(domain, name)
    if file is None:
        return
    raw = _config.expand(file)
    entry = definitions[ref] = {"comment": raw.get("comment", ""), "about": first_sentence(raw.get("comment")),
                                "standard": raw.get("ref", ""), "file": file_name(file), "uses": []}
    if depth <= 0 or domain == "table":
        return
    with _config.recording() as found:
        try:
            _config.load(domain, name, example=True)
        except Exception:
            pass # (one that needs parameters only its user knows: what it read until then)
    entry["uses"] = _others(found, ref)
    for u in entry["uses"]:
        _follow(u, definitions, depth - 1)

# ---- profiles

def _profile(data, name, obj, values):
    from . import steps as _steps
    from .catalogue import info
    from .profile import load
    try:
        p = load(name, **values)
        data["requires"] = {k: v for k, v in info(name, **values).requires.items() if v not in (None, {}, "")}
    except Exception as e:
        data["error"] = f"{type(e).__name__}: {e}"
        return
    ctx = _steps.context(p.params, p.obj.get("defaults", {}), p._sync)
    used, counted = [], {}
    data["memory"] = 0 # (arrays the receiving steps hold as built; what a step makes at first use is not in it)
    def build(specs, rep):
        out, early = [], {}
        for i, s in enumerate(specs):
            if s.get("symbol") == "carriers":
                early[i] = _recorded(_steps, s, None, ctx)
        for i, spec in enumerate(specs):
            if "branch" in spec:
                out.append(_branch(spec, rep, build))
                break
            st, found = early.get(i) or _recorded(_steps, spec, rep, ctx)
            takes, rep = rep, st.gives
            used.extend(found)
            node = _node(st, found, takes, rep)
            node["bytes"] = _held([op for _, op in st.rx], counted)
            data["memory"] += node["bytes"]
            out.append(node)
        return out
    data["steps"] = build(list(p.obj["steps"]), p.steps[0].takes if p.steps else None)
    data["uses"] = list(dict.fromkeys(used))
    for u in data["uses"]:
        _follow(u, data["definitions"], settings.chart.DEPTH)
    _describe(data["steps"], data["definitions"])
    data["left_out"] = _left_out(obj.get("steps"), values, obj)
    data["controls"] = _controls(p, data["definitions"])
    data["kinds"] = p.kinds()
    data["capture"] = {k: v.get("linktype") if isinstance(v, dict) else "" for k, v in (p.obj.get("capture") or {}).items()}
    if p.detect is not None:
        d = p.obj["detect"]
        data["detect"] = {"found": p.detect.params, "accept": dict(d.get("accept", {})),
                          "learned": sorted({k for r in p.detect.learn for k in r["params"]})}
    data["parallel"] = p.obj.get("parallel") or ""

def _recorded(_steps, spec, rep, ctx):
    from ..base.types import Rep
    with _config.recording() as found:
        st = _steps.build(spec, Rep.SYMBOLS if rep is None else rep, ctx)
    return st, _others(found)

def _held(roots, seen):
    """Bytes of the numpy arrays reachable from `roots` that `seen` ({id: object}, added to) has not counted. The objects
    are kept there: a freed one's id would be given to another, which would then go uncounted"""
    total, stack = 0, list(roots)
    while stack:
        x = stack.pop()
        if isinstance(x, np.ndarray):
            while isinstance(x.base, np.ndarray):
                x = x.base
            if id(x) not in seen:
                seen[id(x)] = x
                total += x.nbytes
                if x.dtype == object:
                    stack.extend(x.ravel().tolist())
            continue
        if id(x) in seen or isinstance(x, (type, types.ModuleType, types.FunctionType, str, bytes)):
            continue
        seen[id(x)] = x
        stack.extend(gc.get_referents(x))
    return total

def _node(st, found, takes, gives):
    obj = st.obj if st.obj is not None else next((op for _, op in st.tx), None)
    doc = (type(obj).__doc__ or "") if obj is not None else ""
    shown = {k: v for k, v in dict.items(st.spec)
                if k not in (st.category, "id", "comment", "args", "message", "name", "method") and _short(v)}
    return {"category": st.category, "kind": st.kind, "id": st.id, "method": st.spec.get("method", ""),
            "does": first_sentence(doc.strip().split("\n\n")[0], 120), "uses": list(found), "settings": shown,
            "operator": type(obj).__name__ if obj is not None else "", "about": " ".join(doc.strip().split("\n\n")[0].split()),
            "takes": getattr(takes, "name", ""), "gives": getattr(gives, "name", ""),
            "spec": {k: v for k, v in dict.items(st.spec) if k != "comment"}, "comment": str(st.spec.get("comment", "")),
            "receive": bool(st.rx), "transmit": bool(st.tx),
            "message": (st.spec.get("message") or {}).get("kind", "")}

def _describe(steps, definitions):
    """A step whose operator says nothing of its own (a code, a link definition's) is what its definition says"""
    for s in steps:
        for b in s.get("branches", ()):
            _describe(b["steps"], definitions)
        if not s.get("does") and s.get("uses"):
            s["does"] = definitions.get(s["uses"][0], {}).get("about", "")

def _short(v):
    return isinstance(v, (int, float, bool, str)) and len(str(v)) <= 40

def _branch(spec, rep, build):
    order = list(spec.get("order", spec["branches"]))
    take, select = dict(spec.get("take") or {}), dict(spec.get("select") or {})
    branches = []
    for b in order:
        branches.append({"name": b, "take": _take(take.get(b)), "select": _select(select.get(b)),
                         "items": take.get(b), "when": _rules(select.get(b)),
                         "steps": build(list(spec["branches"][b]), rep)})
    _hang(branches)
    return {"category": "branch", "kind": str(spec["branch"]), "id": str(spec.get("id", spec["branch"])),
            "frame": spec.get("frame"), "branches": branches, "uses": [], "settings": {}}

def _ids(steps):
    for s in steps:
        if s["category"] == "branch":
            for b in s["branches"]:
                yield from _ids(b["steps"])
        else:
            yield s["id"]

def _hang(branches):
    """What each branch is under, and when it runs: "under" is the name of the branch whose steps its select reads (p25's
    tsbk under nid, which reads the duid; "" for one that hangs from the split itself), "if" its select in words, a step
    of the branch above left unnamed"""
    owner: dict = {}
    for b in branches:
        for i in _ids(b["steps"]):
            owner.setdefault(i, b["name"])
    under: dict = {}
    for b in branches:
        read = (owner.get(r["step"]) for rule in b["when"] for r in rule)
        up = next((n for n in read if n is not None and n != b["name"]), None)
        at = up
        while at is not None and at != b["name"]:
            at = under.get(at)
        if up is not None and at is None: # (of two that read each other, neither is under the other)
            under[b["name"]] = up
    for b in branches:
        b["under"] = under.get(b["name"], "")
        b["if"] = " or ".join(" and ".join(r["when"] if b["under"] and owner.get(r["step"]) == b["under"] else
                                           f"{r['step']}: {r['when']}" for r in rule) for rule in b["when"])

def _take(t):
    if t is None:
        return ""
    if isinstance(t, dict) and "step" in t:
        return f"items {t['step']} signals"
    ranges = t.get("ranges") if isinstance(t, dict) else t
    spans = ", ".join(f"{_value(a)}:{'end' if b is None else _value(b)}" for a, b in ranges
                      ) if all(isinstance(r, list) and len(r) == 2 for r in ranges) else json.dumps(ranges)
    return f"items {spans}" + (f" in groups of {t['unit']}" if isinstance(t, dict) and "unit" in t else "")

def _value(v):
    return v.get("calc", v) if isinstance(v, dict) else v

def _rules(s):
    """A branch's select as data: [[{"step", "when"}, ...], ...], any of the outer list with all of an inner one"""
    def chain(r):
        while r:
            yield {"step": str(r["step"]), "when": str(r["when"])}
            r = r.get("and")
    return [] if s is None else [list(chain(r)) for r in (s if isinstance(s, list) else [s])]

def _select(s):
    if s is None:
        return ""
    rules = s if isinstance(s, list) else [s]
    def one(r):
        out = f"{r['step']}: {r['when']}"
        if "and" in r:
            out += " and " + one(r["and"])
        return out
    return " or ".join(one(r) for r in rules)

def _left_out(specs, values, obj):
    """Steps of the definition these parameters leave out ("when"), and why"""
    out = []
    try:
        names = {**_config.declared(obj), **values}
        _config._from_table(obj, names, "chart")
        names = _config.chosen(obj, names, "chart")
        for k, e in (obj.get("derive") or {}).items():
            names[k] = _config.evaluate(e, names, "chart")
    except (ConfigError, TypeError):
        return out
    def walk(items):
        for s in items or []:
            if not isinstance(s, dict):
                continue
            if "when" in s:
                try:
                    keep = _config.evaluate(s["when"], names, "chart")
                except ConfigError:
                    keep = True
                if not keep:
                    cat = next((k for k in s if k in ("signal", "sync", "wave", "symbol", "code", "link")), "step")
                    out.append({"step": f"{cat} {s.get(cat, '')}".strip(), "id": s.get("id", s.get(cat, "")), "when": s["when"]})
                    continue
            for chain in (s.get("branches") or {}).values():
                walk(chain)
    walk(specs)
    return out

def _controls(p, definitions):
    """Which step's fields drive which parameter, from what"""
    out = []
    for header, e in p.controls.items():
        drives = [(sid, q, src) for sid, ps in e.drive.items() for q, src in ps.items()]
        drives += [("(the steps after it)", q, src) for q, src in e.params.items()]
        for sid, q, src in drives:
            if isinstance(src, str):
                how = f"{src}" if e.table is None or src not in e.table.columns else f"table {e.table.name} [{src}]"
            elif isinstance(src, dict) and "calc" in src:
                how = src["calc"]
            else:
                how = json.dumps(src)
            loads = []
            if q == "name" and e.table is not None and isinstance(src, str) and src in e.table.columns:
                loads = sorted({str(r[src]) for r in e.table.rows.values() if r[src] is not None})
            out.append({"from": header, "to": sid, "param": q, "value": how, "may_load": loads})
        if e.table is not None:
            ref = f"table/{e.table.name}"
            _follow(ref, definitions, 0)
    return out
