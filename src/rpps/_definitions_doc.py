"""The declared keys of definitions (`rpps._config.declare_definition`) as text (`python -m rpps keys fec/block rs`), as
Markdown (the reference page) and as JSON Schemas (`python -m rpps schema fec/block`, an editor's)"""
from . import _config
from ._config import Key
from .errors import ConfigError
from . import _strings
_s = _strings.of(__name__)

COMMON_HELP = ('Every definition also takes "comment", "ref", "tags", "extends", "abstract", "params", "derive", "define", '
               '"variants" and "examples" (the Definitions guide).')
_FILLED = ("param", "expr", "each", "$use") # An object that stands for a value, filled in when the definition loads
_TYPES = {"int": {"type": "integer"}, "float": {"type": "number"}, "str": {"type": "string"},
          "bool": {"enum": [True, False, 0, 1]}, "list": {"type": "array"}, "dict": {"type": "object"}}

def kinds():
    """{(resource, folder): {type: {key: Key}}} of every declared kind; folder: the resource's own, or one of its
    loaders ("fec", "block")"""
    _config.domains() # (each declares its keys beside its loader: the lazy ones are imported too)
    out: dict = {}
    for (domain, base, type_), keys in _config.current.DEFINITION_TYPES.items():
        out.setdefault((domain, base), {})[type_] = keys
    return dict(sorted(out.items()))

def _title(domain, base):
    return domain if base == domain else f"{domain}/{base}"

def _find(resource):
    """The (resource, folder)s a name means: "fec/block" one, "fec" each of the resource's; a resource with a folder of
    its own name ("cpm", beside cpm/precoder) means that one"""
    have = kinds()
    if exact := [k for k in have if _title(*k) == str(resource).strip("/")]:
        return exact
    domain, _, base = str(resource).strip("/").partition("/")
    hits = [k for k in have if k[0] == domain and (not base or k[1] == base)]
    if not hits:
        names = sorted({_title(*k) for k in have})
        raise ConfigError(_s.no_declared_definitions_have(resource=resource, config_suggest_resource=_config.suggest(resource, names), join_names=', '.join(names)))
    return hits

def rows(keys):
    return [(n, k.type + (f" ({', '.join(k.choices)})" if k.choices else ""), "required" if k.required else "", k.help)
            for n, k in keys.items()]

def _type_name(type_):
    return "" if type_ is None else "(any type)" if type_ == "*" else type_

def text(resource, type_=None, width=100):
    """What `rpps keys <resource> [type]` prints"""
    import textwrap
    out = []
    have = kinds()
    for at in _find(resource):
        types = have[at]
        if type_ is not None and type_ not in types:
            if len(_find(resource)) > 1:
                continue
            raise ConfigError(_s.no_type_have(resource=resource, type=type_, config_suggest_type=_config.suggest(type_, [t for t in types if t]), join_sorted_t=', '.join(sorted((t for t in types if t)))))
        for t, keys in types.items():
            if type_ is not None and t != type_:
                continue
            out.append(f"{_title(*at)} {_type_name(t)}".rstrip())
            if keys:
                n, w = max(len(k) for k in keys), max(len(r[1]) for r in rows(keys))
                for name, kind, need, help_ in rows(keys):
                    lead = f"    {name:<{n}}  {kind:<{w}}  "
                    said = " ".join(x for x in (need and "(required)", help_) if x)
                    out += textwrap.wrap(said, max(width, len(lead) + 40), initial_indent=lead,
                                         subsequent_indent=" "*len(lead)) or [lead.rstrip()]
            out.append("")
    if not out:
        raise ConfigError(_s.no_type(resource=resource, type=type_))
    return "\n".join(out + textwrap.wrap(COMMON_HELP, width)) + "\n"

def markdown():
    """The reference page of every resource's keys"""
    cell = lambda s: str(s).replace("|", "\\|").replace("<", "&lt;").replace("[", "\\[")
    out = ["# Definition keys", "",
           "What each kind of definition takes, by resource (and folder) and `type` ([Definitions](../guide/definitions.md)). "
           "A missing required key or a value of the wrong type is an error when it loads; a key nothing reads is warned "
           "about. `python -m rpps keys <resource> [<type>]` prints the same.", "", COMMON_HELP, ""]
    for at, types in kinds().items():
        out += [f"## {_title(*at)}", ""]
        for t, keys in types.items():
            if t is not None:
                out += [f"### {_title(*at)}: {_type_name(t)}", ""]
            if keys:
                out += ["| Key | Type | | |", "|---|---|---|---|"]
                out += [f"| `{n}` | {cell(k)} | {need} | {cell(h)} |" for n, k, need, h in rows(keys)]
                out.append("")
    return "\n".join(out)

# ---- JSON Schemas

def value_schema(key: Key):
    """The schema of a key's value: its types, null, or something filled in at load"""
    if "any" in key.type.split("|"):
        out: dict = {}
    else:
        alts = [dict(_TYPES[t]) for t in key.type.split("|")]
        if key.choices:
            alts = [{"enum": list(key.choices)} if a == {"type": "string"} else a for a in alts]
        alts += [{"type": "null"}, {"type": "object", "anyOf": [{"required": [k]} for k in _FILLED]}]
        if "str" in key.type.split("|") and key.choices:
            alts.append({"type": "string", "pattern": "\\{.+\\}"}) # (a "$with" placeholder)
        out = {"anyOf": alts}
    if key.help:
        out["description"] = key.help
    return out

def schema(resource):
    """The JSON Schema (a dict) of a resource's definition files ("fec/block", "crc", "sequence")"""
    hits = _find(resource)
    if len(hits) > 1:
        raise ConfigError(_s.give_the_folder_too_one_of(resource=resource, join_title_k=', '.join((_title(*k) for k in hits))))
    types = kinds()[hits[0]]
    text_ = {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]}
    common = {"comment": text_, "ref": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}},
              "extends": {"type": "string"}, "abstract": {"type": "boolean"}, "type": {"type": "string"},
              "kind": {"type": "string"}, "params": {"type": "object"}, "derive": {"type": "object"},
              "define": {"type": "object"}, "variants": {"type": "object"}, "examples": {}, "guess": {}}
    top: dict = {"$schema": "http://json-schema.org/draft-07/schema#", "title": f"RPPS {resource}", "type": "object"}
    named = {t: k for t, k in types.items() if t not in (None, "*")}
    every = {name: Key(k.type, k.help, False, k.choices) for keys in types.values() for name, k in keys.items()}
    # Every key any type takes is known (a child that extends another says no type); a type's own rules apply where said
    top["properties"] = {**common, **{n: value_schema(k) for n, k in every.items()}}
    if len(types) > 1:
        for n in every: # (types give one name different values)
            if len({(k[n].type, k[n].choices) for k in types.values() if n in k}) > 1:
                top["properties"][n] = {}
    top["additionalProperties"] = False
    rules = []
    which = "kind" if resource == "pulse" else "type"
    for t, keys in types.items():
        when = {"not": {"anyOf": [{"required": ["extends"]}]}}
        if t in named:
            when = {"required": [which], "properties": {which: {"const": t}}}
            rules.append({"if": when, "then": {"properties": {**{n: {} for n in common},
                          **{n: value_schema(k) for n, k in keys.items()}}, "additionalProperties": False}})
        need = [n for n, k in keys.items() if k.required]
        if need and (t in named or len(types) == 1):
            cond = {**(when if t in named else {}), # (a child, or a parent, may leave them to another file)
                    "not": {"anyOf": [{"required": [k]} for k in ("extends", "variants", "abstract")]}}
            rules.append({"if": cond, "then": {"required": need}})
    if rules:
        top["allOf"] = rules
    return top
