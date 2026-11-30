"""A JSON Schema of profile files, from the step registry: completion, hover help and misspelt keys in an editor
(`python -m rpps schema -o profile.schema.json`)"""
from . import steps as _steps
from .steps import _core

_FILLED = ("param", "expr", "each", "$use") # An object that stands for a value, filled in when the definition loads
_TYPES = {"int": {"type": "integer"}, "float": {"type": "number"}, "str": {"type": "string"},
          "bool": {"enum": [True, False, 0, 1]}, "list": {"type": "array"}, "dict": {"type": "object"}}
_ANY = ("id", "comment", "when", "per_channel", "message", "$use", "$with", "method")

def _value(key):
    """The schema of a key's value: its types, null, or something filled in at load"""
    if "any" in key.type.split("|"):
        out = {}
    else:
        alts = [dict(_TYPES[t]) for t in key.type.split("|")]
        if key.choices:
            alts = [{"enum": list(key.choices)} if a == {"type": "string"} else a for a in alts]
        alts += [{"type": "null"}, {"$ref": "#/$defs/filled"}]
        if "str" in key.type.split("|") and key.choices:
            alts.append({"type": "string", "pattern": "\\{.+\\}"}) # (a "$with" placeholder)
        out = {"anyOf": alts}
    if key.help:
        out["description"] = key.help
    return out

def _kind(category, kind):
    """What a step of this kind may hold, applied where the step says it"""
    keys = _core.step_keys(category, kind)
    then = {}
    if keys is not None:
        props = {category: {}, **{k: {} for k in _ANY}, **{k: _value(v) for k, v in keys.items()}}
        then = {"properties": props, "additionalProperties": False}
    rule = {"if": {"required": [category], "properties": {category: {"const": kind}}}, "then": then}
    required = [k for k, v in (keys or {}).items() if v.required]
    if required and not (category == "sync" and kind in _core.MERGED): # (those may come from the profile's "defaults")
        rule = {"allOf": [rule, {"if": {"required": [category], "properties": {category: {"const": kind}},
                                        "not": {"required": ["$use"]}},
                                 "then": {"required": required}}]}
    return rule

def schema():
    """The JSON Schema (a dict) of a profile definition, with the step kinds registered now"""
    kinds = _steps.kinds()
    step = {"type": "object",
            "properties": {c: {"enum": k, "description": f"a {c} step's kind"} for c, k in kinds.items()},
            "anyOf": [*({"required": [c]} for c in (*kinds, "branch")), {"required": ["$use"]}],
            "allOf": [_kind(c, k) for c, ks in kinds.items() for k in ks]}
    chain = {"type": "array", "items": {"anyOf": [{"$ref": "#/$defs/step"}, {"$ref": "#/$defs/branch"}]}}
    branch = {"type": "object", "required": ["branch", "branches"], "additionalProperties": False,
              "properties": {"branch": {"type": "string"}, "branches": {"type": "object", "additionalProperties": {
                  "anyOf": [{"$ref": "#/$defs/chain"}, {"$ref": "#/$defs/filled"}]}},
                  **{k: {} for k in ("order", "frame", "take", "select", "tx", "id", "comment", "when", "$use", "$with")}}}
    step["not"] = {"required": ["branch"]}
    step["anyOf"] = [*({"required": [c]} for c in kinds), {"required": ["$use"]}]
    text = {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]}
    obj = {"type": "object"}
    top = {"comment": text, "ref": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}},
           "extends": {"type": "string"}, "abstract": {"type": "boolean"}, "params": obj, "derive": obj, "define": obj,
           "defaults": obj, "controls": {"anyOf": [obj, {"type": "null"}]}, "requires": obj, "capture": obj, "detect": {},
           "parallel": {}, "loopback": obj, "variants": obj, "examples": {}, "guess": {},
           "steps": {"anyOf": [{"$ref": "#/$defs/chain"}, {"type": "object", "description":
                     "a child's changes to its parent's steps, by step id: {\"<id>\": {...} or null, \"+end\": [...]}"}]}}
    return {"$schema": "http://json-schema.org/draft-07/schema#", "title": "RPPS profile", "type": "object",
            "properties": top, "additionalProperties": False,
            "$defs": {"filled": {"type": "object", "anyOf": [{"required": [k]} for k in _FILLED]},
                      "step": step, "branch": branch, "chain": chain}}
