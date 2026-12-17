"""A JSON Schema of profile files, from the step registry: completion, hover help and misspelt keys in an editor
(`python -m rpps schema -o profile.schema.json`)"""
from .._definitions_doc import value_schema
from . import steps as _steps
from .steps import _core

_FILLED = ("param", "expr", "each", "$use") # An object that stands for a value, filled in when the definition loads
_ANY = ("id", "comment", "when", "per_channel", "message", "$use", "$with", "method")

# A setting's name in plain words, where its key alone doesn't say it (else the key, "_" as spaces)
TITLES = {"Fs": "Sample rate", "alpha": "Smoothing", "args": "Definition's parameters", "atten_db": "Stopband attenuation [dB]",
          "bits": "Length in bits", "bw": "Loop bandwidth", "cf": "Center frequency", "cfo": "Remove frequency offset",
          "conv": "Convolutional code", "cp": "Cyclic prefix", "cpm": "CPM modulation", "cps": "Cyclic prefixes",
          "fc": "Block's frequency [Hz]", "fmax": "Largest offset", "gap_s": "Gap between bursts [s]", "h": "Modulation index",
          "hysteresis_db": "Hysteresis [dB]", "ident": "Cell wanted", "iters": "Passes", "ki": "Integral gain",
          "kp": "Loop gain", "max_s": "Longest [s]", "min_s": "Shortest [s]", "mu": "Step size", "n_cp": "Prefix samples",
          "n_fft": "FFT size", "ns": "Samples used a symbol", "pad_to": "Pad to a multiple of",
          "pfa": "False alarm rate", "r": "Pole radius", "ramp_s": "Power ramp [s]", "rep": "Representation",
          "scs": "Subcarrier spacing [Hz]", "snr": "Assumed SNR [dB]", "sps": "Samples a symbol", "tau": "Time constant [s]",
          "ted": "Timing detector", "threshold_db": "Threshold [dB]", "tol": "Timing tolerance [s]", "tx": "Transmit hypothesis",
          "window_samples": "Window samples", "zc": "Zadoff-Chu set"}

def title(key):
    """A step setting's name in plain words (the schema's "title")"""
    return TITLES.get(key) or key.replace("_", " ").capitalize()

def _kind(category, kind):
    """What a step of this kind may hold, applied where the step says it"""
    keys = _core.step_keys(category, kind)
    then = {}
    if keys is not None:
        props = {category: {}, **{k: {} for k in _ANY}, **{k: {"title": title(k), **value_schema(v), **({"x-tune": True} if v.tune else {})} for k, v in keys.items()}}
        if tuning := {k: {"title": title(k), **value_schema(v)} for k, v in keys.items() if v.tune}:
            props["tune"] = {"type": "object", "description": "settings of how the step works, not of what the signal is",
                             "properties": tuning, "additionalProperties": False}
        if category == "sync" and (methods := _core.METHODS.get(kind)):
            props["method"] = _method(methods)
        then = {"properties": props, "additionalProperties": False}
    rule = {"if": {"required": [category], "properties": {category: {"const": kind}}}, "then": then}
    required = [k for k, v in (keys or {}).items() if v.required
                and not (k == "map" and (category, kind) in _core.MAPPED)] # (that one may be the profile's "defaults".map)
    if required and not (category == "sync" and kind in _core.MERGED): # (those may come from the profile's "defaults")
        rule = {"allOf": [rule, {"if": {"required": [category], "properties": {category: {"const": kind}},
                                        "not": {"required": ["$use"]}},
                                 "then": {"required": required}}]}
    return rule

def _method(methods):
    """A sync kind's `method`: one of those it has, each with the first line of what it does (an editor lists them and
    flags a misspelt one); or a value filled in when the profile loads"""
    names = sorted(methods)
    said = [" ".join(((methods[m].__doc__ or "").strip().split("\n\n")[0]).split()) for m in names]
    return {"title": "Method", "description": "how the step does it: " + ", ".join(names),
            "anyOf": [{"enum": names, "enumDescriptions": said},
                      {"type": "object", "anyOf": [{"required": [k]} for k in _FILLED]},
                      {"type": "string", "pattern": "\\{.+\\}"}]}

_TEXT = {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]}
_OBJ = {"type": "object"}
# A profile's top-level keys: (JSON Schema, what it is and where that is documented). `rpps keys profile` prints them
KEYS = {
    "steps": ({"anyOf": [{"$ref": "#/$defs/chain"}, {"type": "object"}]},
              "the receive chain, in order (rpps.profile; `rpps steps`); a child's changes by step id"),
    "params": (_OBJ, "what the profile takes: defaults, types, \"choices\" (guide Definitions, Variants)"),
    "derive": (_OBJ, "values worked out from the params (rpps._config.resolve)"),
    "define": (_OBJ, "values written once, put in by {\"$use\": name, \"$with\": {...}} (guide Definitions)"),
    "extends": ({"type": "string"}, "the profile this one changes (guide Definitions, Parents and children)"),
    "abstract": ({"type": "boolean"}, "only to be extended"),
    "defaults": (_OBJ, "sync methods and loop settings by step kind, and `map`: the resource map of the steps that name none (rpps.profile)"),
    "controls": ({"anyOf": [_OBJ, {"type": "null"}]}, "headers and frames that drive other steps (rpps.profile.control)"),
    "detect": ({}, "params found on the first samples, again when lost (rpps.profile.detect)"),
    "requires": (_OBJ, "baud, Fs, bw, min_samples, input, fm, from_cf, band, channels (rpps.profile.catalogue)"),
    "link": (_OBJ, "what the link is by design: access, role, topology, adaptation, duplex, hopping (config/link.json; `rpps ls --links`) and pairs, the profiles of the other direction"),
    "capture": (_OBJ, "each message kind as a packet of a link type (rpps.link.capture)"),
    "parallel": ({}, "the step the parallel region starts at (rpps.profile.parallel)"),
    "identify": ({"type": "boolean"}, "false: identify does not try it"),
    "loopback": ({"anyOf": [_OBJ, {"type": "null"}]}, "what `rpps check --loopback` sends (rpps.profile.check)"),
    "idle": ({"anyOf": [_OBJ, {"type": "null"}]},
             "what a transmitter that never stops feeds its chain with no data: unit, payload, zeros or random (warm, tail, frame, fields, at), or the framing's flags (`fill`: \"flag\", `at` the frame step), or `branches`: one feed per branch (rpps.profile.idle)"),
    "batch": ({"type": "integer", "minimum": 1}, "frames a receiver that only gives messages may read at once (rx(batch=): the same messages, less work)"),
    "receive_only": ({"anyOf": [{"type": "string"}, {"type": "null"},
                                {"type": "object", "anyOf": [{"required": [k]} for k in _FILLED]}]},
                     "why it has no transmit side: `tx()` refuses, saying so (a child that transmits sets it null)"),
    "variants": (_OBJ, "param sets to try (rpps.profile.variants)"),
    "examples": ({}, "example captures or uses"),
    "guess": ({}, "values not confirmed against the standard"),
    "comment": (_TEXT, "what it is"),
    "ref": ({"type": "string"}, "the standard and its clauses"),
    "tags": ({"type": "array", "items": {"type": "string"}}, "names to select definitions by (guide Definitions, Tags)"),
}

def keys_text(width=100):
    """What `rpps keys profile` prints"""
    import textwrap
    out = ["profile (a profile's top-level keys; `rpps steps` for a step's, rpps.profile for what they do together)"]
    for k, (_, said) in KEYS.items():
        out += textwrap.wrap(said, width, initial_indent=f"  {k:10s} ", subsequent_indent=" "*13)
    return "\n".join(out) + "\n"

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
                  **{k: {} for k in ("order", "frame", "take", "select", "tx", "unit", "known", "points", "transmit_only", "counters", "id",
                                         "comment", "when", "$use", "$with",
                                         "from", "default", "identify")}}}
    step["not"] = {"required": ["branch"]}
    step["anyOf"] = [*({"required": [c]} for c in kinds), {"required": ["$use"]}]
    top = {k: {**made, "description": said} for k, (made, said) in KEYS.items()}
    return {"$schema": "http://json-schema.org/draft-07/schema#", "title": "RPPS profile", "type": "object",
            "properties": top, "additionalProperties": False,
            "$defs": {"filled": {"type": "object", "anyOf": [{"required": [k]} for k in _FILLED]},
                      "step": step, "branch": branch, "chain": chain}}
