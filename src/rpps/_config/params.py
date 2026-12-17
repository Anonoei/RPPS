"""Parameters and expressions given when a definition is loaded (rpps._config)"""
import ast
import functools
import math as _math
import warnings
from typing import Any

import numpy as _np

from .. import _strings
from ..errors import ConfigError, ConfigWarning
from .common import _copy, suggest
from .definitions import chosen_branches, peek, read, spliced
from .files import find
from .registry import _ensure

_s = _strings.of(__name__)

def declared(obj):
    """{name: default (None: required)} of a definition's "params": {"pci": {"default": 0, "example": 7, "comment": ...}} or {"pci": 0}"""
    out = {}
    for k, v in (obj.get("params") or {}).items():
        out[k] = v.get("default") if isinstance(v, dict) else v
    return out

def examples(obj):
    """Example values for a definition's parameters: each one's "example", else its default (tests and docs load with these)"""
    return {k: (v.get("example", v.get("default")) if isinstance(v, dict) else v) for k, v in (obj.get("params") or {}).items()}

def resolve(obj, params=None, name="definition", strict=True) -> Any:
    """The definition with its parameters filled in

    A definition declares what it takes under "params" and uses them anywhere in its values:
        {"param": "channel"}                                     the value given (or its default)
        {"expr": "((ns//2 + 1)*(2*pci + 1) << 9) + pci"}        integer arithmetic over the parameters
        {"each": "(i*181) % 196", "n": 196}                       a list: the expression for i = 0 .. n-1
        {..., "when": "modulation == '16qam'"}                  in a list: the item only where the expression holds
    ("each" lists and "when" are applied even in a definition without parameters.)
    An expression may use + - * // % ** << >> & | ^ ~, comparisons, `a if c else b`, and/or, number, string and list
    literals, indexing, min / max / abs / len / ceil / floor / round / log2 / popcount (ones of an integer) / gf2mod (a polynomial's remainder over GF(2)) / bitrev (bits reversed): no calls beyond those, no attributes but a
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
        raise ConfigError(_s.unknown_parameter_s_it_takes(name=name, unknown=unknown, sorted_decl_or=sorted(decl) or 'none', near=near))
    values = {k: params.get(k, v) for k, v in decl.items()}
    _from_table(obj, values, name)
    missing = [k for k, v in values.items() if v is None]
    if missing and _uses_params(obj):
        raise ConfigError(_s.parameter_s_needed_e_g_load(name=name, missing=missing, missing_2=missing[0]))
    derive = obj.get("derive") or {}
    if not (decl or derive or _uses_params(obj)):
        return _composed(obj, name)
    typed(obj, values, name)
    values = chosen(obj, values, name)
    for k, e in derive.items():
        if k in decl:
            raise ConfigError(_s.derive_is_a_parameter_s_name(name=name, k=k))
        values[k] = evaluate(e, values, f"{name}: derive {k}")
    out = _subst(obj, values, name)
    if isinstance(out.get("controls"), dict):
        out = {**out, "controls": _conditional(out["controls"], values, name)}
    if decl: # The filled-in definition says what it was given: `declared` of it gives the values used, not the defaults
        out = dict(out)
        out["params"] = {k: ({**v, "default": values[k]} if isinstance(v, dict) else values[k]) for k, v in obj["params"].items()}
    return _composed(out, name)

def _composed(obj, name):
    """A profile's steps that stand for other steps, written out (rpps.profile._compose): `obj` itself with none"""
    steps = obj.get("steps")
    if not isinstance(steps, list) or not any(s.__class__ is dict and ("profile" in s or "framed" in s) for s in steps):
        return obj
    _ensure("profile") # (which registers it)
    return _COMPOSER[0](obj, name)

_COMPOSER = [] # what writes out such steps: rpps.profile's, which this package does not import

def register_composer(fn):
    """fn(definition, name) -> the definition with its "profile" and "framed" steps written out"""
    _COMPOSER[:] = [fn]

def _from_table(obj, values, name):
    """A param with "table": its value picks a row of that table (config/table, one key column), whose columns fill the
    other params that have no value (not given, default null)"""
    for k, spec in (obj.get("params") or {}).items():
        if not isinstance(spec, dict) or "table" not in spec or values.get(k) is None:
            continue
        file = find("table", spec["table"])
        if file is None:
            raise ConfigError(_s.param_no_table(name=name, k=k, spec_table=spec['table']))
        t = peek(file)
        key, columns = t.get("key"), t.get("columns", [])
        key = key[0] if isinstance(key, list) and len(key) == 1 else key
        if key not in columns:
            raise ConfigError(_s.param_table_needs_one_key_column(name=name, k=k, spec_table=spec['table']))
        at = columns.index(key)
        for row in t.get("rows", []):
            if row[at] == values[k]:
                values.update({c: _copy(v) for c, v in zip(columns, row) if c != k and c in values and values[c] is None})
                break

def _column(table, column):
    """The values of `column` of a table (config/table), in row order"""
    if (file := find("table", table)) is None:
        raise ConfigError(_s.column_no_table(table=table))
    t = read(file)
    at = t["columns"].index(column)
    return [row[at] for row in t["rows"]]

def _row(table, key):
    """The values of the row of a table (config/table) whose key column is `key`, the key itself left out"""
    if (file := find("table", table)) is None:
        raise ConfigError(_s.row_no_table(table=table))
    t = read(file)
    at = t["columns"].index(t["key"])
    for r in t["rows"]:
        if r[at] == key:
            return r[:at] + r[at + 1:]
    raise ConfigError(_s.row_table_has_no_row(table=table, v_key=key))

def _choice(choices, value):
    """The key of `choices` (a list, or a dict of bundles) that is `value`: equal, or its text (JSON keys are strings)"""
    for c in choices:
        if c == value or (isinstance(c, str) and not isinstance(value, str) and c == str(value)):
            return c
    raise KeyError(value)
_TYPES = {"int": (int,), "float": (int, float), "str": (str,), "bool": (bool,)}
PARAM_KEYS = ("default", "example", "comment", "type", "min", "max", "choices", "identify", "table", "reach", "from") # what a param may say

def typed(obj, values, name="definition"):
    """Check each param against its "type" (int, float, str, bool), "min" and "max", where it says them: a value of the
    wrong kind is an error when loading, not a failure later in a step"""
    for k, spec in (obj.get("params") or {}).items():
        v = values.get(k)
        if not isinstance(spec, dict):
            continue
        if unknown := [s for s in spec if s not in PARAM_KEYS]:
            warnings.warn(_s.param_not_a_setting_of_a(name=name, k=k, join_map_repr=', '.join(map(repr, unknown)), join_param_keys=', '.join(PARAM_KEYS), join_suggest_s=''.join((suggest(s, PARAM_KEYS) for s in unknown))), ConfigWarning, stacklevel=3)
        if v is None:
            continue
        t = spec.get("type")
        if t is not None:
            if t not in _TYPES:
                raise ConfigError(_s.one_of(what=f"{name}: param {k}: type", choices=sorted(_TYPES), got=t))
            if not isinstance(v, _TYPES[t]) or (t != "bool" and isinstance(v, bool)):
                raise ConfigError(_s.is_not(name=name, k=k, v=v, an_if_t='an' if t == 'int' else 'a', t=t))
        if "min" in spec and v < spec["min"]:
            raise ConfigError(_s.is_below_its_minimum(name=name, k=k, v=v, spec_min=spec['min']))
        if "max" in spec and v > spec["max"]:
            raise ConfigError(_s.is_above_its_maximum(name=name, k=k, v=v, spec_max=spec['max']))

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
            raise ConfigError(_s.is_not_one_of_its_choices(name=name, k=k, values_k=values[k], list_choices=list(choices))) from None
        if isinstance(choices, dict):
            for f, v in (choices[c] or {}).items():
                if f != "comment":
                    out[f"{k}.{f}"] = v
    return out

def _conditional(entries, values, name):
    """A profile's "controls" with the entries whose "when" does not hold left out (a chosen branch's)"""
    return {k: ({a: b for a, b in x.items() if a != "when"} if isinstance(x, dict) else x) for k, x in entries.items()
            if not (isinstance(x, dict) and "when" in x) or evaluate(x["when"], values, name)}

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
                raise ConfigError(_s.is_not_a_parameter_or_a(name=name, v_param=v['param'], sorted_values=sorted(values)))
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
def _gf2mod(x, g):
    """Remainder of the polynomial `x` divided by `g` over GF(2) (bit i is the coefficient of D^i): a block code's parity"""
    x, g = int(x), int(g)
    dg = g.bit_length()
    while x.bit_length() >= dg:
        x ^= g << (x.bit_length() - dg)
    return x
def _bitrev(x, n):
    """The low `n` bits of `x` in reverse order"""
    return int(format(int(x), f"0{int(n)}b")[::-1], 2)
def _prn16(x, key, rounds=1):
    """A 16-bit pseudo-random number: `rounds` times the bits of each byte of `x` reversed, then x = (17 x + key) mod 2^16
    (a channel selection's generator)"""
    x, key = int(x) & 0xFFFF, int(key) & 0xFFFF
    for _ in range(int(rounds)):
        x = (_bitrev(x & 255, 8) | _bitrev(x >> 8, 8) << 8)
        x = (17*x + key) & 0xFFFF
    return x
_FUNCS = {"min": min, "max": max, "abs": abs, "len": len, "ceil": _math.ceil, "floor": _math.floor, "round": round,
          "log2": _math.log2, "popcount": lambda v: bin(v).count("1"),
          "gf2mod": _gf2mod, "bitrev": _bitrev, "prn16": _prn16,
          "arange": lambda n: _np.arange(int(n)), "isin": _np.isin, "choose": _np.where, # (arrays: a resource map's cells)
          "column": lambda name, col: _column(name, col), # (a table's column, in row order)
          "row": lambda name, key: _row(name, key), # (a table's row by its key, the key left out)
          "atleast": lambda values, x: min(v for v in values if v >= x)} # (the least of the values that is not below x)

def evaluate(expr, values, name="expression"):
    """Value of a small integer expression over `values` (see `resolve`): parsed and checked node by node, then compiled
    (never handed to eval() as written)"""
    try:
        fn, used = _compile(str(expr))
    except SyntaxError as e:
        raise ConfigError(_s.can_t_parse(name=name, expr=expr, e_msg=e.msg)) from None
    try:
        r = fn(values)
        if getattr(r, "ndim", None) == 0 and r.dtype.kind == "b": # (a numpy scalar's comparison)
            return bool(r)
        return r
    except _Refused as e:
        raise ConfigError(_s.is_not_allowed_in_a_definition(name=name, expr=expr, e=e)) from None
    except KeyError as e:
        # A name the values don't have, told only when it is reached (`flags and flags & 16` with no flags field)
        k = e.args[0] if e.args else None
        if k in used and k not in values:
            what = "a choice's field" if used[k] else "a parameter"
            raise ConfigError(_s.uses_which_is_not(name=name, expr=expr, k=k, what=what, sorted_values=sorted(values))) from None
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
