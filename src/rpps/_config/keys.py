"""The keys a definition or a step takes, declared and checked (rpps._config)"""
from dataclasses import dataclass
from ..errors import ConfigError
from .. import _work
from ..errors import ConfigWarning
from . import current
from .common import suggest, close
from .registry import _ensure
from .definitions import join_comments
from .params import resolve
from .. import _strings
_s = _strings.of(__name__)

class Keys(dict):
    """A dict that records which keys were asked for (`read`), so the keys nothing used can be reported. Going over it
    (iterating, items(), copying) counts as using every key: whatever took the whole dict decides. `read` can be one set
    shared by several Keys (a sync step and the settings merged into its method)"""
    allowed = None # The keys that may be asked for (a step's declared ones, while the tests build it), None: any

    def __init__(self, *args, read=None, **kw):
        super().__init__(*args, **kw)
        self.read = set() if read is None else read
        self.whole = False

    def _note(self, k):
        if self.allowed is not None and k not in self.allowed:
            raise AssertionError(_s.a_step_builder_reads_the_key(k=k))
        self.read.add(k)

    def __getitem__(self, k):
        self._note(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        self._note(k)
        return super().get(k, default)

    def __contains__(self, k):
        self._note(k)
        return super().__contains__(k)

    def pop(self, k, *default):
        self._note(k)
        return super().pop(k, *default)

    def setdefault(self, k, default=None):
        self._note(k)
        return super().setdefault(k, default)

    def _all(self):
        self.whole = True

    def __iter__(self):
        self._all()
        return super().__iter__()

    def keys(self):
        self._all()
        return super().keys()

    def items(self):
        self._all()
        return super().items()

    def values(self):
        self._all()
        return super().values()

    def copy(self):
        self._all()
        return dict(super().items())

def unused(obj, exempt=()):
    """The keys of a `Keys` nothing read (none when it was gone over whole, or is a plain dict)"""
    if not isinstance(obj, Keys) or obj.whole:
        return []
    return sorted(k for k in dict.keys(obj) if k not in obj.read and k not in exempt)

def warn_unused(obj, where, exempt=(), stacklevel=3, known=()):
    """A ConfigWarning naming the keys of `obj` nothing read. known: the keys it could have said, to suggest from"""
    import warnings
    keys = unused(obj, exempt)
    if keys:
        near = "".join(suggest(k, known) for k in keys if k not in known)
        warnings.warn(_s.not_used_misspelled_or_not_a(where=where, join_repr_k=', '.join((repr(k) for k in keys)), near=near),
                      ConfigWarning, stacklevel=stacklevel)
    return keys
# What a definition carries for the loaders around it, never read by its own loader ("guess": what a blind tool that
# found it measured)
DEFINITION_KEYS = ("base", "comment", "ref", "extends", "abstract", "tags", "params", "derive", "examples", "guess",
                   "variants", "define")

def load_obj(domain, name, obj, params=None, resolved=False):
    """Build a definition already read from JSON (or made in code) with the loader of its "base" (resolved: its
    parameters are filled in already, `resolve_file`)"""
    if not resolved:
        obj = resolve(join_comments(obj, f"{domain}/{name}"), params, f"{domain}/{name}")
    _work.count(f"loads.{domain}")
    _ensure(domain)
    d = current._DOMAINS.get(domain)
    base = str(obj.get("base", "")).lower()
    if d is None or base not in d.loaders:
        raise ConfigError(_s.no_loader_for_base_in_have(domain=domain, obj_get_base=obj.get('base'), name=name, sorted_d_loaders=sorted(d.loaders) if d else []))
    if domain == "profile": # (a profile checks its own keys and its steps': rpps.profile.Profile)
        return d.loaders[base](name, obj)
    obj = Keys(obj)
    kind = dict.get(obj, "type", dict.get(obj, "kind"))
    keys = definition_keys(domain, base, kind if kind is None or isinstance(kind, str) else None)
    if keys is not None:
        validate_keys(obj, keys, f"{domain}/{name}", (*DEFINITION_KEYS, "type", "kind"))
        if current.STRICT:
            obj.allowed = frozenset((*keys, *DEFINITION_KEYS, "type", "kind"))
    try:
        out = d.loaders[base](name, obj)
    except ConfigError:
        raise
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise _bad_definition(f"{domain}/{name}", obj, keys or (), e) from e
    finally:
        obj.allowed = None
    warn_unused(obj, f"{domain}/{name}", DEFINITION_KEYS, known=keys or ())
    return out

class _BadValue(ConfigError, ValueError):
    """A loader's ValueError, of a definition"""

def _bad_definition(where, obj, declared, e):
    """What a loader raised, as the ConfigError that names the definition: a key it takes and the definition lacks, else
    the loader's own words"""
    if isinstance(e, KeyError) and e.args and isinstance(e.args[0], str):
        k = e.args[0]
        if k in declared and not dict.__contains__(obj, k):
            return ConfigError(f"{where}: needs {k!r}")
        return ConfigError(f"{where}: no {k!r}")
    if isinstance(e, ValueError):
        return _BadValue(f"{where}: {e}")
    return ConfigError(f"{where}: {type(e).__name__}: {e}")
TYPES = {"int": "a whole number", "float": "a number", "str": "a string", "bool": "true or false", "list": "a list",
         "dict": "an object", "any": "any value"}

@dataclass(frozen=True)
class Key:
    """A key a step kind or sync method takes. type: of `TYPES`, alternatives joined by "|" ("float|list"); null is
    always accepted (the operator's default). choices: the values it takes, when only some. tune: how the operator works
    at it rather than what the signal is (a gate, a window, iterations), which a step may group under "tune" """
    type: str = "any"
    help: str = ""
    required: bool = False
    choices: tuple = ()
    tune: bool = False

    @classmethod
    def of(cls, v):
        """A Key, or its short form: "<type>[!][{a,b}] help", "!" for a required one ("int! decimation ratio")"""
        if isinstance(v, Key):
            return v
        head, _, text = str(v).partition(" ")
        head, brace, choices = head.partition("{")
        out = cls(head.rstrip("!"), text.strip(), head.endswith("!"), tuple(choices.rstrip("}").split(",")) if brace else ())
        if bad := [t for t in out.type.split("|") if t not in TYPES]:
            raise ValueError(_s.key_no_type_have(v=v, bad=bad[0], sorted_types=sorted(TYPES)))
        return out

    def wrong(self, value):
        """What is wrong with a value ("takes a number, not 'four'"), None when it will do"""
        if value is None:
            return None
        if not any(_is(value, t) for t in self.type.split("|")):
            return f"takes {' or '.join(TYPES[t] for t in self.type.split('|'))}, not {value!r}"
        if self.choices and str(value) not in self.choices:
            return f"is one of {', '.join(self.choices)}, not {value!r}"
        return None

def _is(v, t):
    if getattr(v, "ndim", None) == 0: # (a numpy scalar: a spec made in code)
        v = v.item()
    if t == "any":
        return True
    if t == "bool":
        return isinstance(v, bool) or (isinstance(v, int) and v in (0, 1))
    if t in ("int", "float"):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and (t == "float" or float(v).is_integer())
    if t == "str":
        return isinstance(v, str)
    if t == "dict":
        return isinstance(v, dict)
    return isinstance(v, (list, tuple)) or getattr(v, "ndim", 0) > 0

def declare_definition(domain, keys, type=None, base=None):
    """The keys of a kind of definition: {name: Key or "<type>[!] help"} (see `Key.of`) for `domain`'s definitions of
    `type` (its "type", a pulse's "kind"; None: those that say none; "*": any) in the folder `base` (default: the
    resource's own). Checked when one loads: a missing required key or a value of the wrong type is a ConfigError, and
    an unused key's warning suggests from them"""
    current.DEFINITION_TYPES[(domain, base or domain, type)] = {k: Key.of(v) for k, v in keys.items()}

def definition_keys(domain, base=None, type=None):
    """{key: Key} a definition of that resource, folder and type takes, None when that kind is not declared"""
    base = base or domain
    return current.DEFINITION_TYPES.get((domain, base, type), current.DEFINITION_TYPES.get((domain, base, "*")))

def validate_keys(values, keys, where, common=()):
    """The missing required keys, wrong values and keys it does not take of a definition or step, all in one ConfigError
    (values read without being recorded as used: `Keys`): each wrong value says what the key is for, each key it does not
    take what it may have meant. Keys that are fine alone are not an error: an unused key is a warning, said once it loads.
    common: keys that are not its own, left out of the suggestions"""
    missing = [k for k, key in keys.items() if key.required and not dict.__contains__(values, k)]
    wrong = [f"{k!r} {why}" + (f" ({key.help})" if key.help else "") for k, key in keys.items()
             if dict.__contains__(values, k) and (why := key.wrong(dict.__getitem__(values, k)))]
    if missing:
        near = "".join(f"; is {k!r} meant to be {hit[0]!r}?" for k in dict.keys(values)
                       if k not in keys and k not in common and (hit := close(k, missing)))
        wrong.insert(0, f"needs {', '.join(repr(k) for k in missing)}{near}")
    if wrong:
        other = [k for k in dict.keys(values) if k not in keys and k not in common and k not in missing]
        if other:
            say = lambda k: repr(k) + (f" (did you mean {' or '.join(map(repr, hit))}?)" if (hit := close(k, keys)) else "")
            wrong.append(f"it does not take {', '.join(map(say, other))}; it takes {', '.join(sorted(keys))}")
        raise ConfigError(f"{where}: {'; '.join(wrong)}")
