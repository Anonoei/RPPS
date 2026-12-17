"""The registry of step kinds and sync methods, and building one step (rpps.profile.steps)"""
from dataclasses import dataclass, field, replace
from operator import attrgetter

from ... import _config
from ... import _work
from ..._config import Key
from ...base.types import Rep
from ...errors import ConfigError
from ...sequence.word import word_literal
from ... import _strings
_s = _strings.of(__name__)

STAGE, DECODE, ENCODE = "+", "/", "*" # How an operator is applied: data + op, data / op, data * op

@dataclass
class Step:
    """One built step. rx / tx: [(how, operator)] in the order they run; takes / gives: receive-side representations

    id: what controls call it. controls: {parameter: "live" | "restart"} it can take from a header. rebuild(params): the
    step built again with those parameters (how a restart is done); "args.k" sets one key of the spec's "args"
    loads: the spec key holding the load arguments of the definition the step loads ("args", a constellation's "params";
    "": it loads none): a control sets one as "<loads>.<key>". source(spec): that definition's file, None when unknown"""
    category: str
    kind: str
    rx: list
    tx: list
    takes: Rep
    gives: Rep
    spec: dict = field(default_factory=dict)
    obj: object = None # The main operator, for other steps to refer to (the carriers a pilot equalizer follows)
    id: str = ""
    controls: dict = field(default_factory=dict)
    rebuild: object = None
    loads: str = ""
    source: object = None
    tx_branches: dict = field(default_factory=dict) # A branch step's branches only the transmitter runs ("transmit_only")

    def is_load_arg(self, p):
        """Whether parameter p is a load argument of the step's definition ("args.k")"""
        return bool(self.loads) and p.startswith(self.loads + ".") and len(p) > len(self.loads) + 1

    def takes_change(self, p):
        """How a header's change of parameter p is taken: "live", "restart", or None (it can't be)"""
        return "restart" if self.is_load_arg(p) else self.controls.get(p)

    def __repr__(self):
        return f"<Step {self.id}={self.category}:{self.kind} {self.takes}->{self.gives}>"

def _need(spec, key, where):
    if key not in spec:
        raise ConfigError(_s.core_needs(where=where, v_key=key))
    return spec[key]

# ---- the keys a step takes (rpps._config.Key)

# The keys that are tuning, in every step that takes them: how the operator works, not what the signal is
TUNING = frozenset("""gate blend iters blind_iters bw loop_bw misses group gpu min_symbols max_symbols delta grid
    window_s window_symbols window_samples window_periods window_words window_bits
    acquire_s acquire_symbols acquire_periods acquire_words acquire_samples
    hold_symbols hold_samples hold_windows history_samples history_symbols history_runs track_samples
    slack margin evidence settle quiet percentile tol oversample smooth snr neighbors match minimum ridge damping
    alpha mu interp decay hysteresis_db shifts factor kp ki maxlog""".split())

KEYS = {}         # (category, kind) -> {key: Key}; a kind not here is not checked
METHOD_KEYS = {}  # (sync kind, method) -> {key: Key}
MERGED = set()    # Sync kinds whose settings are merged from defaults and load-time overrides (`_sync_method`)
COMMON = ("id", "comment", "per_channel", "message") # What any step may say, read around its builder

def declare(category, kind, keys, method=None):
    """The keys of a step kind, or of a method of a sync kind: {name: Key or "<type>[!] help"} (see `Key.of`). Checked
    when a profile loads: a missing required key or a value of the wrong type is a ConfigError"""
    table, at = (KEYS, (category, kind)) if method is None else (METHOD_KEYS, (kind, method))
    table[at] = {k: replace(Key.of(v), tune=k in TUNING) for k, v in keys.items()}

def step_keys(category, kind, method=None):
    """{key: Key} a step takes, None when the kind is not declared. method: a sync kind's, whose keys are added; None
    for a kind with methods gives every method's keys together (none of them required)"""
    own = KEYS.get((category, kind))
    methods_ = {m: k for (s, m), k in METHOD_KEYS.items() if category == "sync" and s == kind}
    if method is not None:
        return None if method not in methods_ and own is None else {**(own or {}), **methods_.get(method, {})}
    if not methods_:
        return own
    out = dict(own or {})
    mine = set(out)
    for keys in methods_.values():
        for k, v in keys.items():
            have = out.get(k)
            if have is None:
                out[k] = Key(v.type, v.help, False, v.choices, v.tune)
            elif k not in mine and have.type != v.type: # (methods that take a key as other types: all of them are allowed)
                joined = "any" if "any" in (have.type + "|" + v.type).split("|") else "|".join(dict.fromkeys((have.type + "|" + v.type).split("|")))
                out[k] = Key(joined, have.help, False, have.choices, have.tune)
    return out

def _allowed(keys):
    return frozenset((*keys, *COMMON, *REGISTRY, "method"))

# ---- the registry: what each category's kinds build, and the methods of the sync kinds that have them

REGISTRY = {c: {} for c in ("signal", "sync", "wave", "symbol", "code", "link")}
METHODS = {} # sync kind -> {method: builder(m, rep, ctx) -> operator}
LOADS = {} # (category, kind) -> (the spec key of its load arguments, source(spec) -> the definition's file or None)

def register_step(category, kind, loads=None, source=None, keys=None):
    """Register a builder for `{"<category>": "<kind>", ...}`: builder(kind, spec, rep, ctx) -> (rx, tx, gives), where rx and
    tx are [(how, operator)] (how: STAGE, DECODE or ENCODE) and gives the representation it gives on receive

        @rp.profile.steps.register_step("signal", "gain")
        def gain(kind, spec, rep, ctx):
            return [(STAGE, MyGain(spec["k"]))], [], rep

    loads: the spec key whose entries the builder passes to what it loads ("args"): a profile's controls may then set them
    ("args.k"), which builds the step again. source(spec): the definition's file, to check such a key against its params
    keys: the keys the step takes ({"k": "float! the gain"}: `declare`), checked when a profile loads
    """
    if category not in REGISTRY:
        raise ValueError(_s.no_step_category_have(category=category, sorted_registry=sorted(REGISTRY)))
    def deco(builder):
        if kind in REGISTRY[category]:
            raise ValueError(_s.step_is_registered_already(category=category, kind=kind))
        REGISTRY[category][kind] = builder
        if loads:
            LOADS[(category, kind)] = (loads, source)
        if keys is not None:
            declare(category, kind, keys)
        return builder
    return deco

def register_sync_method(kind, method, keys=None):
    """Register a method of a sync kind ("timing", "carrier", "equalize"): builder(m, rep, ctx) -> the stage, where m is the
    step merged with the profile's defaults and the load-time overrides (rpps.sync). keys: what it takes (`declare`)"""
    def deco(builder):
        table = METHODS.setdefault(kind, {})
        if method in table:
            raise ValueError(_s.method_is_registered_already(kind=kind, method=method))
        table[method] = builder
        if keys is not None:
            declare("sync", kind, keys, method)
        return builder
    return deco

def kinds():
    """{category: [kinds]} that can be built"""
    return {c: sorted(k) for c, k in REGISTRY.items()}

def methods(kind):
    """The registered methods of a sync kind"""
    return sorted(METHODS.get(kind, {}))

def context(params=None, defaults=None, overrides=None):
    """What building a step reads: the profile's parameters, its sync defaults, the load-time overrides, and the objects
    steps built so far (a pilot equalizer finds its carriers there)"""
    return {"params": params or {}, "defaults": defaults or {}, "overrides": overrides or {}, "objects": {}}

def _by_method(kind):
    """A sync kind built by its method: one stage (rx only, same representation unless the method says), or a Pipe that
    detects bits on receive and makes the symbols on transmit"""
    def builder(_, spec, rep, ctx):
        m = _sync_method(kind, spec, ctx)
        method = m.get("method")
        table = METHODS.get(kind, {})
        if method not in table:
            raise ConfigError(_s.no_method_have(kind=kind, method=method, config_suggest_method=_config.suggest(method, table), join_sorted_table=', '.join(sorted(table))))
        st = table[method](m, rep, ctx)
        if st is None: # (the method needs nothing here: "none")
            return [], [], rep
        if isinstance(st, tuple): # (a method with a transmit side of its own gives the whole step)
            return st
        from ...base import Stage
        if not isinstance(st, Stage): # A transform (equalize mlse: probes detected to bits, framed transmitting)
            return [(DECODE, st)], [(ENCODE, table[method](m, rep, ctx))], Rep.CHANNEL
        return [(STAGE, st)], [], st.GIVES or (Rep.SYMBOLS if kind == "timing" else rep)
    return builder

def _one(make):
    """A receive-only step of one stage made by make(spec, ctx)"""
    def builder(kind, spec, rep, ctx):
        return [(STAGE, make(spec, ctx))], [], rep
    builder.__doc__ = make.__doc__
    return builder

BUILT_FROM = {} # (sync kind, method) or (category, kind) -> (class path, keys, rename, fixed) of those that are one class

def _construct(cls, keys, m, rename, fixed):
    """`cls` (its path below rpps) with what the step gives of `keys`, each the argument of that name unless `rename`
    says another; `fixed` stands where the step gives none, the class's own defaults for the rest (null too)"""
    import rpps
    args = {**fixed, **{rename.get(k, k): v for k in keys if (v := m.get(k)) is not None}}
    return attrgetter(cls)(rpps)(**args)

def sync_class(kind, method, cls, doc, keys, rename=None, profile_sps=False, **fixed):
    """Register a sync method that is one class of rpps, its keys the class's arguments (`_construct`). profile_sps:
    a step that gives no `sps` takes the profile's"""
    def builder(m, rep, ctx):
        more = {"sps": ctx["params"].get("sps")} if profile_sps and m.get("sps") is None else {}
        return _construct(cls, keys, m, rename or {}, {**fixed, **more})
    BUILT_FROM[(kind, method)] = (cls, tuple(keys), rename or {}, fixed)
    builder.__doc__ = doc
    register_sync_method(kind, method, keys)(builder)

def step_class(category, kind, cls, doc, keys, rename=None, **fixed):
    """Register a receive-only step that is one class of rpps, its keys the class's arguments (`_construct`)"""
    def builder(_, spec, rep, ctx):
        return [(STAGE, _construct(cls, keys, spec, rename or {}, fixed))], [], rep
    BUILT_FROM[(category, kind)] = (cls, tuple(keys), rename or {}, fixed)
    builder.__doc__ = doc
    register_step(category, kind, keys=keys)(builder)

def _class(path, base, cat):
    """The class a "class" step names by module path ("rpps.signal.DCBlock", "mypkg.dsp.Gain"): a subclass of `base`
    whose CATEGORY, when it says one, is the step's"""
    import importlib
    from ...base.types import Category
    mod, _, name = str(path).rpartition(".")
    try:
        cls = getattr(importlib.import_module(mod), name) if mod else None
    except (ImportError, AttributeError):
        cls = None
    if not (isinstance(cls, type) and issubclass(cls, base)):
        raise ConfigError(_s.class_step_is_not_a_class(cat=cat, path=path, base_name=base.__name__, rpps_signal_dcblock='rpps.signal.DCBlock' if base.__name__ == 'Stage' else 'mypkg.link.MyFrame'))
    own = cls.CATEGORY
    if own is not None and own != Category[cat.upper()]:
        raise ConfigError(_s.class_step_does_not_name_it(cat=cat, path=path, own=own, str_own_lower=str(own).lower()))
    return cls

_GIVES = {"symbol": Rep.CHANNEL, "code": Rep.DATA, "link": Rep.PACKETS} # What a transform of each category gives on receive

def _class_step(kind, spec, rep, ctx):
    """Your own operator, by its class's module path, in the category it does: {"<category>": "class", "class": "mypkg.X",
    "args": {...}}. signal and sync: a Stage, receive only. wave: a Stage on receive, "tx_class" (and "tx_args") the one
    on transmit. symbol, code, link: a Pipe, decoding on receive and encoding on transmit (one of each, from "args")"""
    from ...base import Stage, Pipe
    cat = next(k for k in ("signal", "sync", "wave", "symbol", "code", "link") if spec.get(k) == "class")
    path, args = _need(spec, "class", f"{cat} class"), spec.get("args", {})
    if cat in ("signal", "sync", "wave"):
        st = _class(path, Stage, cat)(**args)
        tx = []
        if cat == "wave" and spec.get("tx_class"):
            tx = [(STAGE, _class(spec["tx_class"], Stage, cat)(**spec.get("tx_args", args)))]
        return [(STAGE, st)], tx, st.GIVES or rep
    cls = _class(path, Pipe, cat)
    if issubclass(cls, Stage): # (a Stage is a Pipe too, but processes rather than encodes and decodes)
        raise ConfigError(_s.class_step_is_a_stage_not(cat=cat, path=path))
    rx = cls(**args)
    return [(DECODE, rx)], [(ENCODE, cls(**args))], rx.DECODE_GIVES or _GIVES[cat]

for _cat in ("signal", "sync", "wave", "symbol", "code", "link"):
    register_step(_cat, "class", loads="args")(_class_step)

def _sync_method(kind, spec, ctx):
    """The method for a sync step: the step's own, else the load-time override, else the profile's defaults, else ours.
    What its builder reads is recorded on the step's own read set and under ctx["method_reads"][kind], so settings
    nothing took (a misspelling, a key another method takes) are reported (rpps._config.Keys)"""
    read = spec.read if isinstance(spec, _config.Keys) else None
    chosen = _config.Keys(read=read)
    for src in (_SYNC_DEFAULTS.get(kind, {}), ctx["defaults"].get(kind, {}), ctx["overrides"].get(kind, {})):
        dict.update(chosen, dict(dict.items(src)))
    dict.update(chosen, {k: v for k, v in dict.items(spec) if k != "sync"})
    method = dict.get(chosen, "method")
    keys = step_keys("sync", kind, method if method in METHODS.get(kind, {}) else None)
    if keys is not None and (method in METHODS.get(kind, {}) or kind not in METHODS):
        if not ctx.get("cache"): # (a header's changes are the operators' to check)
            _config.validate_keys(chosen, keys, f"sync {kind}" + (f" {method}" if kind in METHODS else ""), (*COMMON, *REGISTRY, "method"))
        if _config.current.STRICT and (kind not in METHODS or (kind, method) in METHOD_KEYS):
            chosen.allowed = _allowed(keys)
    ctx.setdefault("method_reads", {}).setdefault(kind, []).append(chosen.read)
    return chosen

_SYNC_DEFAULTS = {
    "timing": {"method": "oerder_meyr"}, # first class: block estimation tracked across windows (rpps.sync)
    "carrier": {"method": "mpower"},     # first class likewise
    "find_period": {"method": "align"},
    "puncture_phase": {"method": "reencode"},
    "agc": {"method": "agc"},
    "squelch": {"method": "power"},
    "find_word": {"method": "word"},
    "equalize": {"method": "ls"},        # first class: block least squares per window
    "ofdm": {"method": "cp"},            # symbol timing; "pilots" and "frame" from a resource map
}

def word_name(m):
    """The definition a step's `word` names, None where the word is given inline (or not at all)"""
    v = m.get("word")
    return v if isinstance(v, str) and word_literal(v) is None else None

def _word(m, where):
    """(word, bits, order) a step's `word` gives (+ `order`): "0x..." or "0b...", as long as its digits say (or `bits`); a
    word definition's name; or a whole number, with `bits`"""
    if name := word_name(m):
        from ... import sequence
        w = sequence.load(name, **(m.get("args") or {}))
        if not hasattr(w, "bits") or not hasattr(w, "value"):
            raise ConfigError(_s.is_not_a_word(where=where, name=name))
        return w.bits, None, "msb"
    w = _need(m, "word", where)
    if (n := word_literal(w)) is not None:
        return w, m.get("bits", n), m.get("order", "msb")
    if "bits" not in m:
        raise ConfigError(_s.the_word_needs_bits_its_length(where=where, w=w))
    return w, m["bits"], m.get("order", "msb")

def _given(spec, keys, **convert):
    """The operator's arguments the step gives (the operator's defaults stand for the rest); convert: {key: function}"""
    out = {}
    for k in keys:
        key, _, arg = k.partition(":") # ("window_s:window": the step's key, the argument it is)
        if key in spec:
            out[arg or key] = spec[key]
    out.update({k: f(spec[k]) for k, f in convert.items() if k in spec})
    return out

def _complex(v):
    return complex(v[0], v[1]) if isinstance(v, (list, tuple)) else complex(v)

def tuned(spec):
    """A step with the settings under its "tune" put beside the others, which is how it is built. One given beside them
    too stands (a child's change of it)"""
    if "tune" not in dict.keys(spec):
        return spec
    inside = spec["tune"]
    cat = next((k for k in dict.keys(spec) if k in REGISTRY), None)
    if cat is None:
        return spec
    kind = dict.get(spec, cat)
    if not isinstance(inside, dict):
        raise ConfigError(_s.tune_is_the_step_s_tuning(cat=cat, kind=kind, inside=inside))
    keys = step_keys(cat, kind) if kind in REGISTRY[cat] else None
    for k in dict.keys(inside) if keys is not None else ():
        if k not in keys or not keys[k].tune:
            have = sorted(n for n, v in keys.items() if v.tune)
            raise ConfigError(_s.not_a_tuning_setting_those_are(cat=cat, kind=kind, k=k, suggestion=_config.suggest(k, have), have=', '.join(have)) if have else _s.not_a_tuning_setting_it_has_none(cat=cat, kind=kind, k=k, suggestion=_config.suggest(k, have)))
    out = {**dict(dict.items(inside)), **{k: v for k, v in dict.items(spec) if k != "tune"}}
    return _config.Keys(out, read=spec.read) if isinstance(spec, _config.Keys) else out

# The steps that take the profile's resource map where they name none (`defaults.map`), by their methods (None: the kind
# has none): those that cannot do without one, and those that take "n_fft" instead where they give that. A step a map
# would change (sync preamble) names its own
MAPPED = {("symbol", "carriers"): None, ("symbol", "frame_order"): None,
          ("sync", "ports"): None, ("sync", "equalize"): frozenset(("pilots",)),
          ("sync", "ofdm"): frozenset(("cp", "pilots", "frame", "preamble", "word")), ("wave", "ofdm"): None}

def mapped(spec, defaults, overrides=None):
    """`spec` with the profile's `defaults.map` ("<name>", or {"name", "args"}) as its "map" and "args", where the step is
    one that takes it and names none; otherwise `spec` itself"""
    given = defaults.get("map") if defaults else None
    keys = dict.keys(spec)
    if not given or "map" in keys or "args" in keys or "n_fft" in keys:
        return spec
    cat = next((k for k in keys if k in REGISTRY), None)
    kind = dict.get(spec, cat) if cat else None
    if not isinstance(kind, str) or (cat, kind) not in MAPPED:
        return spec
    methods = MAPPED[cat, kind]
    if methods is not None:
        method = dict.get(spec, "method")
        for src in ((overrides or {}).get(kind, {}), defaults.get(kind, {}), _SYNC_DEFAULTS.get(kind, {})):
            method = method or src.get("method")
        if method not in methods:
            return spec
    named = {"map": given["name"], **({"args": given["args"]} if "args" in given else {})} if isinstance(given, dict) \
        else {"map": given}
    out = {**dict(dict.items(spec)), **named}
    return _config.Keys(out, read=spec.read) if isinstance(spec, _config.Keys) else out

def timing_for(spec, after, ctx):
    """`spec`, the step before `after`, as it is built: a timing step gives a fractionally spaced equalizer behind it
    (its "sps") that many samples a symbol, where its method can and it doesn't say ("out") itself"""
    if dict.get(spec, "sync") != "timing" or "out" in dict.keys(spec) or dict.get(after, "sync") != "equalize":
        return spec
    sps = dict.get(after, "sps")
    if not isinstance(sps, int) or sps < 2:
        return spec
    method = dict.get(spec, "method")
    for src in (ctx["overrides"].get("timing", {}), ctx["defaults"].get("timing", {}), _SYNC_DEFAULTS["timing"]):
        method = method or src.get("method")
    keys = step_keys("sync", "timing", method) if method in METHODS.get("timing", {}) else None
    if not keys or "out" not in keys:
        return spec
    out = {**dict(dict.items(spec)), "out": sps}
    return _config.Keys(out, read=spec.read) if isinstance(spec, _config.Keys) else out

def code_kind(step):
    """What a definition's code step is: "block", "conv" or "words" for a `code fec` by where its name is found ("fec"
    where the name is not said yet), else its kind; None for a step of another category"""
    kind = step.get("code")
    if kind != "fec" or not isinstance(step.get("name"), str):
        return kind
    from ...code.coding import fec_folder
    try:
        return fec_folder(step["name"])
    except (FileNotFoundError, ConfigError):
        return kind

# Step kinds that had another name until 0.12, for what to say to a definition that still has one (not read as aliases)
RENAMED_KINDS = {
    "sync": {"frame": "find_word", "delimit": "find_word", "align": "find_period", "search": "find_pattern",
             "follow": "track_code", "puncture": "puncture_phase", "pilots": "equalize", "runs": "timing", "skip": "code take"},
    "code": {"marker": "insert", "surround": "insert", "place": "insert", "drop": "take", "block": "fec", "conv": "fec",
             "words": "fec"},
    "symbol": {"marker": "code insert", "take": "code take", "interleave": "code interleave", "scramble": "code scramble",
               "puncture": "code take", "turn": "code scramble", "rotate": "code scramble", "port_carriers": "carriers"},
    "signal": {"decimate": "resample"},
    "link": {"frame": "framing", "delimited": "split"},
}

def build(spec, rep, ctx):
    """Build one step that receives `rep`. ctx: params, defaults, overrides and objects built so far (see `context`)"""
    spec = mapped(tuned(spec), ctx.get("defaults"), ctx.get("overrides"))
    ctx["known"] = ctx.pop("known_next", rep) # (what it receives, None where a chain's input may be bits or symbols)
    cats = [k for k in dict.keys(spec) if k in REGISTRY] # (the keys as written: not every key read, see rpps._config.Keys)
    if len(cats) != 1:
        near = "".join(_config.suggest(k, REGISTRY) for k in dict.keys(spec)) if not cats else ""
        raise ConfigError(_s.a_profile_step_names_one_category(sorted_registry=sorted(REGISTRY), dict_dict_items=dict(dict.items(spec)), near=near))
    cat = cats[0]
    kind = spec[cat]
    _work.count("step_builds")
    if kind not in REGISTRY[cat]:
        new = RENAMED_KINDS.get(cat, {}).get(kind) if isinstance(kind, str) else None
        if new is not None:
            raise ConfigError(_s.step_kind_was_renamed(cat=cat, kind=kind, new=new if " " in new else f"{cat} {new}"))
        raise ConfigError(_s.step_no_kind_have(cat=cat, kind=kind, config_suggest_kind=_config.suggest(kind, REGISTRY[cat]), join_sorted_registry=', '.join(sorted(REGISTRY[cat]))))
    keys, given = KEYS.get((cat, kind)), spec
    if keys is not None and not (cat == "sync" and kind in MERGED): # (those are checked merged: `_sync_method`)
        if not ctx.get("cache"):
            _config.validate_keys(spec, keys, f"{cat} {kind}", (*COMMON, *REGISTRY, "method"))
        if _config.current.STRICT:
            given = spec if isinstance(spec, _config.Keys) else _config.Keys(spec)
            given.allowed = _allowed(keys)
    try:
        rx, tx, gives = REGISTRY[cat][kind](kind, given, rep, ctx)
    finally:
        if isinstance(given, _config.Keys):
            given.allowed = None
    obj = next((op for _, op in rx), None)
    if spec.get("per_channel"): # Single-channel operators, one on each channel of the block (receive antennas, ports)
        from ...base.rpps import PerChannel
        rx, tx = [(how, PerChannel(op)) for how, op in rx], [(how, PerChannel(op)) for how, op in tx]
    controls = {}
    for _, op in rx + tx:
        controls.update(op.CONTROLS)
    st = Step(cat, kind, rx, tx, rep, gives, spec, obj, str(spec.get("id", kind)), controls)
    st.loads, st.source = LOADS.get((cat, kind), ("", None))
    built = {}
    def rebuild(params):
        """The step again with parameters set over its spec (loads cached: a header restarts often). One built for the same
        parameters before is given again: operators hold no stream's state (the stream does), and a restart that comes back
        to what it had (a slot's number, a frame's size) costs nothing"""
        key = repr(sorted(params.items(), key=lambda kv: kv[0]))
        got = built.get(key)
        if got is None:
            if len(built) >= 512:
                built.clear()
            got = built[key] = build(_nested(spec, params), rep, {**ctx, "cache": True})
        return got
    st.rebuild = rebuild
    return st

def _nested(spec, params):
    """A step's spec with parameters set over it; "args.k" sets key k of the dict at "args" """
    out = {**spec}
    for k, v in params.items():
        head, dot, key = k.partition(".")
        if dot:
            out[head] = {**(out.get(head) or {}), key: v}
        else:
            out[k] = v
    return out

# ---- declaring many kinds at once, and the keys many of them share (each module declares its own beside its builders)

def declare_steps(category, **kinds):
    """declare() for several kinds of a category"""
    for kind, keys in kinds.items():
        declare(category, kind, keys)

def declare_methods(kind, **methods):
    """declare() for several methods of a sync kind"""
    for name, keys in methods.items():
        declare("sync", kind, keys, name)

def declare_merged(**kinds):
    """Sync kinds of their own whose settings also come from the profile's defaults and load-time overrides"""
    for kind, keys in kinds.items():
        declare("sync", kind, keys)
        MERGED.add(kind)

ARGS = "dict the definition's params"
SPS = "float samples a symbol (the profile's `sps` by default)"
MAP = {"map": "str|dict! the resource map (config/ofdm, or inline)", "args": ARGS}
LAYOUT = {"layout": "str|dict! the known symbols (config/layout, or inline)", "args": "dict the layout's params"}
WINDOW = {"window_s": "float seconds an estimate spans", "min_symbols": "int the fewest symbols a window holds"}
BW = "float the tracker's bandwidth, of the window rate"
GATE = "float how clear an estimate must be to move the track"
BURST_TX = {"Fs": "float transmit: the output sample rate", "gap_s": "float transmit: seconds between bursts",
    "ramp_s": "float transmit: power ramp, seconds"}
CLASS = {"class": "str! the class by module path", "args": "dict its arguments"}

declare_steps("signal",
    **{"class": CLASS})

declare_steps("wave",
    **{"class": {**CLASS, "tx_class": "str the transmit class", "tx_args": "dict its arguments (default: args)"}})

declare_steps("symbol",
    **{"class": CLASS})

declare_steps("code",
    **{"class": CLASS})

declare_steps("link",
    **{"class": CLASS})

declare_steps("sync",
    **{"class": CLASS})
