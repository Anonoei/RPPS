"""Profiles: one config file per signal, both directions (rpps.profile)

    {"base": "profile", "comment": "...", "ref": "...",
     "params": {"sps": {"default": 4}},
     "defaults": {"timing": {"method": "mat"}},           optional: how the receiver estimates what sync steps name; and
                                                          "map": the resource map of the OFDM steps that name none
     "steps": [ {"<category>": "<kind>", "id": ..., ...}, ... ]}     in receive order (see rpps.profile.steps)
     "controls": {"<header step id>": {...}}              optional: header-driven control (see rpps.profile.control)
     "parallel": "<step id>"                              optional: the first step that runs frame by frame (see rpps.profile.parallel)
     "detect": {...}                                      optional: params found at acquisition (see rpps.profile.detect)
"""
import json
import threading
import copy

from .. import _config
from . import _compose as _compose # (registers the steps that stand for other steps)
from .. import _work
from ..base.types import Rep
from ..errors import ConfigError
from . import steps as _steps
from . import control as _control
from . import parallel as _parallel
from . import detect as _detect
from .runner import Runner, Slot

def _warn(msg):
    import warnings
    from ..errors import ConfigWarning
    warnings.warn(msg, ConfigWarning, stacklevel=4)

def _label(where, i, spec):
    """How an error names a step: "step 3 'viterbi' (code fec)", numbered from 1 as the definition lists them"""
    cat = next((k for k in dict.keys(spec) if k in _steps.REGISTRY), None)
    if cat is None:
        return f"{where}step {i + 1}"
    kind, sid = dict.get(spec, cat), dict.get(spec, "id")
    return f"{where}step {i + 1}{f' {sid!r}' if sid else ''} ({cat} {kind})"

def _refused(step, rep):
    """What a step's first operator takes ("SYMBOLS or CHANNEL") when `rep` is not among it, else None"""
    for how, op in step.rx[:1]: # (the later ones take what it gives)
        takes = op.takes(how != _steps.DECODE)
        if takes is not None and rep not in takes:
            return " or ".join(r.name for r in sorted(takes, key=lambda r: r.value))

class _StepErrors(ConfigError):
    """The steps of a profile that failed to build. errors: [(step's label, exception)]"""
    def __init__(self, name, errors):
        self.errors = errors
        lines = [f"{label}: {e}" for label, e in errors]
        super().__init__(f"profile {name}: {lines[0]}" if len(lines) == 1 else
                         f"profile {name}: {len(lines)} steps failed\n  " + "\n  ".join(lines))

def _raise_steps(e):
    """The error to give for failed steps: a ConfigError, or a FileNotFoundError for one missing definition (which callers
    catch)"""
    first = e.errors[0][1]
    kind = FileNotFoundError if len(e.errors) == 1 and isinstance(first, FileNotFoundError) else ConfigError
    raise kind(str(e)) from first

def _tracked(obj):
    """The profile and each of its steps (a branch's too) as rpps._config.Keys, which record what building reads"""
    def step(sp):
        if not isinstance(sp, dict):
            return sp
        sp = _config.Keys(dict.items(sp))
        if "branches" in dict.keys(sp) and isinstance(dict.get(sp, "branches"), dict):
            dict.__setitem__(sp, "branches", {k: [step(x) for x in v] for k, v in dict.items(dict.get(sp, "branches"))})
        return sp
    out = _config.Keys(dict.items(obj))
    dict.__setitem__(out, "steps", [step(x) for x in dict.get(obj, "steps")])
    return out

_BUILDING = threading.RLock() # (rx() and tx() may be called from any thread: rpps.parallel.Channels, per burst)

class Profile:
    """A signal: its steps in receive order, built from a definition. `rx()` and `tx()` give runners"""
    def __init__(self, name, obj, sync=None, params=None):
        self.name, self.obj = name, obj
        self.comment, self.ref = obj.get("comment", ""), obj.get("ref", "")
        self.params = dict(params or {})
        self.given = {} # The params it was loaded with (`load`), which a burst's own are put over
        self._loaded, self._variants = False, {}
        self._sync = {k: _config.Keys(dict(v)) for k, v in (sync or {}).items()} # (what reads them is recorded: _check_keys)
        if "steps" not in obj or not obj["steps"]:
            raise ConfigError(f"profile {name}: no steps")
        self.obj = obj = _tracked(obj)
        try:
            self.steps = self._build()
        except _StepErrors as e:
            _raise_steps(e)
        branch = [self.steps[-1]] if self.steps and self.steps[-1].category == "branch" else [] # (its `frame` can be driven)
        self.controls = _control.parse(self._word_controls(obj.get("controls")), self.flat(self.steps) + branch, f"profile {name}")
        if self.steps[-1].category == "branch" and obj.get("parallel"):
            raise ConfigError(f"profile {name}: a parallel region and branches together are not supported")
        for header, e in self.controls.items():
            if not e.params:
                continue
            hits = [st for st in self.steps if st.id == header]
            if not hits or not self._cuts(hits[0]):
                raise ConfigError(f"profile {name}: controls[{header!r}] \"params\" load a burst's own steps: only a burst "
                                  f"or search step's entry has them")
            if bad := sorted(set(e.params) - set(self.params)):
                raise ConfigError(f"profile {name}: controls[{header!r}] gives {bad}, which are not params of the profile "
                                  f"({sorted(self.params)})")
        _config.check_link(obj.get("link"), f"profile {name}")
        self.region = _parallel.plan(obj.get("parallel"), self.steps, self.controls, f"profile {name}")
        self.capture = self._captures(obj.get("capture"))
        self.detect = None
        if obj.get("detect") is not None:
            if self.region is not None:
                raise ConfigError(f"profile {name}: \"detect\" and a parallel region together are not supported")
            self.detect = _detect.Detect(obj["detect"], dict(obj.get("params") or {}), self.flat(self.steps), self.kinds(),
                                         f"profile {name}")
        self._check_keys()

    def variant(self, params, entry):
        """This profile loaded with `params` over what it was loaded with, the other params `entry` gives (a burst's:
        controls "params") left to their defaults or a "table" param's row; itself when `params` is empty. Cached"""
        if not params:
            return self
        if not self._loaded:
            raise ConfigError(f"profile {self.name}: controls \"params\" need a profile loaded by name (rp.profile.load)")
        key = _control.field_key(params)
        if key not in self._variants:
            base = {k: v for k, v in self.given.items() if k not in entry.params}
            sync = {k: dict(dict.items(v)) for k, v in self._sync.items()}
            self._variants[key] = load(self.name, sync, **{**base, **params})
        return self._variants[key]

    def _captures(self, spec):
        """The capture rules ("capture": rpps.link.capture): one per message kind the profile gives"""
        from ..link.capture import Captures
        spec = dict(spec or {})
        unknown = set(spec) - set(self.kinds()) - set(self.kinds(parallel=True))
        if unknown:
            raise ConfigError(f"profile {self.name}: capture rules for kinds it doesn't give: {sorted(unknown)} "
                              f"(gives {sorted(self.kinds())})")
        return Captures(spec, f"profile {self.name}: capture", self.params)

    # A profile's keys others read: what it needs to run (rpps.profile.info, the catalogue)
    READ_ELSEWHERE = ("requires", "link", "detect", "loopback", "identify", "receive_only", "idle", "batch") # (receive_only, idle: by tx())
    # A step's keys the runner reads when it runs (its message; a branch step's framing), not when it is built
    LATER = ("message",)
    LATER_BRANCH = ("frame", "take", "select", "tx", "unit", "known", "points", "transmit_only", "counters")

    def _check_keys(self):
        """A ConfigWarning for each key of the profile, its steps, its sync defaults and the load-time `sync` nothing read"""
        where = f"profile {self.name}"
        _config.warn_unused(self.obj, where, _config.DEFINITION_KEYS + self.READ_ELSEWHERE, stacklevel=4)
        def specs(items):
            for sp in items:
                yield sp
                if isinstance(sp, dict) and "branch" in dict.keys(sp):
                    for chain in dict.get(sp, "branches", {}).values():
                        yield from specs(chain)
        for sp in specs(dict.get(self.obj, "steps", [])):
            if not isinstance(sp, _config.Keys):
                continue
            cat = next((k for k in dict.keys(sp) if k in _steps.REGISTRY or k == "branch"), None)
            sid = dict.get(sp, "id", dict.get(sp, cat) if cat else "?")
            if cat == "sync" and "method" in dict.keys(self._sync.get(dict.get(sp, "sync"), {})):
                continue # (its method replaced at load: the step's own settings were for the one it names)
            exempt = (cat, "id", "comment") + self.LATER + (self.LATER_BRANCH + ("branches", "order") if cat == "branch" else ())
            known = _steps.step_keys(cat, dict.get(sp, cat)) if cat in _steps.REGISTRY else None
            said = self._warn_undeclared(sp, cat, sid)
            _config.warn_unused(sp, f"{where}: step {sid!r}", (*exempt, *said), stacklevel=4, known=known or ())
        reads = getattr(self, "_ctx", {}).get("method_reads", {})
        for label, given in (("defaults", dict.get(self.obj, "defaults", None) or {}), ("sync", self._sync)):
            for kind, settings in given.items():
                if not isinstance(settings, dict) or kind == "map":
                    continue
                seen = set().union(*reads.get(kind, [set()]), getattr(settings, "read", ()))
                left = sorted(k for k in settings if k not in seen and k != "comment")
                if left and kind not in reads:
                    _warn(f"{where}: {label} {kind!r}: no {kind} step takes {left}")
                elif left:
                    _warn(f"{where}: {label} {kind!r}: {', '.join(repr(k) for k in left)} not used by its method")

    # Step keys that had another name, for what to say to a definition that still has one
    RENAMED = {"sequence": "word", "sequences": "words", "relock": "misses", "lose": "misses", "win": "window_samples"}

    def _warn_undeclared(self, sp, cat, sid):
        """A ConfigWarning for each key of a step its declaration lacks, whether or not building the step went over it (a
        builder that copies its settings reads them all): the key does nothing, and in a profile that extends another the
        parent's value stays. Gives the keys warned about"""
        if cat not in _steps.REGISTRY:
            return ()
        kind = dict.get(sp, cat)
        keys = _steps.step_keys(cat, kind) # (of a kind with methods: every method's together)
        if keys is None:
            return ()
        from .steps import _core
        bad = [k for k in dict.keys(sp)
               if k not in keys and k not in _core.COMMON and k not in _steps.REGISTRY and k not in ("method", "tune")]
        for k in bad:
            new = self.RENAMED.get(k)
            new = new if new in keys else None
            text = f"profile {self.name}: step {sid!r} ({cat} {kind}): {k!r} is not a key of this step, so it does nothing"
            if new is not None:
                text += f". It is called {new!r} now"
                if dict.__contains__(sp, new):
                    text += f"; until it is renamed the step runs with {new!r}: {dict.__getitem__(sp, new)!r}"
            else:
                text += _config.suggest(k, keys)
            file = self._file_saying(k)
            if file is not None:
                text += f". Next: {'rename it to ' + repr(new) if new else 'correct or remove it'} in {file}"
            text += f" (`rpps steps {cat} {kind}` lists the keys)"
            _warn(text)
        return tuple(bad)

    def _file_saying(self, key):
        """The first file of this profile and those it extends that has `key`, None when none is found"""
        name, seen = self.name, set()
        while name and name not in seen:
            seen.add(name)
            try:
                file = _config.find("profile", name)
                raw = _config.read(file)
            except Exception:
                return None
            if f'"{key}"' in json.dumps(raw.get("steps", [])):
                return file
            up = raw.get("extends")
            if not isinstance(up, str):
                return None
            name = up if _config.find("profile", up) is not None else f"{name.rsplit('/', 1)[0]}/{up}"
        return None

    @staticmethod
    def flat(steps):
        """Every step: the trunk's, then each branch's (a branch step holds its branches' steps)"""
        if steps and steps[-1].category == "branch":
            return steps[:-1] + [st for chain in steps[-1].obj.values() for st in chain]
        return list(steps)

    def _build(self):
        """The steps, built (each runner builds its own: header-driven control changes their operators). One thread at a
        time: a build reads the definition's own dicts and leaves its context on the profile"""
        with _BUILDING:
            return self._built_steps()

    def _built_steps(self):
        _work.count("profile_builds")
        ctx = _steps.context(self.params, self.obj.get("defaults", {}), self._sync)
        self._ctx, self._words = ctx, {}
        specs = list(self.obj["steps"])
        at = [i for i, s in enumerate(specs) if "branch" in s]
        if at and (len(at) > 1 or at[0] != len(specs) - 1):
            raise ConfigError(f"profile {self.name}: one branch step, the last (it ends the chain)")
        built, known = self._chain(specs[:-1] if at else specs, Rep.SAMPLES, ctx)
        if at:
            built.append(self._branch(specs[-1], built[-1].gives if built else Rep.SAMPLES, ctx, known))
        return built

    def _word_controls(self, controls):
        """The controls as the built steps take them: a frame driven into a find_word step goes to the step that inserts its
        word, and a word of no fixed length is taken off where the search says a frame starts"""
        if not self._words or not isinstance(controls, dict) and controls is not None:
            return controls
        out = {}
        for header, entry in dict.items(controls or {}):
            if isinstance(entry, dict) and isinstance(entry.get("drive"), dict):
                drive = {}
                for sid, ps in dict.items(entry["drive"]):
                    word = self._words.get(sid)
                    moved = {p: v for p, v in dict.items(ps) if p in ("frame", "word")} if word else {}
                    if moved:
                        drive.setdefault(word[0], {}).update(moved)
                    kept = {p: v for p, v in dict.items(ps) if p not in moved}
                    if kept or not moved:
                        drive.setdefault(sid, {}).update(kept)
                entry = {**entry, "drive": drive}
            out[header] = entry
        for sid, (word, open_) in self._words.items():
            if not open_:
                continue
            entry = out.get(sid) or {"drive": {}}
            drive = dict(entry.get("drive") or {})
            drive[word] = {"frame": "frame", **drive.get(word, {})}
            out[sid] = {**entry, "drive": {word: drive.pop(word), **drive}}
        return out

    def _branch(self, spec, rep, ctx, known=None):
        """The branch step: each branch's steps built as a chain from the trunk's output (rpps.profile.branch)"""
        from .steps import Step
        where = f"profile {self.name}: branch {spec['branch']!r}"
        branches = spec.get("branches")
        if not isinstance(branches, dict) or not branches:
            raise ConfigError(f"{where}: needs 'branches': {{name: [steps]}}")
        only = spec.get("transmit_only", [])
        if not isinstance(only, list) or (bad := sorted(set(only) - set(branches))):
            raise ConfigError(f"{where}: \"transmit_only\" is a list of its branches, not {bad if isinstance(only, list) else only!r}")
        read = [b for b in branches if b not in only]
        order = list(spec.get("order", read))
        if sorted(order) != sorted(read):
            raise ConfigError(f"{where}: order {order} is not the branches read {sorted(read)}")
        sent = {name: branches[name] for name in only} # (built to transmit: what a receiver doesn't read)
        nested, tx_only, failed = {}, {}, []
        for into, chains in ((nested, {name: branches[name] for name in order}), (tx_only, sent)):
            for name, chain in chains.items():
                try:
                    into[name] = self._chain(list(chain), rep, ctx, f"branch {name!r} ", known)[0]
                except _StepErrors as e:
                    failed += e.errors
        if failed:
            raise _StepErrors(self.name, failed)
        ids = [st.id for chain in [*nested.values(), *tx_only.values()] for st in chain]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ConfigError(f"{where}: step ids {dup} are in several branches (a control names one step)")
        return Step("branch", str(spec["branch"]), [], [], rep, rep, spec, nested, str(spec.get("id", spec["branch"])),
                    {"frame": "live"} if "frame" not in spec else {}, # (frames a control starts, when it has no fixed length)
                    tx_branches=tx_only)

    def _chain(self, specs, rep, ctx, where="", known=None):
        """(the steps, built in order from `rep`; the representation the last gives, where a step says it). Every step that
        fails to build, or can't take what the steps before it give, is reported together. where: what the steps are in
        ("branch 'x' "). known: the representation of the input where a step before made it, None: the source's, which may
        be any (a demodulator's symbols), until a step changes it"""
        failed, given = [], list(specs)
        specs = []
        for i, spec in enumerate(given):
            try:
                specs.append(_steps.tuned(spec))
            except ConfigError as e:
                failed.append((_label(where, i, spec), e))
        if failed:
            raise _StepErrors(self.name, failed)
        for i, after in enumerate(specs[1:]):
            specs[i] = _steps.timing_for(specs[i], after, ctx)
        def build(i, spec, rep, known=None):
            ctx["known_next"] = known
            try:
                return _steps.build(spec, rep, ctx)
            except (ConfigError, FileNotFoundError, ValueError, TypeError, KeyError) as e:
                failed.append((_label(where, i, spec), e))
        # A step can refer to one after it (a pilot equalizer to its carriers): build those first
        early = {id(s): build(i, s, None) for i, s in enumerate(specs) if s.get("symbol") == "carriers"}
        built, specs, i = [], list(specs), -1
        while i + 1 < len(specs):
            i += 1
            split = _steps.split_word(specs[i], known)
            if split is not None:
                if isinstance(specs[i], _config.Keys): # (its keys are read by the two it becomes)
                    for k in specs[i]:
                        specs[i][k]
                specs[i:i + 1] = split
                self._words[split[0]["id"]] = (split[1]["id"], "length" not in split[0])
            spec = specs[i]
            st = early[id(spec)] if id(spec) in early else build(i, spec, rep, known)
            if st is None:
                rep = known = None # (what it would give is unknown: the next step is built, its input unchecked)
                continue
            if known is not None and (wrong := _refused(st, known)):
                prev = f"step {built[-1].id!r}" if built else "the step before the branches"
                failed.append((_label(where, i, spec), ConfigError(f"takes {wrong}, but {prev} gives {known.name}")))
            st.takes = rep
            if known is not None or st.gives != rep:
                known = st.gives
            rep = st.gives
            built.append(st)
        if failed:
            raise _StepErrors(self.name, failed)
        if self._sync.get("timing", {}).get("fuse", True):
            self._fuse(built)
        for i, st in enumerate(built):
            if st.category == "sync" and st.kind == "preamble" and "word" in st.spec:
                self._template(i, specs, built)
            elif st.category == "sync" and st.kind == "find_word" and getattr(st.obj, "preamble", 0) is None:
                self._frame_template(i, specs, built)
        return built, known

    def _frame_template(self, i, specs, built):
        """A frame sync's preambles: words given as bits through the transmit side (`_symbols`), complex ones as they are"""
        words = _steps.frame_words(built[i].spec, f"profile {self.name}: frame {built[i].id!r}")
        make = None
        made = {}
        for n, kind, v, f in words:
            if kind == "bits":
                make = make or self._symbols(i, specs, built) # (its steps built once, for all the words)
                v = make(v)
            made[n] = (v, f)
        built[i].obj.set_template(made[None][0] if None in made else made)

    def _symbols(self, i, specs, built):
        """A function: bits as the steps after step i make them on transmit, down to the symbols it takes (a frame sync's
        words)"""
        import numpy as np
        from ..base.data import Data
        from .steps import STAGE, ENCODE
        where = f"profile {self.name}: {built[i].kind} {built[i].id!r}"
        j = next((k for k in range(i + 1, len(built)) if built[k].gives == Rep.CHANNEL), None)
        if j is None:
            raise ConfigError(f"{where}: no step after it maps symbols to bits, to make its symbols with")
        ctx = _steps.context(self.params, self.obj.get("defaults", {}), self._sync)
        fresh, rep = [], built[i].gives
        for k in range(i + 1, j + 1):
            st = _steps.build(specs[k], rep, ctx)
            rep = st.gives
            fresh.append(st)
        def make(bits):
            d = Data(np.asarray(bits, bool), flush=True, sps=1)
            d = d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL)
            for st in reversed(fresh):
                for how, op in st.tx:
                    d = d + op if how == STAGE else d * op if how == ENCODE else d / op
            return np.asarray(d.data)
        return make

    def _template(self, i, specs, built):
        """A preamble (or frame) step's waveform: its bits through the transmit side of the steps after it, from the first
        that makes channel bits back to the step's input (built anew: making it changes no operator the profile uses). Its
        first symbol's peak is where the group delay of those steps puts it"""
        import numpy as np
        from ..base.data import Data
        spec, where = built[i].spec, f"profile {self.name}: {built[i].kind} {built[i].id!r}"
        j = next((k for k in range(i + 1, len(built)) if built[k].gives == Rep.CHANNEL), None)
        if j is None:
            raise ConfigError(f"{where}: no step after it maps symbols to bits, to make its waveform with")
        from ..sequence.word import word_bits
        from .steps._core import _word
        word, n_bits, order = _word(spec, where)
        bits = np.asarray(word if n_bits is None else word_bits(word, n_bits, order), bool)
        bits = np.concatenate((np.asarray(spec.get("lead", []), bool), bits))
        ctx = _steps.context(self.params, self.obj.get("defaults", {}), self._sync)
        fresh, rep = [], built[i].gives
        for k in range(i + 1, j + 1):
            st = _steps.build(specs[k], rep, ctx)
            rep = st.gives
            fresh.append(st)
        d = Data(bits, flush=True, sps=1) # (one sample a symbol: the transmit side's shaping takes it up to the stream's)
        d = d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL)
        from .steps import STAGE, ENCODE
        n = len(bits) # (the symbols: the last length before the shaping, when a symbol is more than a bit)
        for st in reversed(fresh):
            for how, op in st.tx:
                d = d + op if how == STAGE else d * op if how == ENCODE else d / op
                if d.REP == Rep.SYMBOLS and (d.meta.sps or 1) == 1:
                    n = len(d.data)
        x = np.asarray(d.data)
        built[i].obj.set_template(x, int(round(d.meta.delay*d.meta.Fs)), int(round(n*(d.meta.sps or 1))))

    @staticmethod
    def _fuse(steps):
        """A matched filter right before a timing that evaluates it at the instants it samples (Known, MatTrack) is taken over by
        it: the step of the filter keeps no operator (Oerder & Meyr needs the filter's output at every sample, so nothing fuses)"""
        from ..sync.time import Known, MatTrack
        from ..wave import Matched
        for a, b in zip(steps, steps[1:]):
            if (a.category == "wave" and a.kind == "shape" and len(a.rx) == 1 and isinstance(a.rx[0][1], Matched) and a.rx[0][1].unit
                    and b.category == "sync" and b.kind == "timing" and len(b.rx) == 1 and isinstance(b.rx[0][1], (Known, MatTrack))):
                b.rx[0][1].fuse(a.rx[0][1])
                a.rx = []

    # ---- message kinds

    @staticmethod
    def _emits(st):
        """The kind of message a step gives (rpps.profile.message), None for none: its `"message"` cut's kind, else its id
        when an operator of it emits (`EMITS`)"""
        if st.spec.get("message"):
            return st.spec["message"].get("kind") or st.id
        if any(op.EMITS for _, op in st.rx):
            return st.id
        return None

    def kinds(self, parallel=False):
        """{kind: step id} of the messages the receive side gives. parallel: as run with its parallel region: the same,
        and a `"frame"` message a frame for a region with no link step"""
        out = {}
        for st in self.flat(self.steps):
            k = self._emits(st)
            if k is not None:
                out[k] = st.id
        if parallel and self.region is not None and not any(st.category == "link" for st in self.region.steps):
            out["frame"] = self.region.steps[-1].id
        return out

    def needed(self, kinds, parallel=False):
        """The step ids the messages of `kinds` need: their emitters, and every header whose fields drive a needed step (and
        so on). Raises ConfigError for a kind the profile doesn't give"""
        have = self.kinds(parallel)
        kinds = set(kinds)
        unknown = kinds - set(have)
        if unknown:
            raise ConfigError(f"profile {self.name}: no message kinds {sorted(unknown)} (gives {sorted(have)})")
        return self._feeding({have[k] for k in kinds})

    def _feeding(self, need):
        """The step ids `need`, and every step whose fields they need (and so on): the headers whose controls drive a step
        built for them, and those a branch's `select` or signalled `take` reads"""
        from .branch import select_rules
        need = set(need)
        br = self.steps[-1] if self.steps[-1].category == "branch" else None
        chains = [self.steps[:-1], *br.obj.values()] if br else [self.steps]
        counter = next((c["step"] for c in (br.spec.get("counters") or {}).values() if isinstance(c, dict)), None) \
            if br else None # (a select over the branch step's counters reads their step's fields)
        grew = True
        while grew:
            before = len(need)
            built = {st.id for chain in chains for st in self._cut(chain, need)} # (those before a needed one feed it)
            read = {name for name, chain in br.obj.items() if any(st.id in need for st in chain)} if br else set()
            for e in self.controls.values(): # (a header that starts the branch step's frames drives the branches read)
                if any(sid in built or (read and sid == br.id) for sid in e.drive):
                    need.add(e.header)
            if read: # The steps whose fields choose the frames of a branch that is read
                for how in ("select", "take"):
                    for name, rules in (br.spec.get(how) or {}).items():
                        for rule in select_rules(rules):
                            if name in read and isinstance(rule, dict) and "step" in rule:
                                sid = rule["step"]
                                sid = [sid] if isinstance(sid, str) else sid
                                need.update(counter if x == br.id and counter else x for x in sid)
            grew = len(need) > before
        return need

    def _prune(self, steps, need):
        """steps, without what the needed steps don't need: a chain ends at its last needed step (those before it feed it),
        a branch step keeps the branches that have one (it goes when none has)"""
        if steps and steps[-1].category == "branch":
            br = steps[-1]
            nested = {}
            for name, chain in br.obj.items():
                chain = self._cut(chain, need)
                if chain:
                    nested[name] = chain
            if nested:
                import copy
                br = copy.copy(br)
                br.obj = nested
                return list(steps[:-1]) + [br]
            steps = steps[:-1]
        return self._cut(steps, need)

    @staticmethod
    def _cut(chain, need):
        last = max((i for i, st in enumerate(chain) if st.id in need), default=-1)
        return list(chain[:last + 1])

    # ---- runners

    def rx(self, start=Rep.SAMPLES, applied=(), parallel=None, source=None, kinds=None, progress=None, workers=None, batch=None):
        """Receive runner. start: the representation the source gives (a demodulator's timed symbols are SYMBOLS): the steps
        before it are skipped. applied: sync kinds the source has done already (`{"timing"}`): skipped too.
        source: an rp.source.Source, which says both (its REP and APPLIED).
        parallel: an `rp.parallel.Parallel` (where and how the profile's parallel region runs, frame by frame); the profile
        must have one (`"parallel"` in its definition) or a burst step (each burst on a worker: rpps.parallel.bursts)
        kinds: the message kinds wanted (`kinds()`), None for all: only those come out of `take_messages()`, and only the
        steps they need run (`needed`): branches none of them needs are not built, a chain ends at its last needed step
        (the runner's output is that step's). A parallel region runs whole or not at all: not when none of it is needed
        progress: called with an rp.events.StreamEvent as the runner works: frames, sync, codes, bursts (rpps.events)
        workers: for a receiver that branches: its branches in processes of their own, a number of them or the groups of
        branch names (rpps.profile.pipeline). `close()` the receiver, or use it in a `with`

        A profile with "detect" gives a DetectRunner (rpps.profile.detect), unless `load` was given every param it finds"""
        if source is not None:
            start, applied = source.REP, source.APPLIED
        if batch is not None:
            if parallel is not None or progress is not None or workers is not None or self.detect:
                raise ConfigError(f"profile {self.name}: rx(batch=) does not go with parallel, progress, workers or a "
                                  f"searching \"detect\"")
            from .compiled import CompiledRx
            return CompiledRx(self, batch, kinds, start=start, applied=applied, source=source)
        if workers is not None:
            if parallel is not None or progress is not None or (self.detect is not None and self.detect.searching(self.given)):
                raise ConfigError(f"profile {self.name}: rx(workers=) does not go with parallel, progress or a \"detect\" "
                                  f"that searches")
            from .pipeline import PipelineRx
            how = {"start": start, "applied": tuple(applied), "kinds": None if kinds is None else tuple(kinds)}
            return PipelineRx(self, workers, how)
        if self.detect is not None and self.detect.searching(self.given):
            if parallel is not None:
                raise ConfigError(f"profile {self.name}: \"detect\" with a parallel region is not supported (give "
                                  f"{self.detect.params} to run without it)")
            if kinds is not None:
                self.needed(kinds) # (a kind the profile doesn't give: said now)
            return _detect.DetectRunner(self, {"start": start, "applied": applied},
                                        None if kinds is None else frozenset(kinds)).watch(progress)
        return self._receiver(start, applied, parallel, kinds).watch(progress)

    def message_rx(self, kinds=None):
        """A receiver for a caller that only takes its messages (`rx(data)`, then `take_messages()`; its output is not
        to be read): for a profile that says `"batch": n` the one that reads n frames at once (`rx(batch=n)`: the same
        messages, several times less work, n frames later), else `rx(kinds=kinds)`"""
        n = dict.get(self.obj, "batch")
        if n and not (self.detect is not None and self.detect.searching(self.given)):
            return self.rx(batch=int(n), kinds=kinds)
        return self.rx(kinds=kinds)

    def _receiver(self, start=Rep.SAMPLES, applied=(), parallel=None, kinds=None, until=None):
        """`rx` with the params as loaded. until: a step id: only what it needs runs"""
        keep = lambda st: st.category == "branch" or not (st.takes.value < start.value or (st.category == "sync" and st.kind in applied))
        if kinds is None and until is None:
            prune = lambda steps: steps
        else:
            kinds = None if kinds is None else frozenset(kinds)
            need = self._feeding({until}) if until is not None else self.needed(kinds, parallel is not None and self.region is not None)
            if parallel is not None and self.region is not None:
                if need & {st.id for st in self.region.steps}:
                    need |= {st.id for st in self.region.steps}
                else:
                    parallel = None # (nothing of the region is needed: it isn't run)
            prune = lambda steps: self._prune(steps, need)
        steps = prune([st for st in self._build() if keep(st)])
        bursts = any(self._cuts(st) for st in steps) # (a burst step: each burst on a worker, no region needed)
        if parallel is not None and self.region is None and not bursts:
            raise ConfigError(f"profile {self.name}: has no parallel region (no \"parallel\" in its definition) and no burst step")
        if parallel is not None and self.region is not None and bursts:
            raise ConfigError(f"profile {self.name}: a burst step and a parallel region together are not supported")
        if not steps:
            raise ConfigError(f"profile {self.name}: no step left to receive{'' if kinds is None else f' {sorted(kinds)}'} with")
        if (k := next((i for i, st in enumerate(steps) if self._cuts(st)), None)) is not None:
            run = self._burst_rx(steps, k, lambda p: prune([st for st in p._build() if keep(st)]), parallel,
                                 {"start": start, "applied": applied, "kinds": kinds})
        elif steps[-1].category == "branch":
            run = self._branch_rx(steps, parallel)
        else:
            run = self._chain_rx(steps, parallel)
        run.kinds = kinds
        return run

    def _chain_rx(self, steps, parallel):
        slots = self._slots(steps)
        if parallel is None:
            return Runner(slots, f"{self.name} rx", self.controls, "rx", profile=self.name)
        from ..parallel.runner import ParallelRunner
        first = self.region.steps[0].id
        from ..parallel.worker import RegionSteps
        make = RegionSteps(self.name, self.obj, self._sync, self.params, self.region.first)
        return ParallelRunner(slots, f"{self.name} rx (parallel)", self.controls, "rx", make, first, parallel, profile=self.name)

    @staticmethod
    def _slots(steps):
        slots = []
        for st in steps:
            slots += [Slot(how, op, st, len(slots) + i) for i, (how, op) in enumerate(st.rx)]
        return slots

    @staticmethod
    def _cuts(step):
        """Whether a step cuts the stream into blocks the steps after it run on one by one"""
        return step.category == "sync" and step.kind in ("burst", "find_pattern")

    def _burst_rx(self, steps, k, build, parallel, how=None):
        """The receive side of a profile with a burst step (rpps.profile.burst): the steps after it built anew per burst"""
        from .burst import BurstRunner
        where = f"profile {self.name}"
        if sum(map(self._cuts, steps)) > 1:
            raise ConfigError(f"{where}: one burst step")
        pre = Runner(self._slots(steps[:k]), f"{self.name} rx", self.controls, "rx", profile=self.name) if k else None
        entry = self.controls.get(steps[k].id)
        made, idle = {}, {}
        def make_post(params=None):
            """The steps after the burst step, a copy of them built once (once per set of the burst's own `params`): a
            burst's controls change its own operators, and copying is many times cheaper than building from the
            definitions (a burst can be a millisecond). A runner given back (`release`, a burst's runner once the next
            one is made) is reset and used again: a copy of the operators is many times dearer than a reset"""
            p = self.variant(params, entry)
            if p not in made:
                made[p] = build(p)[k + 1:]
            if idle.get(p):
                return idle[p].pop().reset()
            if _work.on():
                memo = {}
                post = copy.deepcopy(made[p], memo)
                _work.count("burst_copies")
                _work.count("burst_copy_objects", len(memo))
            else:
                post = copy.deepcopy(made[p])
            if post and post[-1].category == "branch": # Every burst's own trunk and branches
                run = p._branch_rx(post, None)
            else:
                run = Runner(p._slots(post), f"{self.name} rx (burst)", p.controls, "rx", profile=self.name)
            run.release = idle.setdefault(p, []).append
            return run
        if parallel is not None: # (each burst on a worker: rpps.parallel.bursts)
            from .burst import ParallelBurstRunner
            from ..parallel.bursts import BurstWorker
            worker = BurstWorker(self.name, self.obj, self._sync, self.params, how or {})
            return ParallelBurstRunner(pre, steps[k].obj, make_post, f"{self.name} rx (parallel)", entry, parallel, worker)
        return BurstRunner(pre, steps[k].obj, make_post, f"{self.name} rx", entry)

    def _branch_rx(self, steps, parallel):
        """The receive side of a profile that ends in branches (rpps.profile.branch)"""
        from .branch import BranchRunner, BranchChain, _Bus, Exit, EXIT, in_items, Counters
        from .steps import Step, STAGE
        if parallel is not None:
            raise ConfigError(f"profile {self.name}: branches and a parallel region together are not supported")
        if any(map(self._cuts, self.flat(steps))):
            raise ConfigError(f"profile {self.name}: a burst step inside a branch is not supported")
        nested = steps[-1].obj
        owner = {st.id: name for name, chain in nested.items() for st in chain}
        for e in self.controls.values():
            frm = owner.get(e.header)
            for sid in e.drive:
                to = owner.get(sid)
                if frm is not None and to is not None and list(nested).index(to) < list(nested).index(frm):
                    raise ConfigError(f"profile {self.name}: control {e.header!r} in branch {frm!r} drives {sid!r} in {to!r}, "
                                      f"which runs before it (order {list(nested)})")
        bus = _Bus(self.controls, owner)
        trunk_ids = {st.id for st in steps[:-1]}
        entries, exit_params = dict(self.controls), []
        bid = steps[-1].id
        framed = any(bid in e.drive for e in self.controls.values())
        in_frames = framed or steps[-1].spec.get("frame") is not None
        here = trunk_ids | set(owner) # (a header pruned away, kinds or until, has nothing to say)
        if early := sorted(h for h, e in self.controls.items() if e.from_frame and h in here and not (h in owner and in_frames)):
            raise ConfigError(f"profile {self.name}: controls {early}: \"at\": \"frame\" is a header's in a branch, of a "
                              f"branch step with `frame` or frames a control starts")
        if bid in self.controls and (beyond := sorted(set(self.controls[bid].drive) - set(owner))):
            raise ConfigError(f"profile {self.name}: the branch step's controls drive steps inside its branches, not {beyond}")
        for h, e in self.controls.items(): # A trunk header driving branch steps drives the trunk's exit in their place
            outside = {sid: ps for sid, ps in e.drive.items() if sid in owner or sid == bid} # (the branch step: frame starts)
            if h in trunk_ids and outside:
                drive = {sid: ps for sid, ps in e.drive.items() if sid not in owner}
                drive[EXIT] = {f"{sid}/{p}": src for sid, ps in outside.items() for p, src in ps.items()}
                exit_params += list(drive[EXIT])
                entries[h] = e.driving(drive)
        trunk_steps, exit_op = list(steps[:-1]), None
        if exit_params:
            exit_op = Exit(exit_params)
            trunk_steps.append(Step("signal", "exit", [(STAGE, exit_op)], [], steps[-1].takes, steps[-1].takes, {}, exit_op, EXIT,
                                    dict(exit_op.CONTROLS)))
        trunk = Runner(self._slots(trunk_steps), f"{self.name} rx", entries, "rx", profile=self.name) if trunk_steps else None
        chains = {name: BranchChain(self._slots(chain), f"{self.name} rx {name}", self.controls, name, bus, profile=self.name)
                  for name, chain in nested.items()}
        spec = steps[-1].spec
        every = set(spec.get("branches", {}))
        read = lambda d: {k: v for k, v in (d or {}).items() if k in nested or k not in every} # (not those left out: kinds)
        where = f"profile {self.name}: branch {spec['branch']!r}"
        frame, take = in_items(spec, where)
        counters = None if spec.get("counters") is None else Counters(spec["counters"], where)
        return BranchRunner(trunk, chains, f"{self.name} rx", bus, list(nested), frame, exit_op, owner,
                            read(take), read(spec.get("select")), bid, framed, counters)

    def stream(self):
        """Whether its signal is a stream that never stops, which follows from how it is received: no burst step finds and cuts
        it into bursts (a profile that ends in branches: its frames are those of a plan or counters, one after the other;
        frames given by the caller have no sequence of their own). A transmit side too: a profile that only receives is not"""
        if dict.get(self.obj, "receive_only"):
            return False
        built = self._build()
        if any(self._cuts(st) for st in built):
            return False
        if built[-1].category == "branch":
            spec = built[-1].spec
            return spec.get("counters") is not None or (spec.get("tx") or {}).get("plan") is not None
        return True

    def continuous(self):
        """Whether its transmitter can never stop: a stream (`stream()`) whose definition says what it sends with no data (an
        "idle" block, rpps.profile.idle). Such a profile sends packets as one stream with its idle between them
        (`Encoder(..., continuous=True)`); a burst profile places its own bursts, and a stream whose idle is not defined
        is missing that fact, which `Encoder(..., continuous=True)` says"""
        return bool(dict.get(self.obj, "idle")) and self.stream()

    def tx(self, plan=None, continuous=False):
        """Transmit runner: the transform steps inverted, in reverse order (most sync and signal steps have no transmit side).
        Call it as `runner(block, fields=...)` to set the fields of the frames that start in the block (see Runner).
        A profile with a burst step gives a burst transmitter (rpps.profile.burst.BurstTxRunner): a call a burst. One
        that ends in branches, where its branch step has "tx", a branch transmitter
        (rpps.profile.branch_tx.BranchTxRunner): frames of {branch: bits}, or of a periodic plan (`plan`, over the branch
        step's own). A profile that says "receive_only" (why) has none. continuous: a transmitter that never stops, for a
        framing's flags (`"idle": {"fill": "flag"}`, rpps.profile.idle): one stream of frames and `fill(n)` flags, where a call
        otherwise sends a frame with the flags the framing puts around it"""
        if why := dict.get(self.obj, "receive_only"):
            raise ConfigError(f"profile {self.name}: receives only: {why}")
        built = self._build()
        k = [i for i, st in enumerate(built) if self._cuts(st)]
        if plan is not None and (k or built[-1].category != "branch"):
            raise ConfigError(f"profile {self.name}: a plan is for a transmitter that ends in branches")
        if k:
            return self._burst_tx(built, k)
        if built[-1].category == "branch":
            out = self._branch_tx(built)
            if plan is not None:
                out.use(plan)
            if idle := dict.get(self.obj, "idle"): # (a running transmitter's filler: between its frames, and at the end)
                out.feed(idle)
            return out
        idle = dict.get(self.obj, "idle")
        if idle and idle.get("carrier") is not None and continuous: # (no input to feed: the idle is the bare carrier)
            from .idle import CarrierTxRunner
            make = lambda: Runner(self._tx_slots(built), f"{self.name} tx", self.controls, "tx", profile=self.name)
            return CarrierTxRunner(make(), make, idle, f"profile {self.name} tx")
        if not idle or (idle.get("carrier") is not None) or (idle.get("fill") is not None and not continuous): # (flags: a call is a frame with its own, unless continuous)
            return Runner(self._tx_slots(built), f"{self.name} tx", self.controls, "tx", profile=self.name)
        # A continuous transmitter: filler, warmed up, ending on a frame; its units the transmit output of step `at`
        # (the steps from it on make them: sections in transport packets), else its input
        from .idle import IdleTxRunner
        k = 0
        if (at := idle.get("at")) is not None:
            k = next((i for i, st in enumerate(built) if st.id == at), None)
            if k is None:
                raise ConfigError(f"profile {self.name}: \"idle\" \"at\" {at!r} is no step ({[st.id for st in built]})")
            after = {st.id for st in built[k:]}
            for e in self.controls.values(): # (a header on one side of `at`, a step it drives on the other)
                sides = {e.header in after} | {sid in after for sid in e.drive}
                if e.on in ("both", "tx") and e.drive and len(sides) > 1:
                    raise ConfigError(f"profile {self.name}: controls[{e.header!r}] drives across \"idle\" \"at\" {at!r}")
        run = Runner(self._tx_slots(built[:k] if k else built), f"{self.name} tx", self.controls, "tx", profile=self.name)
        units = Runner(self._tx_slots(built[k:]), f"{self.name} tx (units)", self.controls, "tx", profile=self.name) \
            if k else None
        if idle.get("fill") is not None: # (a framing's flags, not units of one size: rpps.profile.idle)
            from .idle import FlagTxRunner
            from ..link.encap import Frame
            frames = [op for _, op in units.ops if isinstance(op, Frame)] if units is not None else []
            if len(frames) != 1:
                raise ConfigError(f"profile {self.name}: \"idle\" \"fill\" {idle['fill']!r} sends a framing's flags: \"at\" is "
                                  f"the frame step, with steps before it in the chain (found {len(frames)} frame steps from it on)")
            return FlagTxRunner(run, idle, f"profile {self.name} tx", units, frames[0])
        return IdleTxRunner(run, idle, f"profile {self.name} tx", units)

    def _branch_tx(self, steps):
        """The transmit side of a profile that ends in branches (rpps.profile.branch_tx)"""
        from .branch_tx import BranchTxRunner, _Chain
        br, trunk_steps = steps[-1], steps[:-1]
        named = list(trunk_steps) # (the steps a frame's fields may name)
        # The runners take their changes from the branch transmitter, each frame's; a header's own publications still
        # drive the steps after it in its chain
        def runner(chain, what):
            ids = {st.id for st in chain}
            entries = {h: e for h, e in self.controls.items() if h in ids and set(e.drive) & ids}
            run = Runner(self._tx_slots(chain), f"{self.name} tx {what}".rstrip(), entries, "tx", profile=self.name)
            run.framers = {}
            return run
        trunk = runner(trunk_steps, "") if any(st.tx for st in trunk_steps) else None
        chains = {name: _Chain(runner(chain, name), chain) for name, chain in [*br.obj.items(), *br.tx_branches.items()]}
        # A frame's length where neither the branch step nor its "tx" says one: the period of the sync step that starts
        # its frames, in frame items
        period = next((st.spec.get("period") for st in steps[:-1] for h, e in self.controls.items()
                       if h == st.id and "frame" in (e.drive.get(br.id) or {})), None)
        unit = br.spec.get("unit", 1)
        period = int(period)//unit if isinstance(period, (int, float)) and period % unit == 0 else None
        return BranchTxRunner(trunk, chains, f"{self.name} tx", br.spec, br.id, dict(self.controls), named, period)

    @staticmethod
    def _tx_slots(steps):
        slots = []
        for st in reversed(steps):
            slots += [Slot(how, op, st, len(slots) + i) for i, (how, op) in enumerate(st.tx)]
        return slots

    def _burst_tx(self, built, k):
        """The transmit side of a profile with a burst step: the steps after it built anew for every burst, the bursts
        placed on one stream by the step's rpps.sync.BurstTx, the steps before it on that stream"""
        from .burst import BurstTxRunner
        if len(k) > 1:
            raise ConfigError(f"profile {self.name}: one burst step")
        k = k[0]
        pre = Runner(self._tx_slots(built[:k]), f"{self.name} tx", self.controls, "tx", profile=self.name) if k else None
        entry = self.controls.get(built[k].id)
        def make_post(params=None):
            p = self.variant(params, entry)
            post = p._build()[k + 1:]
            if post and post[-1].category == "branch": # A burst's frame: {branch: bits} (rpps.profile.branch_tx)
                return p._branch_tx(post)
            return Runner(p._tx_slots(post), f"{self.name} tx (burst)", p.controls, "tx", profile=self.name)
        return BurstTxRunner(make_post, built[k].tx[0][1], pre, f"{self.name} tx", entry)

    def __repr__(self):
        return f"<Profile {self.name}: " + ", ".join(f"{s.category}:{s.kind}" for s in self.steps) + ">"

    @staticmethod
    def load(name, obj):
        """Loader of the profile domain (`_config.load_obj`): the parameters are already resolved into the steps"""
        return Profile(name, obj, params=_config.declared(obj))

def load(name, sync=None, **params):
    """Load a profile: `rp.profile.load("ieee802154/2450", sps=8)`. params: values for its "params".
    sync: per sync kind, the method and its settings, over the profile's defaults: `sync={"timing": {"method": "known"}}`"""
    file = _config.find("profile", name)
    if file is None:
        raise FileNotFoundError(f"profile/{name}: not found{_config.hint('profile', name, _config.ls('profile'))}")
    from .catalogue import check_from # (catalogue imports this module)
    resolved = _config.resolve_file(file, params, f"profile/{name}")
    check_from(resolved, f"profile/{name}")
    out = Profile(name, resolved, sync=sync, params=_config.declared(resolved))
    out.given, out._loaded = dict(params), True
    return out

def ls(blind=False):
    """The profiles there are: {family: [modes]}

    blind: only what the blind tools try (rp._config.ls): no definitions tagged "example", and only the selected tags (rp.select_tags)"""
    return _config.ls("profile", blind=blind)

DOMAIN = _config.register_domain("profile", {"profile": Profile.load})
