"""A chain (rpps.analysis.chain) on a file, for the page: the part of the file looked at, undo, and what is drawn

    w = Workbench("capture.cf32", dest="my_config", fs=4e6)
    w.search(); w.build()      # as any Chain: all of the looking and searching is its
    w.select(0, -60e3, 60e3, 0.2, 0.4)     # a box of the waterfall: that time of the file, that band
    w.undo()                   # the chain as it was before the last change; w.redo() again
    w.save("mine/downlink")    # an ordinary profile into `dest`
"""
import functools
import shlex
import threading
from pathlib import Path

import numpy as np

from .. import _cache, _config, _strings
from ..analysis import Region, chain, chain_steps
from ..analysis.chain import Kind
from . import figures, plots, settings, source

_s = _strings.of(__name__)

TRANSMIT_ONLY = set() # steps that only a transmitter takes (the receiving picker leaves them out)
FOUND = "found by search" # what the comment of a step a search added begins with
SYNC = ("find_period", "find_word") # the sync kinds that work on bits
ON = {"signal": (Kind.SAMPLES, Kind.SYMBOLS), "wave": (Kind.SAMPLES,), "symbol": (Kind.SYMBOLS,), "code": (Kind.BITS,),
      "link": (Kind.BITS,), "sync": (Kind.SAMPLES, Kind.SYMBOLS)} # the layers a category's steps work on (sync: `_on`)
DEFINITIONS = {("code", "fec"): ("fec", ("block", "conv", "words")), ("code", "scramble"): ("scramble", None),
               ("code", "interleave"): ("interleave", None), ("link", "crc"): ("crc", None), ("link", "framing"): ("frame", None),
               ("link", "header"): ("header", None), ("link", "compression"): ("compression", None),
               ("link", "encapsulation"): ("encapsulation", None),
               ("symbol", "constellation"): ("constellation", None)} # step -> (resource, folder) its "name" is looked up in
BY_NAME = ("constellation", "link") # resources and categories whose definitions go by their name alone

def _undoable(f):
    """A change of the chain `undo` takes back: what it was before, once for a change made of several"""
    @functools.wraps(f)
    def run(self, *a, **kw):
        if self._within:
            return f(self, *a, **kw)
        before = self._chain()
        self._within = True # (changes are one at a time: the views refuse others while `build` runs)
        try:
            return f(self, *a, **kw)
        finally:
            self._within = False
            if self._chain() != before:
                self._undo.append(before)
                del self._undo[:-settings.workbench.UNDO]
                self._redo.clear()
    return run

def _refuse(step):
    """ValueError for a step a browser may not add: "class" imports whatever it names"""
    def walk(v):
        if isinstance(v, dict):
            if "class" in v or "tx_class" in v or any(v.get(c) == "class" for c in chain_steps.CATEGORIES):
                raise ValueError(_s.a_class_step_runs_code_of())
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    if not isinstance(step, dict) or len([c for c in chain_steps.CATEGORIES if c in step]) != 1:
        raise ValueError(_s.a_step_names_one_of(join_chain_steps_categories=', '.join(chain_steps.CATEGORIES)))
    walk(step)

def _on(category, kind):
    if category == "sync" and kind in SYNC:
        return (Kind.SAMPLES, Kind.SYMBOLS, Kind.BITS) if kind == "drop" else (Kind.BITS,)
    return ON[category]

def _settings():
    """{(category, kind): {key: its form field}} from the profile schema (rpps.profile.schema): "title", "help",
    "types" (the JSON types it takes), "choices" and "required" (bool)"""
    from .. import profile
    out = {}
    for rule in profile.schema()["$defs"]["step"]["allOf"]:
        required = []
        if "allOf" in rule: # (a kind with required keys: the rule, then what it must have)
            rule, more = rule["allOf"]
            required = more["then"]["required"]
        (category, said), = rule["if"]["properties"].items()
        keys = out[category, said["const"]] = {}
        for name, v in rule["then"].get("properties", {}).items():
            if "title" not in v: # (what any step takes: "id", "comment", "message"...)
                continue
            types, choices = [], []
            for alt in v.get("anyOf", [{}]):
                if "enum" in alt:
                    if True in alt["enum"]:
                        types.append("boolean")
                    else:
                        choices, types = [str(c) for c in alt["enum"]], types + ["string"]
                elif "pattern" not in alt and alt.get("type") != "null" and "anyOf" not in alt: # (not "filled in at load")
                    types.append(alt.get("type", "any"))
            keys[name] = {"title": v["title"], "help": v.get("description", ""), "types": types or ["any"],
                          "choices": choices, "required": name in required, "tune": v.get("x-tune", False)}
    return out

def forms():
    """What a step of the workbench takes: {category: {kind: {"verb", "about" (a sentence), "receive" (False: only a transmitter takes it), "on": the layers it works on, "keys": {key: a form
    field (see `_settings`)}, "pick": the key a definition is picked by (or None), "names": its values}}}"""
    from ..profile import steps, title
    constellations = _names("constellation", None, "constellation")
    settings_ = _settings()
    def field(name, help="", types=("string",), choices=(), required=False):
        return {"title": title(name), "help": help, "types": list(types), "choices": list(choices), "required": required}
    out = {}
    for category, kinds in steps.kinds().items():
        if category not in chain_steps.CATEGORIES:
            continue
        for kind in kinds:
            if kind == "class":
                continue
            keys = dict(settings_.get((category, kind), {}))
            if "constellation" in keys:
                keys["constellation"] = {**keys["constellation"], "choices": constellations}
            if category == "sync" and (methods := steps.methods(kind)):
                keys["method"] = field("method", "how it is estimated", choices=methods)
            pick, names = None, []
            if (category, kind) == ("code", "line"):
                from ..code.line import NAMES
                pick, names = "name", list(NAMES)
            elif (category, kind) == ("wave", "shape"):
                pick, names = "pulse", _names("pulse", None, category)
            elif (category, kind) in DEFINITIONS:
                pick, names = "name", _names(*DEFINITIONS[category, kind], category)
            if pick:
                keys[pick] = {**keys.get(pick, field(pick)), "choices": names}
                if pick == "name":
                    keys[pick]["title"] = "Definition"
            out.setdefault(category, {})[kind] = {"verb": chain_steps.VERBS.get((category, kind), kind.replace("_", " ").capitalize()),
                                                  "about": chain_steps.ABOUT.get((category, kind), ""), "receive": (category, kind) not in TRANSMIT_ONLY,
                                                  "on": list(_on(category, kind)), "keys": keys, "pick": pick, "names": names}
    return out

_REACHED = {Kind.SAMPLES: "samples", Kind.SYMBOLS: "symbols", Kind.BITS: "bits"}
_TRY = {Kind.SAMPLES: "No symbol rate or modulation was found: try another signal of the capture, or a longer one.",
        Kind.SYMBOLS: "No mapping to bits was found: pick a constellation under Options, or check the symbol rate.",
        Kind.BITS: "No code, scrambler or framing was found. Try a raster at the frame length, or a longer capture."}

@_cache.cached("SMALL")
def usually(top=8):
    """What step usually comes after what, counted over the chains of every profile there is: {"category kind" of a step
    (or "" for the first of a chain): [["category kind" that follows it, how many chains have it], ...] most first}. A
    profile that does not load is left out"""
    from collections import Counter

    from ..profile import steps as step_kinds
    known = {category: set(kinds) for category, kinds in step_kinds.kinds().items() if category in chain_steps.CATEGORIES}
    follows = {}
    for name in profiles():
        try:
            steps = _config.load("profile", name).steps
        except Exception: # (one profile that fails to load is not the picker's to report)
            continue
        before = ""
        for step in steps:
            key = f"{step.category} {step.kind}"
            if step.kind == "class" or step.kind not in known.get(step.category, ()):
                continue
            follows.setdefault(before, Counter())[key] += 1
            before = key
    return {before: [[key, n] for key, n in counts.most_common(top)] for before, counts in follows.items()}

def profiles():
    """The profiles `Workbench.start_from` can be given: "family/mode", the shipped ones and your own"""
    return sorted(f"{family}/{mode}" for family, modes in _config.ls("profile").items() for mode in modes)

def _names(resource, folder, category):
    """The definitions of `resource`, written as a step of `category` writes them"""
    found = _config.ls(resource)
    if resource in BY_NAME or category in BY_NAME:
        return sorted(n for names in found.values() for n in names)
    out = [f"{c}/{n}" for c, names in found.items() for n in names]
    if folder is None:
        return sorted(out)
    return sorted(n.removeprefix(f + "/") for n in out for f in folder if n.startswith(f + "/")) # (fec: within block/, conv/, words/)

class Workbench(chain.Chain):
    """See rpps.ui.workbench. kind, format, fmt, fs, sps: what the file holds (rpps.ui.source.read)"""
    def __init__(self, path, format=None, dest=None, kind=None, fmt=None, fs=None, sps=None, read=None):
        self.path = Path(path)
        sps_given = sps is not None
        if read is None:
            read = source.read(self.path, kind, format, fmt, fs, sps)
        self.cf = source.center(self.path) # [Hz], where the input says one
        self.dest = None if dest is None else Path(dest)
        self._undo, self._redo, self._within = [], [], False
        self._tried = None # the last `show`: (the input, the steps then, the steps tried, found, the layer they gave)
        super().__init__(read)
        self._as_read = read # (before any cut)
        # the samples a symbol, where nothing said it (the default): until it is set, or a step is found that holds one
        self._bursts_found, self._finding = None, threading.Lock()
        self._assumed_sps = self.input.sps if not sps_given and self.input.kind == Kind.SAMPLES else None

    def fork(self):
        """Another workbench on the file as it was read (not as cut out since), with no steps: a second chain on it"""
        return Workbench(self.path, dest=self.dest, read=self._as_read)

    remove = _undoable(chain.Chain.remove)
    move = _undoable(chain.Chain.move)
    set_steps = _undoable(chain.Chain.set_steps)
    start_from = _undoable(chain.Chain.start_from)
    open_found = _undoable(chain.Chain.open_found)

    def show(self, step=None, found=None):
        """Try a step, or the i-th thing found, on the last layer: its layer is drawn (`state`'s last, "preview") until the
        chain changes; nothing of the chain does"""
        if found is not None:
            layer, steps = self.preview_found(found), self._found(found)["steps"]
        else:
            _refuse(step)
            layer, steps = self.preview(step), [step]
        self._tried = (self.input, list(self.steps), steps, found, layer)

    def unshow(self):
        self._tried = None

    @property
    def tried(self):
        """(the steps, which thing found, the layer) of the last `show`, while the chain is as it was"""
        if self._tried is None or self._tried[0] is not self.input or self._tried[1] != self.steps:
            return None
        return self._tried[2:]

    def drawn(self):
        """The layers there are to look at: the chain's, and the one being tried"""
        return self.layers if self.tried is None else [*self.layers, self.tried[2]]

    # what the search found is marked as found, in the step's own comment (a user's comment is left): the page shows it, and
    # a saved profile keeps it
    def _found_by_search(self, since, what=""):
        for step in self.steps[since:]:
            step.setdefault("comment", f"{FOUND}: {what}" if what else FOUND)

    @_undoable
    def apply(self, i):
        since, what = len(self.steps), (self._found(i).get("what") or "")
        super().apply(i)
        self._found_by_search(since, what)
        self._assumed_sps = None # (what a search found says the rate itself)

    @_undoable
    def build(self, mod=None, progress=None):
        since = len(self.steps)
        got = super().build(mod, progress)
        self._found_by_search(since)
        if len(self.steps) > since:
            self._assumed_sps = None
        end = self.layers[-1]
        if end["messages"] or end["bursts"]:
            return got
        if self.analog and end["rep"] == Kind.SAMPLES and len(self.steps) == since:
            return f"{got}. {'; '.join(self.analog)}"
        return f"{got}. Got as far as {_REACHED[end['rep']]}. {_TRY[end['rep']]}"

    @_undoable
    def add(self, *steps):
        for step in steps:
            _refuse(step)
        super().add(*steps)

    @_undoable
    def replace(self, k, step):
        _refuse(step)
        super().replace(k, step)

    @_undoable
    def set_source(self, fs=None, sps=None, start=None, seconds=None):
        """The file's sample rate (symbols: their rate), samples a symbol, and the part of it looked at (from `start`
        seconds, `seconds` long); every layer is made again"""
        with self.lock, self._whole():
            if self.input.kind == "bits":
                raise ValueError(_s.bits_have_no_sample_rate())
            Fs = self.input.Fs if fs is None else float(fs)
            sps_given = sps is not None and self.input.kind != Kind.SYMBOLS
            sps = self.input.sps if sps is None or self.input.kind == Kind.SYMBOLS else float(sps)
            if not 0 < Fs < np.inf or not 0 < sps < np.inf:
                raise ValueError(_s.the_sample_rate_and_the_samples())
            self.input.Fs, self.input.sps = Fs, sps
            if sps_given:
                self._assumed_sps = None
            if start is not None or seconds is not None:
                first = self.input.start if start is None else max(0, int(round(float(start)*Fs)))
                count = len(self.input.data) if seconds is None else int(round(float(seconds)*Fs))
                if first >= self.input.total or count < settings.workbench.SHORTEST:
                    raise ValueError(_s.the_file_holds_s_take_samples(input_total_fs=self.input.total / Fs, settings_workbench_shortest=settings.workbench.SHORTEST))
                was = self.input.start
                self.look_at((first, count))
                self.steps = self._follow(self.steps, was)
            self._rebuild(self.steps, anew=True)

    cut = _undoable(chain.Chain.cut)
    rotate = _undoable(chain.Chain.rotate)
    erase = _undoable(chain.Chain.erase)
    label = _undoable(chain.Chain.label)

    def _real(self, layer):
        y = self.layers[layer] if 0 <= layer < len(self.layers) else None
        if y is None or y["rep"] != Kind.SAMPLES:
            raise ValueError(_s.only_samples_are_sliced())
        return y

    def _demod(self, y, mode, sps):
        """The step that makes complex samples y real as `mode` reads them (slicer.MODES): "amplitude" (am) or
        "frequency" (fm, with the index its two tones give)"""
        from ..analysis.modulation import slicer
        x = y["data"][:settings.plots.POINTS*8]
        sps = float(sps or y["sps"] or settings.workbench.SPS)
        if mode == "amplitude":
            return {"wave": "am"}
        if mode == "frequency":
            return {"wave": "fm", "sps": round(sps, 6), "h": round(slicer.index(slicer.trace(x, "frequency", y["Fs"]), sps, y["Fs"]), 6)}
        raise ValueError(_s.amplitude_or_frequency_phase_is_read(mode=mode))

    @_undoable
    def demodulate(self, layer, mode, sps=None):
        """A step after `layer` (those that followed it are replaced) that makes its complex samples real, to slice by
        hand: "amplitude" (am) or "frequency" (fm, with the index its two tones give). -> what was done, in words"""
        y = self._real(layer)
        if not np.iscomplexobj(y["data"][:settings.plots.POINTS*8]):
            raise ValueError(_s.these_samples_are_real_already())
        step = self._demod(y, mode, sps)
        self.set_steps([*self.steps[:layer], step])
        return chain_steps.words(step)

    @_undoable
    def slice(self, layer, sps, offset, threshold, mode=None):
        """The steps that read bits off the real samples of `layer` as the slicer shows them (rpps.analysis.modulation.
        slicer.steps), in place of those that followed it. Of complex samples, `mode` ("amplitude" or "frequency", the
        trace that was sliced) is the demodulator that goes first. -> what was done, in words"""
        from ..analysis.modulation import slicer
        y = self._real(layer)
        sps, offset, threshold = float(sps), float(offset), float(threshold)
        if not sps >= 1:
            raise ValueError(_s.a_bit_takes_a_sample_at())
        ahead, turn = [], None
        if np.iscomplexobj(y["data"]) and mode == "differential":
            turn = slicer.bias(y["data"][:settings.plots.POINTS*8], sps) # (DPSK: each symbol against the one before, no level)
        elif np.iscomplexobj(y["data"]):
            if mode not in ("amplitude", "frequency"):
                raise ValueError(_s.choose_amplitude_frequency_or_differential_to())
            ahead = [self._demod(y, mode, sps)]
            # (the threshold is of the trace drawn: the demodulator's output has its own scale, found from the two)
            self.set_steps([*self.steps[:layer], *ahead])
            got, n = self.layers[layer + 1]["data"], settings.plots.POINTS*8
            drawn = slicer.trace(y["data"][:n], mode, y["Fs"])
            m = min(len(drawn), len(got))
            if m < 2 or not np.isrealobj(got):
                raise ValueError(_s.too_few_samples_to_slice())
            (a, b), *_ = np.linalg.lstsq(np.stack((drawn[:m], np.ones(m)), 1), np.asarray(got[:m], np.float64), rcond=None)
            threshold = float(a*threshold + b)
        # (positions are those of the samples drawn: from the part of the layer the page looked at, which is all of it)
        self.set_steps([*self.steps[:layer], *ahead, *slicer.steps(sps, offset, threshold, turn)])
        return (f"{chain_steps.words(ahead[0])}, " if ahead else "") + f"sliced at {sps:.6g} samples a bit from {offset:.6g}" + \
            (", each against the one before" if turn is not None else f", above {threshold:.4g}")

    def select(self, layer, f_low, f_high, t_low, t_high, whole=False):
        """A box dragged on a waterfall, cut out (`cut`): of layer's samples (whole: of the whole file's), f_low to
        f_high [Hz from the center], t_low to t_high as shares of what the waterfall showed. A box as wide, or as tall,
        as the plot leaves the band, or the time, as it is"""
        layer = 0 if whole else int(layer)
        if not 0 <= layer < len(self.layers) or self.layers[layer]["rep"] != "samples":
            raise ValueError(_s.only_samples_are_cut_out_of())
        Fs, i = self.layers[layer]["Fs"], self.input
        f_low, f_high = sorted((max(-Fs/2, float(f_low)), min(Fs/2, float(f_high))))
        t_low, t_high = sorted((max(0.0, float(t_low)), min(1.0, float(t_high))))
        if not f_high > f_low or not t_high > t_low:
            raise ValueError(_s.drag_a_box_with_a_width())
        band = (None, None) if f_high - f_low >= settings.workbench.WHOLE*Fs else (f_low, f_high)
        time = (None, None)
        if t_high - t_low < settings.workbench.WHOLE:
            begin, length = (0, i.total) if whole else (i.start, len(i.data))
            time = tuple((begin + t*length)/i.Fs for t in (t_low, t_high))
        return self.cut(Region(*band, *time), layer)

    def _chain(self):
        """What `undo` puts back: the steps, the file's rates and part, and the profile started from"""
        return list(self.steps), self.input.Fs, self.input.sps, self.base, self.span

    def _back(self, taken, kept):
        with self.lock:
            if not taken:
                return False
            steps, Fs, sps, base, span = taken.pop()
            kept.append(self._chain())
            anew = (Fs, sps, base, span) != (self.input.Fs, self.input.sps, self.base, self.span)
            self.look_at(span)
            self.input.Fs, self.input.sps, self.base = Fs, sps, base
            self._rebuild(steps, anew)
            return True

    def undo(self):
        """Take the last change of the chain back (False: there is none)"""
        return self._back(self._undo, self._redo)

    def redo(self):
        """Make the change `undo` took back again (False: there is none)"""
        return self._back(self._redo, self._undo)

    def save(self, ref, dest=None, overwrite=False):
        """Write the steps as the profile `ref` ("family/mode") in `dest` (None: the workbench's), with the definitions
        they guessed; an existing profile only if `overwrite`. -> the files"""
        return super().save(ref, self.dest if dest is None else dest, f"made in the rpps workbench from {self.path.name} ({self.input.kind})",
                            overwrite)

    def use(self, ref):
        """How to run the saved profile `ref`, as text"""
        i, folder = self.input, str(self.dest.resolve())
        if i.kind == "samples":
            sps = "" if self.base is not None else f" --sps {i.sps:g}"
            how = f"--fs {i.Fs:g}{sps}"
        else:
            how = f"--as {i.kind}"
        return f"rpps rx {ref} {shlex.quote(self.path.name)} {how} --config {shlex.quote(folder)} --messages"

    @staticmethod
    def _told(step, y):
        return {"step": step, "turned": chain_steps.turned(step), "rep": y["rep"], "count": int(len(y["data"])), "complex": np.iscomplexobj(y["data"]),
                "Fs": y["Fs"], "sps": y["sps"], "messages": len(y["messages"]), "words": y["words"], "error": y["error"], "note": y["note"],
                "bursts": y["bursts"]}

    def state(self):
        layers = [self._told(step, y) for step, y in zip([None, *self.steps], self.layers)]
        if self.tried is not None:
            steps, found, y = self.tried
            layers.append({**self._told(steps[-1], y), "preview": {"found": found, "steps": steps}})
        return {"file": self.path.name, "kind": self.input.kind, "undo": bool(self._undo), "redo": bool(self._redo),
                "start": self.input.start, "total": self.input.total, "cf": self.cf,
                "profile": None if self.base is None else self.base["ref"], "layers": layers, "found": self.found,
                "searching": self.searching, "mod": self.mod_of(self.steps),
                "assumed_sps": self._assumed_sps is not None and self.input.sps == self._assumed_sps,
                "dest": None if self.dest is None else str(self.dest)}

    def labels(self, layer, mod=None):
        """Where a constellation's points lie among a layer's symbols, and the bits each becomes: (its name, [[I, Q,
        "bits"], ...]). mod: the constellation; None: the demap step ahead, else the one the chain names. The turns and
        inversions between the layer and its demap step are taken into it: the bits are what the chain gives"""
        from .. import symbol
        from ..base.data import Data
        from ..profile import Profile
        x = self.drawn()[layer]["data"]
        if self.drawn()[layer]["rep"] != Kind.SYMBOLS or not np.iscomplexobj(x) or not len(x):
            return None, []
        ahead = self.steps[layer:]
        between = 0
        while between < len(ahead) and (chain_steps.turned(ahead[between]) is not None or ahead[between].get("signal") == "conjugate"):
            between += 1
        demap = ahead[between] if between < len(ahead) and ahead[between].get("symbol") == "constellation" else None
        if mod or demap is None:
            name = mod or self.mod_of(self.steps)
            demap = {"symbol": "constellation", **({"name": name} if _config.find("constellation", name) is not None
                                                   else {"shape": name})}
        name = demap.get("name") or demap.get("shape")
        points = np.asarray(symbol.load_or_generate(name).points, np.complex64).ravel()
        if len(points) > settings.plots.LABELS:
            return name, []
        steps = [dict(s) for s in (*ahead[:between], demap)]
        out = Profile("chain", {"steps": steps}).rx()(Data(points, sps=1, flush=True))
        bits = np.asarray(out.data).ravel() < 0
        if not len(bits) or len(bits) % len(points):
            return name, []
        # (drawn at the symbols' own level)
        at = points*(np.median(np.abs(x[:settings.plots.POINTS]))/max(float(np.median(np.abs(points))), 1e-12))
        return name, [[round(float(p.real), 5), round(float(p.imag), 5), "".join("1" if b else "0" for b in word)]
                      for p, word in zip(at, bits.reshape(len(points), -1))]

    def view(self, layer, plot, start=0, count=0, mod=None, opts=None):
        """Layer's data from `start` for a plot -> (what it is, the bytes). plot: "raster", "hex" or "table" (a layer of bits,
        packed, first bit the most significant), "spectrum", "waterfall", "iq" or "constellation" (rpps.ui.plots)"""
        Plot = plots.Plot
        if plot in figures.FIGURES:
            data = self._figure(layer, Plot(plot), int(start), int(count), opts or {})
            return {"layer": layer, "plot": plot, "Fs": self.drawn()[layer]["Fs"], "count": len(data)}, data
        read = {Plot.FILE: self._view_file, Plot.RASTER: self._view_bits, Plot.HEX: self._view_bits, Plot.TABLE: self._view_bits,
                Plot.SPECTRUM: self._view_spectrum, Plot.WATERFALL: self._view_waterfall,
                Plot.IQ: self._view_iq, Plot.CONSTELLATION: self._view_constellation,
                Plot.SLICER: self._view_slicer}.get(plot)
        if read is None:
            raise ValueError(_s.no_plot(plot=plot))
        takes = plot in (Plot.SLICER, Plot.SPECTRUM, Plot.WATERFALL)
        more, data = read(layer, start, count, mod, **({"opts": opts} if takes else {}))
        return {"layer": layer, "plot": plot, "Fs": self.drawn()[layer]["Fs"], **more}, data

    def _figure(self, layer, plot, start, count, opts):
        """The bytes of a plot that is a figure (rpps.ui.figures), of layer's data from `start` (count: of those that
        show a span, how much)"""
        y, s, P = self.drawn()[layer], settings.figures, plots.Plot
        x = y["data"]
        most = {Kind.SYMBOLS: s.SYMBOLS, Kind.SAMPLES: s.SAMPLES}.get(y["rep"], settings.workbench.BITS)
        source = (x,)
        if plot in (P.BURSTS, P.HOPS, P.TIME_PLAN, P.BURST_STATS):
            most = s.FILE
            i = self.input
            if layer == 0 and self.tried is None and i.kind == "samples" and i.total > len(x):
                x = i.at(i.start, min(i.total - i.start, most)) # (bursts are looked for further than the chain runs)
                source = (i, i.start, i.total)
        start = max(0, min(start, len(x)))
        x = x[start:start + (min(count, most) if count > 0 else most)] # (a long trace is thinned where it is drawn)
        if y["rep"] not in (Kind.SAMPLES, Kind.SYMBOLS):
            x = np.asarray(x, np.uint8)
        def points(name):
            from .. import symbol
            name = name or self.mod_of(self.steps)
            return np.asarray(symbol.load_or_generate(name).points, np.complex128).ravel()
        look = figures.Look(x, y["Fs"] or 0.0, y["sps"] or 0.0, opts, y["messages"], points,
                            tuple(forms().get("symbol", {}).get("constellation", {}).get("names", ())),
                            start=start, found=lambda find: self._bursts_kept((*source, start, len(x), y["Fs"]), find),
                            whole=y["data"][:s.SAMPLES] if y["rep"] == Kind.SAMPLES else None,
                            assumed=self._assumed_sps is not None and self.input.sps == self._assumed_sps)
        return figures.draw(plot, look)

    def _bursts_kept(self, key, find):
        """find()'s bursts, kept for as long as they are asked for of the same samples: several views show them"""
        with self._finding:
            had = self._bursts_found
            if had is None or len(had[0]) != len(key) or not all(a is b or (isinstance(a, (int, float)) and a == b) for a, b in zip(had[0], key)):
                had = self._bursts_found = (key, find())
            return had[1]

    def _soft(self, layer):
        """Layer's samples or symbols; none of a layer of bits"""
        y = self.drawn()[layer]
        return y["data"] if y["rep"] in (Kind.SAMPLES, Kind.SYMBOLS) else np.zeros(0, np.complex64)

    def _view_file(self, layer, start, count, mod):
        """The whole file's waterfall, whatever the layer"""
        i = self.input
        if i.kind != "samples":
            return {"rows": 0, "bins": 0, "count": 0}, b""
        more, data = plots.overview(i.at, i.total, i.Fs)
        span = (i.start/i.total, (i.start + len(i.data))/i.total) if i.total else (0, 0)
        return {**more, "Fs": i.Fs, "taken": span}, data

    def _view_bits(self, layer, start, count, mod):
        y = self.drawn()[layer]
        x = np.zeros(0, np.uint8) if y["rep"] in (Kind.SAMPLES, Kind.SYMBOLS) else y["data"]
        start = max(0, min(int(start), len(x)))
        bits = x[start:start + max(0, min(int(count), settings.workbench.VIEW))]
        return {"start": start, "count": int(len(bits)), "total": int(len(x))}, np.packbits(bits).tobytes()

    def _view_spectrum(self, layer, start, count, mod, opts=None, plot=plots.spectrum):
        x = self._soft(layer)
        band = (opts or {}).get("band")
        more = {"count": max(0, int(count))} if plot is plots.waterfall else {}
        return plot(x[max(0, min(int(start), len(x))):], self.drawn()[layer]["Fs"] or 1.0, band=band, **more)

    def _view_waterfall(self, layer, start, count, mod, opts=None):
        return self._view_spectrum(layer, start, count, mod, opts, plots.waterfall)

    def _view_iq(self, layer, start, count, mod):
        return plots.values(self._soft(layer), start, count)

    def _view_constellation(self, layer, start, count, mod):
        more, data = self._view_iq(layer, start, count, mod)
        if mod != "-": # ("-": without the bits)
            more["mod"], more["labels"] = self.labels(layer, mod)
        return more, data

    def _view_slicer(self, layer, start, count, mod, opts=None):
        y, o = self.drawn()[layer], opts or {}
        if y["rep"] != Kind.SAMPLES:
            return {"count": 0, "bits": 0}, b""
        number = lambda k: None if o.get(k) in (None, "") else float(o[k])
        return plots.sliced(y["data"], y["Fs"], number("sps") or y["sps"], start, count, o.get("mode"), number("offset"),
                            number("threshold"))

    def survey(self, layer, start=0):
        """The signals rp.analysis.survey finds in layer's samples from `start` (as a plot is drawn from there):
        [{"low", "high" [Hz from the center], "snr" [dB], "baud" (or None), "from", "to" (shares of the time shown it
        is on in: 0, 1 of one that does not stop)}], the strongest first"""
        from ..analysis import survey
        y = self.drawn()[layer]
        x = self._soft(layer)
        x = x[max(0, min(int(start), len(x))):]
        if y["rep"] != Kind.SAMPLES or not np.iscomplexobj(x) or len(x) < settings.workbench.SHORTEST:
            return []
        seconds = len(x)/y["Fs"]
        found = []
        steps = self.tried[0] if self.tried is not None and layer > len(self.steps) else self.steps[:layer]
        band = chain_steps.passband(steps, self.input.Fs) if self.input.Fs else None
        for s in sorted(survey(x, y["Fs"], band=band), key=lambda s: -(s.snr if s.snr is not None else s.height))[:settings.plots.BOXES]:
            t0, t1 = getattr(s, "t0", None), getattr(s, "t1", None)
            found.append({"low": float(s.lo), "high": float(s.hi), "snr": None if s.snr is None else float(s.snr),
                          "baud": None if s.baud_est is None else float(s.baud_est),
                          "from": 0.0 if t0 is None else max(0.0, float(t0)/seconds),
                          "to": 1.0 if t1 is None else min(1.0, float(t1)/seconds)})
        return found

    def messages(self, layer):
        return self.drawn()[layer]["messages"][:settings.workbench.MESSAGES]
