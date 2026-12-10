"""A chain (rpps.analysis.chain) on a file, for the page: the part of the file looked at, undo, and what is drawn

    w = Workbench("capture.cf32", dest="my_config", fs=4e6)
    w.search(); w.build()      # as any Chain: all of the looking and searching is its
    w.select(0, -60e3, 60e3, 0.2, 0.4)     # a box of the waterfall: that time of the file, that band
    w.undo()                   # the chain as it was before the last change; w.redo() again
    w.save("mine/downlink")    # an ordinary profile into `dest`
"""
import functools
import shlex
from pathlib import Path

import numpy as np

from .. import _config
from ..analysis import Region, chain
from ..analysis.chain import Kind
from . import plots, settings, source

SYNC = ("align", "delimit", "skip") # the sync kinds that work on bits
ON = {"signal": (Kind.SAMPLES, Kind.SYMBOLS), "wave": (Kind.SAMPLES,), "symbol": (Kind.SYMBOLS,), "code": (Kind.BITS,),
      "link": (Kind.BITS,), "sync": (Kind.SAMPLES, Kind.SYMBOLS)} # the layers a category's steps work on (sync: `_on`)
DEFINITIONS = {("code", "block"): ("fec", "block"), ("code", "conv"): ("fec", "conv"), ("code", "scramble"): ("scramble", None),
               ("code", "interleave"): ("interleave", None), ("link", "crc"): ("crc", None), ("link", "frame"): ("frame", None),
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
            if "class" in v or "tx_class" in v or any(v.get(c) == "class" for c in chain.CATEGORIES):
                raise ValueError('a "class" step runs code of its own: write it into a profile yourself')
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    if not isinstance(step, dict) or len([c for c in chain.CATEGORIES if c in step]) != 1:
        raise ValueError(f"a step names one of {', '.join(chain.CATEGORIES)}")
    walk(step)

def _on(category, kind):
    if category == "sync" and kind in SYNC:
        return (Kind.SAMPLES, Kind.SYMBOLS, Kind.BITS) if kind == "skip" else (Kind.BITS,)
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
                          "choices": choices, "required": name in required}
    return out

def forms():
    """What a step of the workbench takes: {category: {kind: {"verb", "on": the layers it works on, "keys": {key: a form
    field (see `_settings`)}, "pick": the key a definition is picked by (or None), "names": its values}}}"""
    from ..profile import steps, title
    constellations = _names("constellation", None, "constellation")
    settings_ = _settings()
    def field(name, help="", types=("string",), choices=(), required=False):
        return {"title": title(name), "help": help, "types": list(types), "choices": list(choices), "required": required}
    out = {}
    for category, kinds in steps.kinds().items():
        if category not in chain.CATEGORIES:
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
            out.setdefault(category, {})[kind] = {"verb": chain.VERBS.get((category, kind), kind.replace("_", " ").capitalize()),
                                                  "on": list(_on(category, kind)), "keys": keys, "pick": pick, "names": names}
    return out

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
    return sorted(n.removeprefix(folder + "/") for n in out if n.startswith(folder + "/")) # (fec: within block/ or conv/)

class Workbench(chain.Chain):
    """See rpps.ui.workbench. kind, format, fmt, fs, sps: what the file holds (rpps.ui.source.read)"""
    def __init__(self, path, format=None, dest=None, kind=None, fmt=None, fs=None, sps=None):
        self.path = Path(path)
        read = source.read(self.path, kind, format, fmt, fs, sps)
        self.dest = None if dest is None else Path(dest)
        self._undo, self._redo, self._within = [], [], False
        super().__init__(read)

    remove = _undoable(chain.Chain.remove)
    move = _undoable(chain.Chain.move)
    apply = _undoable(chain.Chain.apply)
    build = _undoable(chain.Chain.build)
    start_from = _undoable(chain.Chain.start_from)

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
                raise ValueError("bits have no sample rate")
            Fs = self.input.Fs if fs is None else float(fs)
            sps = self.input.sps if sps is None or self.input.kind == Kind.SYMBOLS else float(sps)
            if not 0 < Fs < np.inf or not 0 < sps < np.inf:
                raise ValueError("the sample rate and the samples a symbol are above 0")
            self.input.Fs, self.input.sps = Fs, sps
            if start is not None or seconds is not None:
                first = self.input.start if start is None else max(0, int(round(float(start)*Fs)))
                count = len(self.input.data) if seconds is None else int(round(float(seconds)*Fs))
                if first >= self.input.total or count < settings.workbench.SHORTEST:
                    raise ValueError(f"the file holds {self.input.total/Fs:g} s: take {settings.workbench.SHORTEST} samples or more of it")
                self.look_at((first, count))
            self._rebuild(self.steps, anew=True)

    cut = _undoable(chain.Chain.cut)
    rotate = _undoable(chain.Chain.rotate)

    def select(self, layer, f_low, f_high, t_low, t_high, whole=False):
        """A box dragged on a waterfall, cut out (`cut`): of layer's samples (whole: of the whole file's), f_low to
        f_high [Hz from the centre], t_low to t_high as shares of what the waterfall showed. A box as wide, or as tall,
        as the plot leaves the band, or the time, as it is"""
        layer = 0 if whole else int(layer)
        if not 0 <= layer < len(self.layers) or self.layers[layer]["rep"] != "samples":
            raise ValueError("only samples are cut out of a waterfall")
        Fs, i = self.layers[layer]["Fs"], self.input
        f_low, f_high = sorted((max(-Fs/2, float(f_low)), min(Fs/2, float(f_high))))
        t_low, t_high = sorted((max(0.0, float(t_low)), min(1.0, float(t_high))))
        if not f_high > f_low or not t_high > t_low:
            raise ValueError("drag a box with a width and a height")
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

    def save(self, ref):
        """Write the steps as the profile `ref` ("family/mode") in `dest`, with the definitions they guessed. -> the files"""
        return super().save(ref, self.dest, f"made in the rpps workbench from {self.path.name} ({self.input.kind})")

    def use(self, ref):
        """How to run the saved profile `ref`, as text"""
        i, folder = self.input, str(self.dest.resolve())
        if i.kind == "samples":
            sps = "" if self.base is not None else f" --sps {i.sps:g}"
            how = f"--fs {i.Fs:g}{sps}"
        else:
            how = f"--as {i.kind}"
        return f"rpps rx {ref} {shlex.quote(self.path.name)} {how} --config {shlex.quote(folder)} --messages"

    def state(self):
        layers = [{"step": step, "turned": chain.turned(step), "rep": y["rep"], "count": int(len(y["data"])), "complex": np.iscomplexobj(y["data"]),
                   "Fs": y["Fs"], "sps": y["sps"], "messages": len(y["messages"]), "words": y["words"], "error": y["error"], "note": y["note"],
                   "bursts": y["bursts"]}
                  for step, y in zip([None, *self.steps], self.layers)]
        return {"file": self.path.name, "kind": self.input.kind, "undo": bool(self._undo), "redo": bool(self._redo),
                "start": self.input.start, "total": self.input.total,
                "profile": None if self.base is None else self.base["ref"], "layers": layers, "found": self.found,
                "searching": self.searching, "mod": self.mod_of(self.steps), "dest": None if self.dest is None else str(self.dest)}

    def labels(self, layer, mod=None):
        """Where a constellation's points lie among a layer's symbols, and the bits each becomes: (its name, [[I, Q,
        "bits"], ...]). mod: the constellation; None: the demap step ahead, else the one the chain names. The turns and
        inversions between the layer and its demap step are taken into it: the bits are what the chain gives"""
        from .. import symbol
        from ..base.data import Data
        from ..profile import Profile
        x = self.layers[layer]["data"]
        if self.layers[layer]["rep"] != Kind.SYMBOLS or not np.iscomplexobj(x) or not len(x):
            return None, []
        ahead = self.steps[layer:]
        between = 0
        while between < len(ahead) and (ahead[between].get("symbol") == "turn" or ahead[between].get("signal") == "conjugate"):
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

    def view(self, layer, plot, start=0, count=0, mod=None):
        """Layer's data from `start` for a plot -> (what it is, the bytes). plot: "raster" or "hex" (a layer of bits,
        packed, first bit the most significant), "spectrum", "waterfall", "iq" or "constellation" (rpps.ui.plots)"""
        Plot = plots.Plot
        read = {Plot.FILE: self._view_file, Plot.RASTER: self._view_bits, Plot.HEX: self._view_bits,
                Plot.SPECTRUM: self._view_spectrum, Plot.WATERFALL: self._view_waterfall,
                Plot.IQ: self._view_iq, Plot.CONSTELLATION: self._view_constellation}.get(plot)
        if read is None:
            raise ValueError(f"no plot {plot!r}")
        more, data = read(layer, start, count, mod)
        return {"layer": layer, "plot": plot, "Fs": self.layers[layer]["Fs"], **more}, data

    def _soft(self, layer):
        """Layer's samples or symbols; none of a layer of bits"""
        y = self.layers[layer]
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
        y = self.layers[layer]
        x = np.zeros(0, np.uint8) if y["rep"] in (Kind.SAMPLES, Kind.SYMBOLS) else y["data"]
        start = max(0, min(int(start), len(x)))
        bits = x[start:start + max(0, min(int(count), settings.workbench.VIEW))]
        return {"start": start, "count": int(len(bits)), "total": int(len(x))}, np.packbits(bits).tobytes()

    def _view_spectrum(self, layer, start, count, mod, plot=plots.spectrum):
        x = self._soft(layer)
        return plot(x[max(0, min(int(start), len(x))):], self.layers[layer]["Fs"] or 1.0)

    def _view_waterfall(self, layer, start, count, mod):
        return self._view_spectrum(layer, start, count, mod, plots.waterfall)

    def _view_iq(self, layer, start, count, mod):
        return plots.values(self._soft(layer), start, count)

    def _view_constellation(self, layer, start, count, mod):
        more, data = self._view_iq(layer, start, count, mod)
        if mod != "-": # ("-": without the bits)
            more["mod"], more["labels"] = self.labels(layer, mod)
        return more, data

    def messages(self, layer):
        return self.layers[layer]["messages"][:settings.workbench.MESSAGES]
