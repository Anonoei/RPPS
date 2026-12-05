"""Known-symbol layouts: which symbols of a frame are known beforehand, and their values

Pilot insertion and removal (`rp.symbol.Pilots`), the carrier phase from pilots (`rp.sync.PilotPhase`) and equalizer
training (`rp.sync.equalize.BlockLS`, `ProbeDFE`, `ProbeDemap`) read one description:

    L = rp.symbol.Layout([rp.symbol.Run(1440, 1 + 0j, n=36, every=1476)])     36 pilots after every 1440 data symbols
    L = rp.symbol.Layout([rp.symbol.Run(0, preamble), rp.symbol.Run(112, probe, every=48, count=3)], data=128)
    f = L.frame(k=0)             frame number k: f.total, f.known (bool), f.values (0 where data), f.blocks

A frame is its data symbols with **runs** of known symbols among them, each at a position of the frame (known symbols
counted). A run is put once (a preamble, a midamble, any number of them anywhere: they need no period), `count` times
`every` symbols apart, or, with `every` and no `count`, for as long as data follows it (so a frame of any length gets
them, and none ends it). The number of data symbols is the layout's `data`, or what the frame is given (a header says it).
Layouts may differ from frame to frame: `frames`, taken in turn.

As a definition (config/layout/<group>/<name>.json, `rp.symbol.load_layout("<group>/<name>")`):

    {"data": 128,                          data symbols a frame (left out: given when used)
     "value": [0.707, 0.707],              what runs without values of their own hold
     "runs": [{"at": 0, "n": 80, "phases": [0, 4, 4, 0], "order": 8},
              {"at": 112, "n": 16, "every": 48, "count": 3, "value": 1}],
     "frames": [{"runs": [...]}, ...],     instead of "runs": frame k uses frames[k modulo their number]
     "scramble": {"phases": [...], "order": 8}}    optional: M-PSK turns the data symbols are sent with, repeated along
                                           the symbols (from a frame's start; counted on through frames that follow one
                                           another). The equalizers use it (rpps.sync.equalize); `rp.symbol.Pilots`
                                           removes and inserts known symbols only

A run's values, one of ("n": its length, which listed values already say):

    "value": v                 every symbol v: a number, or [real, imaginary]
    "values": [v, ...]         one for each symbol
    "phases": [p, ...], "order": M            M-PSK symbols exp(2j pi p / M)
    "sequence": name           a sequence's (rpps.sequence), from its item "offset" (0), repeated if shorter; "args": its
                               parameters. Complex symbols (Zadoff-Chu) as they are; bits mapped by "constellation"
                               (a definition; none: 0 -> +1, 1 -> -1; "mapping": one of its maps, by name)

"scale": multiplies a run's values (a binary sequence sent as +-5); "rotate": degrees turns a run's values; "step": degrees turns symbol i of the run by i*step more (pi/2-BPSK: 90).
Phases and positions count symbols, so a layout does not depend on a rate.
"""
from typing import NamedTuple

import numpy as np

from .. import _config
from ..errors import ConfigError

class Run:
    """Known symbols at frame position `at`: `values` (an array: its symbols; one number: `n` of it), once, or `count`
    times `every` symbols apart (`every` without `count`: while data follows)"""
    def __init__(self, at, values, n=None, every=None, count=None):
        v = np.asarray(values, dtype=np.complex128)
        if v.ndim == 0:
            if n is None:
                raise ValueError("layout run: one value needs its length, n")
            v = np.full(int(n), complex(v))
        elif v.ndim != 1 or (n is not None and len(v) != int(n)):
            raise ValueError(f"layout run: {v.shape} values for a run of {n}")
        if not len(v) or int(at) < 0:
            raise ValueError("layout run: it holds at least one symbol, at a position >= 0")
        if every is None and count is not None:
            raise ValueError("layout run: `count` repeats a run `every` symbols: give `every`")
        if every is not None and int(every) <= len(v):
            raise ValueError(f"layout run: repeats {every} apart leave no data between runs of {len(v)}")
        if count is not None and int(count) < 1:
            raise ValueError("layout run: count is at least 1")
        self.at, self.values = int(at), v
        self.values.flags.writeable = False
        self.every = None if every is None else int(every)
        self.count = None if count is None else int(count)

    @property
    def n(self):
        return len(self.values)

    @property
    def open(self):
        """Repeated for as long as data follows"""
        return self.every is not None and self.count is None

    def __repr__(self):
        rep = "" if self.every is None else f" every {self.every}" + ("" if self.count is None else f" x{self.count}")
        return f"Run({self.n} at {self.at}{rep})"

class Frame(NamedTuple):
    """One frame of a layout: `total` symbols, `data` of them unknown; `known` (total,) bool; `values` (total,), the
    known symbols (0 where data); `blocks` ((start, values), ...) the runs in order"""
    total: int
    data: int
    known: np.ndarray
    values: np.ndarray
    blocks: tuple

    def place(self, i, x, turn=None):
        """Transmitting: the frame's symbols for its data symbols i .. i + len(x) - 1 (x), with the known symbols that go
        with them (those up to the next data symbol, or the frame's end; the leading ones with data symbol 0): (the
        frame position of the first, the symbols). turn: a function of frame positions giving what data symbols are
        turned by"""
        places = np.flatnonzero(~self.known)
        n = len(x)
        a = 0 if i == 0 else int(places[i])
        b = int(places[i + n]) if i + n < self.data else self.total
        y = self.values[a:b].astype(np.complex64)
        at = places[i:i + n]
        y[at - a] = x if turn is None else x*turn(at)
        return a, y

class Layout:
    """Where a frame's known symbols are (see the module). runs: `Run`s; frames: instead, a list of run lists taken in
    turn; data: data symbols a frame (None: given to `frame`); scramble: phasors the data symbols are sent turned by"""
    KEPT = 256 # frames remembered (a few lengths in a stream)

    def __init__(self, runs=None, data=None, frames=None, name="layout", scramble=None):
        if (runs is None) == (frames is None):
            raise ValueError("layout: `runs`, or `frames` (a list of run lists), one of the two")
        self.frames = tuple(tuple(r) for r in (frames if frames is not None else [runs]))
        if not self.frames:
            raise ValueError("layout: `frames` holds at least one frame")
        self.data = None if data is None else int(data)
        self.name = name
        self.scramble = None if scramble is None else np.asarray(scramble, np.complex128)
        if self.scramble is not None and (self.scramble.ndim != 1 or not len(self.scramble)):
            raise ValueError("layout: `scramble` is a list of phasors")
        self._kept = {}
        if self.data is not None:
            for k in range(self.cycle):
                self.frame(k)

    @property
    def cycle(self):
        """Frames before the layout comes round again"""
        return len(self.frames)

    def __repr__(self):
        return f"<Layout {self.name}: {self.data} data, {[list(f) for f in self.frames]}>"

    def frame(self, k=0, data=None):
        """Frame number k with `data` data symbols (None: the layout's)"""
        data = self.data if data is None else int(data)
        if data is None:
            raise ValueError(f"layout {self.name}: say how many data symbols a frame has (data)")
        key = (k % self.cycle, data)
        f = self._kept.get(key)
        if f is None:
            if len(self._kept) >= self.KEPT:
                self._kept.clear()
            f = self._kept[key] = self._make(self.frames[key[0]], data)
        return f

    def _make(self, runs, data):
        places = [] # (position, run)
        for r in runs:
            if not r.open:
                places += [(r.at + i*(r.every or 0), r) for i in range(r.count or 1)]
        fixed = sorted(places, key=lambda p: p[0])
        repeating = [[r.at, r] for r in runs if r.open]
        out, j, before, end = [], 0, 0, 0 # known symbols placed, and where the last run ends
        while True:
            nxt = min(repeating, key=lambda p: p[0], default=None)
            if nxt is not None and (j >= len(fixed) or nxt[0] < fixed[j][0]):
                if nxt[0] - before >= data: # No data follows it
                    repeating.remove(nxt)
                    continue
                at, r = nxt[0], nxt[1]
                nxt[0] += r.every
            elif j < len(fixed):
                at, r = fixed[j]
                j += 1
            else:
                break
            if at < end:
                raise ValueError(f"layout {self.name}: runs overlap at symbol {at}")
            out.append((at, r.values))
            before += r.n
            end = at + r.n
        total = data + before
        if end > total:
            raise ValueError(f"layout {self.name}: a run ends at symbol {end} of a frame of {total} ({data} of them data)")
        known = np.zeros(total, bool)
        values = np.zeros(total, np.complex128)
        for at, v in out:
            known[at:at + len(v)] = True
            values[at:at + len(v)] = v
        known.flags.writeable = values.flags.writeable = False
        return Frame(total, data, known, values, tuple(out))

    @staticmethod
    def load(name, obj):
        where = f"layout {name}"
        default = obj.get("value")
        def runs(specs):
            if not isinstance(specs, list):
                raise ConfigError(f"{where}: `runs` is a list")
            return [_run(s, default, f"{where} run {i}") for i, s in enumerate(specs)]
        if ("runs" in obj) == ("frames" in obj):
            raise ConfigError(f"{where}: needs `runs` or `frames`, one of the two")
        turn = obj.get("scramble")
        if turn is not None:
            if set(turn) != {"phases", "order"}:
                raise ConfigError(f"{where}: `scramble` is {{\"phases\": [...], \"order\": M}}")
            turn = np.exp(2j*np.pi*np.asarray(turn["phases"], dtype=float)/turn["order"])
        try:
            if "frames" in obj:
                return Layout(frames=[runs(f.get("runs")) for f in obj["frames"]], data=obj.get("data"), name=name,
                              scramble=turn)
            return Layout(runs(obj["runs"]), obj.get("data"), name=name, scramble=turn)
        except ValueError as e:
            raise ConfigError(str(e)) from None

_RUN_KEYS = {"at", "n", "every", "count", "value", "values", "phases", "order", "sequence", "offset", "args",
             "constellation", "mapping", "rotate", "step", "scale", "comment"}
_SOURCES = ("value", "values", "phases", "sequence")

def _number(v, where):
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return complex(v[0], v[1])
    if isinstance(v, (int, float, complex)):
        return complex(v)
    raise ConfigError(f"{where}: a value is a number or [real, imaginary], not {v!r}")

def _run(spec, default, where):
    if not isinstance(spec, dict) or "at" not in spec:
        raise ConfigError(f"{where}: a run is {{\"at\": position, ...}}")
    unknown = sorted(set(spec) - _RUN_KEYS)
    if unknown:
        raise ConfigError(f"{where}: no key {unknown} (have {sorted(_RUN_KEYS)})")
    src = [k for k in _SOURCES if k in spec]
    if not src and default is not None:
        src, spec = ["value"], {**spec, "value": default}
    if len(src) != 1:
        raise ConfigError(f"{where}: one of {_SOURCES} (or the layout's `value`), not {src}")
    src, n = src[0], spec.get("n")
    if src == "value":
        if n is None:
            raise ConfigError(f"{where}: one value needs the run's length, `n`")
        v = np.full(int(n), _number(spec["value"], where))
    elif src == "values":
        v = np.array([_number(x, where) for x in spec["values"]])
    elif src == "phases":
        if "order" not in spec:
            raise ConfigError(f"{where}: `phases` need their `order` (M of M-PSK)")
        v = np.exp(2j*np.pi*np.asarray(spec["phases"], dtype=float)/spec["order"])
    else:
        v = _sequence(spec, n, where)
    if n is not None and len(v) != int(n):
        raise ConfigError(f"{where}: {len(v)} values for a run of {n}")
    if "rotate" in spec or "step" in spec:
        v = v*np.exp(1j*np.deg2rad(spec.get("rotate", 0) + spec.get("step", 0)*np.arange(len(v))))
    if "scale" in spec:
        v = v*float(spec["scale"])
    return Run(spec["at"], v, every=spec.get("every"), count=spec.get("count"))

def _sequence(spec, n, where):
    from .. import sequence
    s = sequence.load(spec["sequence"], **spec.get("args", {}))
    off = int(spec.get("offset", 0))
    c = None
    if "constellation" in spec:
        from .serial import load
        c = load(spec["constellation"], spec.get("mapping"))
    if hasattr(s, "symbols"):
        seq = np.asarray(s.symbols, np.complex128)
        if c is not None:
            raise ConfigError(f"{where}: {spec['sequence']!r} is complex symbols, which take no constellation")
        n = len(seq) if n is None else int(n)
        return seq[(off + np.arange(n)) % len(seq)]
    bps = 1 if c is None else c.bits_per_symbol
    if hasattr(s, "value"): # A word: repeated if shorter than the run
        word = np.asarray(s.bits, bool)
        n = (len(word) - off*bps)//bps if n is None else int(n)
        bits = word[(off*bps + np.arange(n*bps)) % len(word)]
    elif callable(getattr(s, "bits", None)):
        if n is None:
            raise ConfigError(f"{where}: {spec['sequence']!r} has no length: give the run's, `n`")
        n = int(n)
        bits = np.asarray(s.bits((off + n)*bps), bool)[off*bps:]
    else:
        raise ConfigError(f"{where}: sequence {spec['sequence']!r} gives neither symbols nor bits")
    if c is None:
        return (1.0 - 2.0*bits).astype(np.complex128)
    return np.asarray(c.modulate(bits), np.complex128)

# ---- the keys these definitions take (rpps._config.Key), checked when one loads

_config.declare_definition("layout", {"data": "int data symbols a frame", "runs": "list known symbols' runs", "frames": "list layouts taken in turn",
    "value": "float|list what runs without values hold", "scramble": "dict the data's turns"})

DOMAIN = _config.register_domain("layout", {"layout": Layout.load})

def load_layout(ref, **params):
    """A layout: a definition's name (`load_layout("dvbs2/pilots")`, config/layout), a definition as a dict, or a `Layout`
    (given back)"""
    if isinstance(ref, Layout):
        return ref
    if isinstance(ref, dict):
        return _config.load_obj("layout", "inline", {"base": "layout", **ref}, params or None)
    return _config.load("layout", ref, params=params)
