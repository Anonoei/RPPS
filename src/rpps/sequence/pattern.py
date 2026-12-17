r"""Known patterns on a time-frequency grid: what a signal carries that a search looks for (rpps.sync.PatternSearch)

A pattern is a list of **segments**, each a known waveform at an offset from the pattern's start, with a weight. Each is
correlated coherently and their powers are added, so a pattern says what stays coherent: a Costas array as one segment or
a segment a tone, a spreading code a segment a period, a preamble one segment. Segments at one offset are alternatives
(whichever is sent adds its power: a symbol whose sync bit is known and whose data bit is not).

    {"base": "sequence", "type": "pattern", "rate": samples/s,
     "unit": 64,                 samples in one unit of "at", "length" and "period" (a symbol, a code period)
     "segments": [
        {"at": [0, 36, 72], "tones": [3, 1, 4, 0, 6, 5, 2]},       tones a unit each, one segment at every "at" listed;
                                                                   "spacing": cycles a unit between tone numbers (1)
        {"at": {"count": 8}, "chirp": 1},                          a linear chirp over the band in one unit (-1: down),
                                                                   "shift": samples advanced cyclically, "samples": cut
        {"at": {"count": 10}, "sequence": "gps_ca", "args": {"prn": 3}, "sps": 2},    a sequence's chips, `sps` samples
                                                                   each (a recurrence, which runs on for ever, with
                                                                   "chips": how many, a 1 bit is -1);
                                                                   "secondary": [1, -1, ...] copies of it, signed,
                                                                   as one segment (a secondary code: coherent over it);
                                                                   "subcarrier": c, a square wave of c cycles a chip
                                                                   (sine phase) on every chip: BOC(1,1) is 1 (`sps` 2 or more);
                                                                   {"cycles": 1, "alt": 6, "period": 33, "at": [0, 4, 6, 29]}:
                                                                   `alt` cycles on the chips whose index modulo `period` is in
                                                                   `at` (a time-multiplexed BOC, GPS L1C's pilot), else `cycles`
        {"at": 0, "waveform": [1, [0, 1], ...], "weight": 2}],     samples written out
     "length": 79,               units the whole frame takes (default: up to the last segment's end)
     "data": [{"at": {"from": 7, "count": 1}, "length": 29}, ...],  where the frame's data is: what a search hands on;
                                 "shift": cycles a unit its tones sit above 0 there (taken off: a known tone offset)
     "period": 1,                units after which a continuous pattern repeats (a spreading code)
     "present": 0.5,             the share of the segments' weight a signal is in (alternatives: 0.5 for one of two)
     "guard": {"time": units, "freq": cycles a unit, "ratio": r}}   see rpps.sync.PatternSearch

"at" is a number, a list of numbers, or {"from": 0, "count": n, "step": 1}. Offsets are rounded to samples.
"""
import numpy as np

from .. import _strings
from ..errors import ConfigError
from .recurrence import Recurrence
from .waveforms import _sample, chirp
from .word import Word

_s = _strings.of(__name__)


class Pattern:
    """A known pattern: `segments` [(at, waveform index, weight)] over `waves` (the distinct waveforms), offsets in samples

    segments: (at, waveform) or (at, waveform, weight) tuples. length: samples of the whole frame (default: the last
    segment's end). data: [(at, samples, shift)] spans of it that carry data, shift in cycles a sample. rate: samples/s.
    period: samples after which a continuous pattern repeats. present: see the module. guard: {"time": samples,
    "freq": cycles a sample, "ratio": r}, any of them.

        p = rp.sequence.Pattern([(0, preamble)])                     # an ordinary preamble
        p = rp.sequence.Pattern.code(rp.sequence.load("gps_ca", prn=3), sps=2, periods=10)
    """
    def __init__(self, segments, length=None, data=None, rate=None, period=None, present=1.0, guard=None, name="pattern"):
        if not segments:
            raise ValueError(_s.a_pattern_needs_a_segment(name=name))
        waves, keys, out = [], {}, []
        for seg in segments:
            at, w = int(seg[0]), np.asarray(seg[1]).astype(np.complex128).reshape(-1)
            weight = float(seg[2]) if len(seg) > 2 else 1.0
            if at < 0 or not len(w) or not np.any(w) or weight <= 0:
                raise ValueError(_s.a_segment_is_at_0_or(name=name))
            key = w.tobytes()
            if key not in keys:
                keys[key] = len(waves)
                waves.append(w)
            out.append((at, keys[key], weight))
        self.name, self.segments, self.waves = name, out, waves
        self.span = max(at + len(waves[u]) for at, u, _ in out)
        self.length = int(length) if length is not None else self.span
        self.data = None if data is None else sorted((int(a), int(n), float(s)) for a, n, s in data)
        if self.data is not None and any(a < 0 or n < 1 or a + n > self.length for a, n, _ in self.data):
            raise ValueError(_s.data_spans_lie_in_the_frame(name=name, length=self.length))
        self.rate = None if rate is None else float(rate)
        self.period = None if period is None else int(period)
        if self.period is not None and self.period < 1:
            raise ValueError(_s.a_period_is_a_sample_or(name=name))
        self.present = float(present)
        if not 0 < self.present <= 1:
            raise ValueError(_s.present_is_a_share_above(name=name))
        self.guard = dict(guard or {})
        if set(self.guard) - {"time", "freq", "ratio"}:
            raise ValueError(_s.guard_takes_time_freq_and_ratio(name=name))

    @property
    def data_length(self):
        """Samples of the data spans together (the frame's length without any)"""
        return self.length if self.data is None else sum(n for _, n, _ in self.data)

    def __repr__(self):
        return f"<Pattern {self.name}: {len(self.segments)} segment(s) of {len(self.waves)} waveform(s) over {self.span}>"

    @classmethod
    def code(cls, code, sps=1, index=0, periods=1, secondary=None, **kw):
        """A continuous spreading code: `periods` periods of sequence `index` of `code` (a rp.sequence.Code or Waveforms),
        a segment each, `sps` samples a chip. secondary: signs of a secondary code, a period each: one coherent segment
        of the whole secondary code, repeated `periods` times"""
        w = np.repeat(np.asarray(code[index]), int(sps))
        if secondary is not None:
            w = (np.asarray(secondary, float)[:, None]*w[None, :]).reshape(-1)
        rate = None if code.rate is None else code.rate*int(sps)
        kw.setdefault("name", code.name)
        return cls([(k*len(w), w) for k in range(int(periods))], rate=rate, period=len(w), **kw)

    def waveform(self):
        """The segments alone, each at its offset (added where they overlap), over the frame's length: what a signal
        carrying only the pattern looks like"""
        out = np.zeros(max(self.length, self.span), np.complex128)
        for at, u, _ in self.segments:
            out[at:at + len(self.waves[u])] += self.waves[u]
        return out

    def frame(self, data):
        """The frame's samples carrying `data` (`data_length` samples): the data in its spans, each moved to its shift,
        and the segments added where no data span lies (a segment under one is part of that data)"""
        data = np.asarray(data).astype(np.complex128).reshape(-1)
        if len(data) != self.data_length:
            raise ValueError(_s.a_frame_carries_samples_of_data(name=self.name, data_length=self.data_length, len_data=len(data)))
        if self.data is None:
            return data
        out, covered = np.zeros(self.length, np.complex128), np.zeros(self.length, bool)
        i = 0
        for a, n, shift in self.data:
            out[a:a + n] += data[i:i + n]*np.exp(2j*np.pi*shift*np.arange(n))
            covered[a:a + n] = True
            i += n
        for at, u, _ in self.segments:
            w = self.waves[u]
            if at + len(w) <= self.length and not covered[at:at + len(w)].any():
                out[at:at + len(w)] += w
        return out

    @staticmethod
    def load(name, obj):
        """A "pattern" definition (see the module)"""
        try:
            return _load(name, obj)
        except KeyError as e:
            raise ConfigError(_s.sequence_a_pattern_needs(name=name, e_args=e.args[0])) from None
        except (ValueError, TypeError) as e:
            raise ConfigError(_s.sequence(name=name, e=e)) from None


def _positions(at):
    if isinstance(at, dict):
        start, step = at.get("from", 0), at.get("step", 1)
        return [start + step*k for k in range(int(at["count"]))]
    return list(at) if isinstance(at, (list, tuple)) else [at]

def _wave(spec, unit):
    kinds = [k for k in ("tones", "chirp", "sequence", "waveform") if k in spec]
    if len(kinds) != 1:
        raise ValueError(_s.a_segment_is_one_of_tones(kinds=kinds))
    kind = kinds[0]
    if kind == "tones":
        n = np.arange(unit)
        spacing = spec.get("spacing", 1.0)
        return np.concatenate([np.exp(2j*np.pi*t*spacing*n/unit) for t in spec["tones"]])
    if kind == "chirp":
        if spec["chirp"] not in (1, -1):
            raise ValueError(_s.chirp_is_1_up_or())
        w = np.roll(chirp(unit), -int(spec.get("shift", 0)))
        if spec["chirp"] < 0:
            w = np.conj(w)
        return w[:int(spec.get("samples", unit))]
    if kind == "sequence":
        from . import load
        s = load(spec["sequence"], **spec.get("args", {}))
        if hasattr(s, "symbols"): # A Zadoff-Chu sequence
            w = s.symbols
        elif hasattr(s, "waveforms"): # A chip code or a waveform set: one of its entries
            w = s[spec.get("index", 0)]
        elif isinstance(s, Word):
            w = 1.0 - 2.0*s.bits
        elif isinstance(s, Recurrence):
            if int(spec.get("chips", 0)) < 1:
                raise ValueError(_s.sequence_is_a_recurrence_chips_says(spec_sequence=spec['sequence']))
            w = 1.0 - 2.0*s.bits(int(spec["chips"]), int(spec.get("from", 0)))
        else:
            raise ValueError(_s.sequence_has_no_samples_a_code(spec_sequence=spec['sequence']))
        sps = int(spec.get("sps", 1))
        w = np.repeat(np.asarray(w), sps)
        if "subcarrier" in spec:
            sub = spec["subcarrier"]
            if isinstance(sub, dict):
                bad = set(sub) - {"cycles", "alt", "period", "at"}
                if bad or not {"cycles", "alt", "period", "at"} <= set(sub):
                    raise ValueError(_s.a_time_multiplexed_subcarrier_is_cycles(sorted_sub=sorted(sub)))
                base, alt = float(sub["cycles"]), float(sub["alt"])
                chips = np.arange(len(w)//sps)
                use = np.isin(chips % int(sub["period"]), list(sub["at"]))
                cycles = np.where(use, alt, base)
            else:
                base = alt = None
                cycles = np.full(len(w)//sps, float(sub))
            if cycles.min() <= 0 or sps < 2*cycles.max():
                raise ValueError(_s.a_subcarrier_of_cycles_a_chip(cycles_max=cycles.max(), cycles_max_2=2 * cycles.max(), sps=sps))
            phase = (np.arange(sps) + 0.5)/sps
            w = w*np.where(np.sin(2*np.pi*cycles[:, None]*phase[None, :]) >= 0, 1.0, -1.0).reshape(-1)
        if "secondary" in spec:
            w = (np.asarray(spec["secondary"], float)[:, None]*w[None, :]).reshape(-1)
        return w
    return np.array([_sample(v) for v in spec["waveform"]])

def _load(name, obj):
    unit = int(obj.get("unit", 1))
    if unit < 1:
        raise ValueError(_s.unit_is_a_sample_or_more())
    pos = lambda v: int(round(v*unit))
    segments = []
    for spec in obj["segments"]:
        unknown = set(spec) - {"at", "tones", "spacing", "chirp", "shift", "samples", "sequence", "args", "sps", "index",
                               "chips", "from", "secondary", "subcarrier", "waveform", "weight"}
        if unknown:
            raise ValueError(_s.a_segment_takes_no(sorted_unknown=sorted(unknown)))
        w = _wave(spec, unit)
        segments += [(pos(a), w, spec.get("weight", 1.0)) for a in _positions(spec.get("at", 0))]
    data = None
    if obj.get("data") is not None:
        data = [(pos(a), pos(d.get("length", 1)), d.get("shift", 0.0)/unit)
                for d in obj["data"] for a in _positions(d["at"])]
    guard = dict(obj.get("guard") or {})
    if "time" in guard:
        guard["time"] = pos(guard["time"])
    if "freq" in guard:
        guard["freq"] = guard["freq"]/unit
    opt = lambda k: None if obj.get(k) is None else pos(obj[k])
    return Pattern(segments, opt("length"), data, obj.get("rate"), opt("period"), obj.get("present", 1.0), guard, name)
