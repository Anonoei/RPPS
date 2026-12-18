"""The sequence resource: bit and chip sequences, config/sequence/<type>/<name>.json

One engine for every operator that uses a known sequence: a scrambler XORs one in (`rp.code.scram`), a spreader multiplies
by one (`rp.symbol.Spread`), a keying picks one of a set per symbol (`rp.symbol.Keying`), a phase scrambler turns symbols by one (`rp.symbol.PhaseScramble`), a code-phase search looks
for one (`rp.sync.PatternSearch`).

    rp.sequence.load("lte_gold", c_init=77).bits(100)       a Recurrence: 0/1 bits from any position
    rp.sequence.load("gps_ca", prn=1).chips                 a Code: (count, length) of +/-1
    rp.sequence.tones(8, 8), rp.sequence.walsh(64)          a Waveforms: (count, length), real or complex

A config/sequence/<group>/<name>.json is one of:

    {"type": "recurrence", "sequences": [...], "skip": 1600}      see rpps.sequence.recurrence
    {"type": "chips" | "set" | "gold", ...}                       see rpps.sequence.code
    {"type": "waveforms" | "tones" | "cyclic" | "walsh" | "phased", ...}   a set of waveforms: rpps.sequence.waveforms
    {"type": "word", "word": "0x1ACFFC1D", "bits": 32}          a fixed word (sync marker, access address): rpps.sequence.word
    {"type": "zc", "root": 25, "length": 63, "shift": 0}       a Zadoff-Chu sequence: `.symbols` (complex)
    {"type": "compose", "parts": {...}, "symbols": "expr"}     a complex sequence from others by an expression: the
                                                                   synchronization signals (rpps.sequence.compose)
    {"type": "pattern", "segments": [...]}                    known waveforms on a time-frequency grid that a search
                                                                   looks for (rpps.sequence.pattern): a Pattern
    {"type": "repeated", "n_fft": 1024, "copies": [...]}        a preamble of frequency-shifted repetitions that carries
                                                                   signaling (rpps.sequence.repeated): a Repeated
Complex sequences are computed: `rp.sequence.zadoff_chu(u, N, shift)` (rpps.sequence.zc), the CAZAC roots of LTE and NR
(PSS, PRACH, SRS, uplink DM-RS); a "zc" definition names one, as a preamble a profile's `sync find_word` step finds.
Any value can be a load-time parameter ("params", then {"param": ...} / {"expr": ...}). Chip rates are in "rate" (chips/s).
"""
from .. import _config, _strings
from ..errors import ConfigError
from . import lfsr
from .code import LOADERS as _CODES
from .code import Code
from .compose import Composed
from .pattern import Pattern
from .recurrence import Recurrence
from .repeated import Repeated
from .waveforms import LOADERS as _SETS
from .waveforms import Waveforms, chirp, cyclic, phased, tones, walsh
from .word import Word
from .zc import ZadoffChu, zadoff_chu

_s = _strings.of(__name__)

def _load(name, obj):
    t = obj.get("type")
    if t == "recurrence":
        return Recurrence.load(name, obj)
    if t in _CODES:
        return _CODES[t](name, obj)
    if t in _SETS:
        return _SETS[t](name, obj)
    if t == "word":
        return Word.load(name, obj)
    if t == "zc":
        return ZadoffChu.load(name, obj)
    if t == "compose":
        return Composed.load(name, obj)
    if t == "pattern":
        return Pattern.load(name, obj)
    if t == "repeated":
        return Repeated.load(name, obj)
    raise ConfigError(_s.sequence_no_type_have_recurrence_word(name=name, t=t, join_codes_sets=', '.join([*_CODES, *_SETS])))

# ---- the keys these definitions take (rpps._config.Key), checked when one loads

_SET = {"rate": "float chips a second", "rotate": "float|list degrees", "map": "str|list how values become symbols",
    "bit_order": "str{msb,lsb} a symbol's bits", "one": "int|float the value of a 1"}

_config.declare_definition("sequence", {"sequences": "list! recurrences", "skip": "int bits left out at the start", "group": "int outputs reversed within each group of this many"}, "recurrence")
_config.declare_definition("sequence", {"root": "int! the root", "length": "int! the length", "shift": "int cyclically advanced by",
    "drop": "int an element left out"}, "zc")
_config.declare_definition("sequence", {"length": "int! values", "symbols": "str the expression", "parts": "dict binary sequences the expression uses",
    "values": "dict the numbers it uses", "let": "dict names worked out in order",
    "imag": "str the quadrature part's expression", "bits": "str instead of symbols: the bits, for words a frame counter runs through"}, "compose")
_config.declare_definition("sequence", {"word": "int|str! the word", "bits": "int its length", "order": "str{msb,lsb} bit order"}, "word")
_config.declare_definition("sequence", {**_SET, "chips": "str|list! the chips"}, "chips")
_config.declare_definition("sequence", {**_SET, "sequences": "list! the waveforms"}, "set")
_config.declare_definition("sequence", {**_SET, "chips": "list! the code", "phases": "list! the phases", "offsets": "list the offsets"}, "phased")
_config.declare_definition("sequence", {**_SET, "count": "int! waveforms", "first": "int the first", "spacing": "int|float apart",
    "length": "int chips"}, "tones")
_config.declare_definition("sequence", {**_SET, "first": "int the first", "length": "int chips", "shifted": "str|list shifted copies",
    "step": "int|float a shift", "count": "int how many"}, "cyclic")
_config.declare_definition("sequence", {**_SET, "sequences": "list! the codes", "select": "dict the code of each value", "length": "int! chips"}, "gold")
_config.declare_definition("sequence", {**_SET, "prime": "int! the length before the expansion (a prime)", "expansion": "str bits inserted",
    "select": "dict! the shift and insertion point of each value: {stages, table: {value: [w, p]}}"}, "weil")
_config.declare_definition("sequence", {**_SET, "sf": "int! the spreading factor (a power of two)", "k": "int the code number (0 to sf - 1)"}, "ovsf")
_config.declare_definition("sequence", {"segments": "list! the pattern's parts", "unit": "int|float samples or chips a unit", "rate": "float units a second",
    "data": "list where data goes", "guard": "dict guard bands", "length": "float units a frame",
    "period": "int it repeats", "present": "float share present"}, "pattern")
_config.declare_definition("sequence", {"carriers": "list! the carriers", "copies": "list! the shifted repetitions", "fields": "list what it signals",
    "length": "int! samples", "main": "int the main part", "n_fft": "int! FFT size", "scramble": "str its scrambler"}, "repeated")

DOMAIN = _config.register_domain("sequence", {"sequence": _load})

def ls():
    """The sequences there are: {type folder: [names]}"""
    return _config.ls("sequence")

def init(name, obj):
    """A sequence from a definition object"""
    return _config.load_obj("sequence", name, obj)

def load(name, **params):
    """Load a sequence by name: `load("barker11")`, `load("gps_ca", prn=1)`. params: values of its "params" """
    return _config.load("sequence", name, params=params)
