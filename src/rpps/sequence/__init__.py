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
                                                                   signalling (rpps.sequence.repeated): a Repeated
Complex sequences are computed: `rp.sequence.zadoff_chu(u, N, shift)` (rpps.sequence.zc), the CAZAC roots of LTE and NR
(PSS, PRACH, SRS, uplink DM-RS); a "zc" definition names one, as a preamble a profile's `sync frame` step finds.
Any value can be a load-time parameter ("params", then {"param": ...} / {"expr": ...}). Chip rates are in "rate" (chips/s).
"""
from .. import _config
from ..errors import ConfigError
from . import lfsr
from .recurrence import Recurrence
from .code import Code, LOADERS as _CODES
from .waveforms import Waveforms, tones, chirp, cyclic, walsh, phased, LOADERS as _SETS
from .word import Word
from .zc import zadoff_chu, ZadoffChu
from .pattern import Pattern
from .repeated import Repeated
from .compose import Composed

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
    raise ConfigError(f"sequence {name}: no type {t!r} (have recurrence, word, zc, pattern, repeated, {', '.join([*_CODES, *_SETS])})")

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
