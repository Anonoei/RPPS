"""Constellations: config/constellation/[<group>/]<name>.json, loaded with `rp.symbol.load("QPSK")`; physical headers:
config/header/physical/<name>.json, `rp.symbol.load_header("dvbs2_pl")`

`load` only loads definitions; the usual shapes by name ("16QAM", "64QAM", "16APSK", "4ASK", "OOK") come from `generate`, so a
DVB-S2 16APSK (`load("apsk/dvbs2_16apsk", rate="2/3")`) is never confused with the generic one (`generate("16APSK")`).

    constellation   {"base": "constellation",
                     "points": [{"mag": 1, "pha": 45}, {"re": 0.7, "im": -0.7}, [-0.7, 0.7], ...],   where the points are: phase in degrees
                     or "rings": [{"n": 4, "mag": 1, "pha": 45}, {"n": 12, "mag": 2.85, "pha": 15}],    PSK / APSK rings, innermost first
                     "rotate": -45,                                                                      degrees added to every point
                     "maps": [{"map": [0, 1, 3, 2], "comment": "Grey"}, ...],                           the ways of labelling them with bits
                     "normalize": true}                                                                  scale to unit mean power (default)
        maps[i].map[point] is the value (bits, first bit most significant) the point carries. The first map is the default;
        its turns are not listed (the code makes them, below): a map in the file is a labelling of its own (a standard's).
        `rp.symbol.load(name, "R090")` picks another by index or a word of its comment, and every rotation and spectral inversion of
        the first map is added (see rpps.symbol.mapping).
    multilevel      {"constellation": a name, "cells": symbols a frame, "levels": [{"bits": [label bits], "code": a block
                    code, "args", "interleave": a block interleaver, "interleave_args"}], "iterations", "order"}:
                    resource `multilevel`, one transform from data bits to symbols (rpps.symbol.multilevel)
    header          {"base": "header", "type": "physical" | "link"}: known symbols then a short code carrying fields
                    (rpps.symbol.frame.Header), or a link header (rpps.link.header.Header): one resource, `header`
"""
import re

from .. import _config
from ..errors import ConfigError

from .modulation import Modulation
from .constellation import Constellation, PSK, QAM, APSK, ASK

from .frame import Header
from .multilevel import Multilevel
from .. import _strings
_s = _strings.of(__name__)

# ---- the keys these definitions take (rpps._config.Key), checked when one loads

_config.declare_definition("constellation", {"points": "list the points (or rings)", "rings": "list rings of points (PSK, APSK)",
    "rotate": "float degrees every point is turned", "maps": "list bit maps",
    "normalize": "bool unit mean power"})

DOMAIN = _config.register_domain("constellation", {"constellation": Constellation.load})

_config.declare_definition("multilevel", {"constellation": "str! the point set", "levels": "list! each level's code", "cells": "int cells",
    "iterations": "int decoding passes", "order": "list|str the levels' order"})

MULTILEVEL = _config.register_domain("multilevel", {"multilevel": Multilevel.load})

def load_multilevel(ref: str, **params) -> Multilevel:
    """A multilevel coded modulation, config/multilevel/<group>/<name>.json: `load_multilevel("drm/4qam", n_b=65,
    rates_b=["3/5"])`. params: values of the definition's "params" """
    return _config.load("multilevel", ref, params=params)

def load_header(name: str, **params) -> Header:
    """A physical header definition: `load_header("dvbs2_pl")` (config/header/physical)"""
    from ..link import serial as _link  # noqa: F401 -- registers the header resource (physical and link) with the link definitions
    h = _config.load("header", name, "physical", params=params)
    return h

def ls(blind=False):
    """List available modulation types: {category: [names]}

    blind: only what the blind tools try (rp._config.ls): no definitions tagged "example", and only the selected tags (rp.select_tags)"""
    return _config.ls("constellation", blind=blind)


def load_or_generate(name: str, mapping=None) -> Constellation:
    """A definition named `name`, else the shape `generate` makes of it: for names that come out of a detector ("8PSK",
    "16QAM"), where either can turn up. Code that knows which it wants calls `load` or `generate`"""
    if _config.find("constellation", name) is not None:
        return load(name, mapping)
    mod = generate(name)
    if mapping is not None:
        mod.set_mapping(mapping)
    return mod

def init(name, obj: dict) -> Modulation:
    """Initialize modulation"""
    return _config.load_obj("constellation", name, obj)


_GENERATED = re.compile(r"^(?:(\d+)\s*[-_]?\s*)?(B?PSK|QPSK|QAM|APSK|ASK|OOK)(?:[-_]?(\d+))?$", re.I)

def generate(name: str) -> Constellation:
    """Make a constellation from its name: "16QAM", "QAM64", "8PSK", "16APSK", "4ASK", "OOK"... (no definition file)"""
    m = _GENERATED.match(name.strip())
    if m is None:
        raise ConfigError(_s.no_modulation_not_a_definition_and(name=name, ls=ls()))
    order, kind = m.group(1) or m.group(3), m.group(2).upper()
    M = int(order) if order else None
    if kind == "BPSK":
        return PSK(2)
    if kind == "QPSK":
        return PSK(4)
    if kind == "OOK":
        return ASK(2)
    if M is None:
        raise ConfigError(_s.needs_an_order_like(name=name, kind=kind))
    return {"PSK": PSK, "QAM": QAM, "APSK": APSK, "ASK": ASK}[kind](M)

def load(ref: str, mapping=None, **params) -> Constellation:
    """Load a constellation definition, config/constellation/<group>/<name>.json: `load("psk/qpsk")`, `load("apsk/dvbs2_16apsk", rate="3/4")`
    (a bare name works while unique). For the usual shapes by name use `generate("16QAM")`.

    mapping: which bit map, if not the first: an index, or a word of its comment (`load("psk/qpsk", "R090")`)
    params: values of the definition's "params" (see rp._config.resolve)"""
    path = _config.find("constellation", ref)
    if path is None:
        hint = f"; {ref!r} is a shape: rp.symbol.generate({ref!r})" if _GENERATED.match(str(ref).strip()) else ""
        raise ConfigError(_s.constellation_no_definition(ref=ref, hint=hint, config_hint_constellation=_config.hint('constellation', ref, _config.ls('constellation'))))
    mod = _config.shared("constellation", path, params, lambda: init(ref, _config.resolve_file(path, params, f"constellation/{ref}")))
    if mapping is not None:
        mod.set_mapping(mapping)
    return mod # type: ignore
