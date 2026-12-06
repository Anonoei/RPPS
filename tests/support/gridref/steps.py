"""The old grid receivers as profile steps (`ref_lte_cell`, `ref_lte_grid`, `ref_lte_pbch`, ..., `ref_nr_pdsch`): what the profiles
`lte/grid_downlink` and `nr/grid_downlink` (tests/support/gridref/config) are made of"""
import rpps as rp
from rpps.base.types import Rep
from rpps.errors import ConfigError
from rpps.profile.steps import register_step
from rpps.profile.steps._core import STAGE, _given

from . import lte, nr

_CELL = {"offset": "float carrier offset [Hz]", "span": "float searched [Hz]", "resolution": "float step [Hz]",
         "acquire": "float seconds", "lose": "int misses before it searches again", "gate": "float how clear an estimate must be",
         "name": "str its name"}
KEYS = {
    "ref_lte_cell": {**_CELL, "pci": "int the cell wanted (-1: any)", "duplex": "str{auto,fdd,tdd} duplex"},
    "ref_lte_grid": {"n_rb": "int resource blocks", "cell": "str the cell step's name"},
    "ref_lte_pbch": {}, "ref_lte_pcfich": {}, "ref_lte_pdcch": {"rntis": "list RNTIs searched"}, "ref_lte_pdsch": {},
    "ref_nr_cell": {**_CELL, "period": "float SS burst period", "fc": "float carrier [Hz]", "scs": "float subcarrier spacing [Hz]",
                    "pattern": "str SS block pattern"},
    "ref_nr_grid": {"cell": "str the cell step's name", "period": "float SS burst period"},
    "ref_nr_pbch": {}, "ref_nr_pdcch": {"rntis": "list RNTIs searched", "min_bw": "float smallest bandwidth"},
    "ref_nr_pdsch": {"fc": "float carrier [Hz]", "min_bw": "float smallest bandwidth"},
}


def _step(kind):
    def deco(fn):
        if kind not in rp.profile.steps.REGISTRY["sync"]:
            register_step("sync", kind, keys=KEYS[kind])(fn)
        return fn
    return deco


@_step("ref_lte_cell")
def _lte_cell(kind, spec, rep, ctx):
    if rep is not None and rep != Rep.SAMPLES:
        raise ConfigError(f"{kind}: takes samples, not {rep}")
    return [(STAGE, lte.LteCell(**_given(spec, ("offset", "span", "resolution", "acquire", "lose", "gate", "pci", "duplex",
                                                "name"))))], [], Rep.SAMPLES


@_step("ref_lte_grid")
def _lte_grid(kind, spec, rep, ctx):
    return [(STAGE, lte.LteGrid(**_given(spec, ("n_rb", "cell"))))], [], Rep.SYMBOLS


def _lte_channel(kind, spec, rep, ctx):
    name = spec.get("id", kind)
    if kind == "ref_lte_pbch":
        op = lte.PBCH(name=name)
    elif kind == "ref_lte_pcfich":
        op = lte.PCFICH(name=name)
    elif kind == "ref_lte_pdcch":
        op = lte.PDCCH(**_given(spec, ("rntis",)), name=name)
    else:
        op = lte.PDSCH(name=name)
    return [(STAGE, op)], [], Rep.DATA


for _k in ("ref_lte_pbch", "ref_lte_pcfich", "ref_lte_pdcch", "ref_lte_pdsch"):
    _step(_k)(_lte_channel)


@_step("ref_nr_cell")
def _nr_cell(kind, spec, rep, ctx):
    if rep is not None and rep != Rep.SAMPLES:
        raise ConfigError(f"{kind}: takes samples, not {rep}")
    return [(STAGE, nr.NrCell(**_given(spec, ("offset", "span", "resolution", "period", "acquire", "lose", "gate", "fc", "scs",
                                              "pattern", "name"))))], [], Rep.SAMPLES


@_step("ref_nr_grid")
def _nr_grid(kind, spec, rep, ctx):
    return [(STAGE, nr.NrGrid(**_given(spec, ("cell", "period"))))], [], Rep.SYMBOLS


def _nr_channel(kind, spec, rep, ctx):
    from .nr import channels as ch
    name = spec.get("id", kind)
    op = {"ref_nr_pbch": lambda: ch.PBCH(name=name),
          "ref_nr_pdcch": lambda: ch.PDCCH(**_given(spec, ("rntis", "min_bw")), name=name),
          "ref_nr_pdsch": lambda: ch.PDSCH(**_given(spec, ("fc", "min_bw")), name=name)}[kind]()
    return [(STAGE, op)], [], Rep.DATA


for _k in ("ref_nr_pbch", "ref_nr_pdcch", "ref_nr_pdsch"):
    _step(_k)(_nr_channel)
