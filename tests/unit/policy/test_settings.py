"""Tuning values live in their package's settings.py, read where they are used (docs/contributing.md, Settings)"""
import ast
import re
from pathlib import Path

import pytest

import rpps

SRC = Path(rpps.__file__).resolve().parent
PACKAGES = ("analysis", "code", "grid", "math", "profile", "sequence", "signal", "symbol", "sync", "wave")
FIXED = { # What stays beside its code: standards, mathematics, number formats, values a C++ kernel or a built table holds
    "analysis/code/block/rs.py": "PRIMITIVE",
    "analysis/framing/frames.py": "RAYLEIGH_MEAN RAYLEIGH_VAR HALF_NORMAL_MEAN HALF_NORMAL_VAR",
    "analysis/identify/_profiles.py": "PROBE",
    "analysis/identify/_save.py": "LSB",
    "analysis/modulation/cpm.py": "H",
    "analysis/identify/capture/_result.py": "WIDTH",
    "analysis/spectrum/waveform.py": "SYSTEMS",
    "code/scram/scrambler.py": "SURE",
    "code/types/interleave.py": "PACKED",
    "code/types/layout.py": "KNOWN",
    "code/types/ldpc.py": "_PHI_SMALL _PHI_TOP _PHI_RES",
    "code/types/nr_ldpc.py": "SETS KNOWN",
    "code/types/nr_polar.py": "SUBBLOCK KNOWN",
    "code/types/osd.py": "MAX_ORDER SCALE",
    "code/types/ratematch.py": "CONV_PERM TURBO_PERM",
    "code/types/sequential.py": "SCALE",
    "code/types/trellis.py": "LIMIT",
    "grid/lte/cell.py": "ROOTS",
    "grid/lte/grid.py": "HEAD",
    "grid/lte/phy.py": "SCS PHICH_NG SI_RNTI P_RNTI",
    "grid/lte/tx.py": "TDD_MI",
    "grid/nr/grid.py": "HEAD BLOCK",
    "grid/nr/phy.py": "SI_RNTI SI_CORESET_MAX_K_SSB G_TABLE",
    "analysis/signalfile.py": "VERSION",
    "grid/nr/tx.py": "C_LIGHT R_EARTH MU",
    "math/interp.py": "REACH _PHASES",
    "signal/sample/fractional.py": "_NATIVE",
    "symbol/constellation.py": "_MIN_VAR",
    "sync/quality.py": "_OVER _VAR",
    "sync/rolloff.py": "PER",
    "sync/startstop.py": "_SCALE",
}
FILES = sorted(p for pkg in PACKAGES for p in (SRC/pkg).rglob("*.py") if p.name != "settings.py")

def _numeric(v):
    """A literal of numbers, or arithmetic over them and other constants"""
    for s in ast.walk(v):
        if isinstance(s, (ast.Call, ast.Dict, ast.Set, ast.DictComp, ast.ListComp, ast.Lambda)):
            return False
        if isinstance(s, ast.Constant) and not isinstance(s.value, (int, float)):
            return False
        if isinstance(s, ast.Name) and not (s.id == "np" or re.fullmatch(r"_?[A-Z0-9_]+", s.id)):
            return False
    return True

def _constants(tree):
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [e.id for t in targets for e in (t.elts if isinstance(t, ast.Tuple) else [t]) if isinstance(e, ast.Name)]
            if names and all(re.fullmatch(r"_?[A-Z][A-Z0-9_]*", n) for n in names) and _numeric(node.value):
                yield from names

@pytest.mark.parametrize("path", FILES, ids=lambda p: p.relative_to(SRC).as_posix())
def test_numbers_are_settings_or_fixed(path):
    rel = path.relative_to(SRC).as_posix()
    found = set(_constants(ast.parse(path.read_text(encoding="utf-8")))) - set(FIXED.get(rel, "").split())
    assert not found, f"{rel}: {sorted(found)} belong in the package's settings.py (or, never to be tuned, in FIXED here)"

@pytest.mark.parametrize("path", sorted(SRC.rglob("*.py")), ids=lambda p: p.relative_to(SRC).as_posix())
def test_settings_are_read_through_the_module(path):
    """A name imported out of a settings.py would not follow a change made while running"""
    bad = [a.name for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(node, ast.ImportFrom)
           and (node.module or "").split(".")[-1] == "settings" for a in node.names]
    assert not bad, f"{path.relative_to(SRC)} imports {bad} out of a settings module: import the module"

@pytest.mark.parametrize("pkg", PACKAGES)
def test_settings_import_nothing(pkg):
    tree = ast.parse((SRC/pkg/"settings.py").read_text(encoding="utf-8"))
    assert not [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
