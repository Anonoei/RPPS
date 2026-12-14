"""What other programs (pyspecan's DSP plots) and the scripts beside the package import: moving or renaming one of these
breaks them"""
import ast
import importlib
from pathlib import Path

import pytest

USED = {
    "rpps.analysis": "Signal measure_band burst survey code",
    "rpps.analysis.burst": "demodulate",
    "rpps.analysis.identify": "signals",
    "rpps.analysis.framing.frames": "find periods cut coherence",
    "rpps.analysis.modulation.fsk": "analyze",
    "rpps.analysis.spectrum.cyclic": "ORDER_NAMES alpha_profile features",
    "rpps.analysis.spectrum.scf": "coherence",
    "rpps.analysis.spectrum.hopping": "track",
    "rpps.analysis.spectrum.waveform": "classify",
    "rpps.base": "Data",
    "rpps.errors": "NoLock",
    "rpps.profile": "Decoder catalogue",
    "rpps.source": "Memory",
    "rpps.sync": "Lock cumulants",
    "rpps.sync.cumulants": "classify",
    "rpps.wave": "demod",
}

@pytest.mark.parametrize("module", USED)
def test_what_other_programs_import_is_there(module):
    found = importlib.import_module(module)
    missing = [name for name in USED[module].split() if not hasattr(found, name)]
    assert not missing, f"{module} no longer has {missing}: pyspecan imports them"

@pytest.mark.parametrize("method", "update errors summary derotated matched reference".split())
def test_what_other_programs_call_on_a_lock_is_there(method):
    from rpps.sync import Lock
    assert hasattr(Lock, method), f"Lock.{method}: pyspecan calls it"

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = sorted(f for folder in ("projects", "tools", "examples") for f in (ROOT/folder).rglob("*.py"))

@pytest.mark.parametrize("path", SCRIPTS, ids=lambda f: str(f.relative_to(ROOT)))
def test_what_the_scripts_import_is_there(path):
    """projects/, tools/ and examples/ are not all run by the tests: an import inside a function breaks only when called"""
    missing = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and not node.level and (node.module or "").split(".")[0] in ("rpps", "pysdrlib"):
            found = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name != "*" and not hasattr(found, alias.name):
                    try:
                        importlib.import_module(f"{node.module}.{alias.name}")
                    except ImportError:
                        missing.append(f"line {node.lineno}: {node.module} has no {alias.name}")
    assert not missing, "\n".join(missing)
