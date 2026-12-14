"""RPPS's environment variables are read and written through rpps._env"""
import ast
import re
from pathlib import Path

import pytest
from support.paths import ROOT

import rpps
from rpps import _env

SRC = Path(rpps.__file__).resolve().parent

@pytest.mark.parametrize("path", sorted(p for p in SRC.rglob("*.py") if p.name != "_env.py"),
                         ids=lambda p: p.relative_to(SRC).as_posix())
def test_rpps_variables_go_through_env(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Call, ast.Subscript, ast.Compare)) and "environ" in (s := ast.unparse(node)) and "'RPPS_" in s:
            bad.append(f"line {node.lineno}: {s[:80]}")
    assert not bad, "read it with rpps._env.get:\n" + "\n".join(bad)

@pytest.mark.skipif(not (ROOT / "csrc").is_dir(), reason="the source tree")
def test_the_build_and_kernel_variables_are_listed():
    """What setup.py and the kernels read themselves is in the list too: the reference page is made from it"""
    files = [ROOT / "setup.py", *(ROOT / "csrc").rglob("*.cpp"), *(ROOT / "csrc").rglob("*.hpp")]
    read = {v for f in files for v in re.findall(r"""(?:getenv\(|environ(?:\.get\(|\[))\s*["'](RPPS_\w+)""", f.read_text(encoding="utf-8"))}
    assert read and not read - set(_env.VARIABLES), sorted(read - set(_env.VARIABLES))

def test_an_unlisted_variable_is_refused():
    with pytest.raises(KeyError):
        _env.get("RPPS_NOT_ONE")
