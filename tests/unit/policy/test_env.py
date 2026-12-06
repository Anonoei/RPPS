"""RPPS's environment variables are read and written through rpps._env"""
import ast
from pathlib import Path

import pytest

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

def test_an_unlisted_variable_is_refused():
    with pytest.raises(KeyError):
        _env.get("RPPS_NOT_ONE")
