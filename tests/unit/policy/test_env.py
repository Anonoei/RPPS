"""RPPS's environment variables are read and written through rpps._env"""
import ast
import re
from pathlib import Path

import pytest

import rpps
from rpps import _env
from support.paths import ROOT

SRC = Path(rpps.__file__).resolve().parent

@pytest.mark.parametrize("path", sorted(p for p in SRC.rglob("*.py") if p.relative_to(SRC).as_posix() != "_env.py"),
                         ids=lambda p: p.relative_to(SRC).as_posix())
def test_only_env_touches_the_environment(path):
    names = {"environ", "environb", "getenv", "putenv", "unsetenv"}
    bad = [f"line {n.lineno}: {ast.unparse(n)[:80]}" for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
           if (isinstance(n, ast.Attribute) and n.attr in names and isinstance(n.value, ast.Name) and n.value.id == "os")
           or (isinstance(n, ast.ImportFrom) and n.module == "os" and names & {a.name for a in n.names})]
    assert not bad, "go through rpps._env (get, put, outside, default, child, one_thread):\n" + "\n".join(bad)

@pytest.mark.skipif(not (ROOT / "csrc").is_dir(), reason="the source tree")
def test_the_build_and_kernel_variables_are_listed():
    """What setup.py and the kernels read themselves is in the list too: the reference page is made from it"""
    files = [ROOT / "setup.py", *(ROOT / "csrc").rglob("*.cpp"), *(ROOT / "csrc").rglob("*.hpp")]
    read = {v for f in files for v in re.findall(r"""(?:getenv\(|environ(?:\.get\(|\[))\s*["'](RPPS_\w+)""", f.read_text(encoding="utf-8"))}
    assert read and not read - set(_env.VARIABLES), sorted(read - set(_env.VARIABLES))

def test_an_unlisted_variable_is_refused():
    with pytest.raises(KeyError):
        _env.get("RPPS_NOT_ONE")

def test_one_thread_leaves_what_the_user_set(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    with _env.one_thread():
        assert _env.child()["OMP_NUM_THREADS"] == "6" and _env.child()["OPENBLAS_NUM_THREADS"] == "1"
    assert _env.outside("OMP_NUM_THREADS") == "6" and _env.outside("OPENBLAS_NUM_THREADS") is None
