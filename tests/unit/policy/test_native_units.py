"""The C++ kernels are compiled through csrc/rpps_native/units/: every kernel file is in exactly one unit, and bound"""
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[3] / "csrc" / "rpps_native"
OWN = ("units", "simd") # (the units themselves; the hot loops' two builds, which setup.py compiles directly)


def kernel_files():
    return sorted(p.relative_to(SRC).as_posix() for p in SRC.rglob("*.cpp") if p.relative_to(SRC).parts[0] not in OWN)


def test_every_kernel_file_is_in_exactly_one_unit():
    included = [i for u in sorted((SRC / "units").glob("*.cpp")) for i in re.findall(r'#include "(.+\.cpp)"', u.read_text())]
    assert sorted(included) == kernel_files()


def test_every_kernel_file_is_bound_by_the_module():
    module = (SRC / "core" / "module.cpp").read_text()
    listed = set(re.findall(r"X\((\w+)\)", module.split("#define RPPS_DECLARE")[0])) - {"name"}
    spaces = {re.search(r"^namespace rpps::(\w+) \{", (SRC / f).read_text(), re.M)[1] for f in kernel_files()
              if f != "core/module.cpp"}
    assert listed == spaces


def test_a_kernel_module_that_fails_to_load_warns(monkeypatch):
    import builtins

    import pytest

    from rpps import _accel
    real = builtins.__import__

    def broken(name, globals=None, locals=None, fromlist=(), level=0):
        if fromlist and "_native" in fromlist:
            raise ImportError("a missing library")
        return real(name, globals, locals, fromlist, level)
    monkeypatch.setattr(builtins, "__import__", broken)
    monkeypatch.delattr("rpps._native", raising=False)
    if _accel.native is None:
        pytest.skip("no kernels")
    with pytest.warns(RuntimeWarning, match="a missing library"):
        assert _accel._load() is None


def test_bench_names_every_cpu_extension():
    from rpps import _accel, _bench
    said = []
    got = _bench.extensions(said.append)
    if _accel.native is None:
        assert got["level"] is None
    else:
        assert set(got["extensions"]) <= set(_bench.EXTENSIONS) and got["level"] in ("generic", "avx2", "avx512")
