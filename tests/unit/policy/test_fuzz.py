"""tools/fuzz.py: a few cases of every target (a longer run: python tools/fuzz.py), and what it counts as a failure"""
import importlib.util

import numpy as np
import pytest

import rpps as rp
from support.paths import ROOT

pytestmark = pytest.mark.skipif(not (ROOT/"tools"/"fuzz.py").is_file(), reason="needs the source tree")

@pytest.fixture(scope="module")
def fuzz():
    spec = importlib.util.spec_from_file_location("fuzz", ROOT/"tools"/"fuzz.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

@pytest.mark.parametrize("target", ["bursts", "detect", "lock", "survey", "features"])
def test_a_few_cases(fuzz, target):
    assert target in fuzz.TARGETS
    for seed in range(3):
        assert fuzz.run(target, seed) is None, f"python tools/fuzz.py --targets {target} --seed {seed}"

def test_only_errors_rpps_means_to_give_pass(fuzz, monkeypatch):
    def refuses(rng):
        raise rp.errors.NoLock("nothing there")
    def breaks(rng):
        np.zeros(3).reshape(2) # (a ValueError, but numpy's)
    monkeypatch.setitem(fuzz.TARGETS, "refuses", refuses)
    monkeypatch.setitem(fuzz.TARGETS, "breaks", breaks)
    assert fuzz.run("refuses", 0) is None
    assert "reshape" in fuzz.run("breaks", 0)
