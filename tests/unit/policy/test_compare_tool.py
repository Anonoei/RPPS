"""tools/compare.py: what counts as a change"""
import runpy

from support.paths import ROOT

TOOL = runpy.run_path(str(ROOT / "tools" / "compare.py"))


def _rounds(*pairs, better="higher", tol=None):
    result = lambda v: {"x": {"value": v, "unit": "", "better": better, "tol": tol}}
    return [(result(a), result(b)) for a, b in pairs]


def test_a_change_every_round_shows_counts():
    slow = _rounds((10, 7), (20, 14), (5, 3.6), (10, 7.2), (8, 5.5)) # (the machine's speed differs round to round)
    assert TOOL["judge"](slow, 0.15)[0][2] == "worse"
    assert TOOL["judge"](_rounds((1, 0.7), (2, 1.4), (1, 0.7), better="lower"), 0.15)[0][2] == "better"


def test_scatter_and_small_changes_do_not():
    assert TOOL["judge"](_rounds((10, 7), (10, 13), (10, 7), (10, 13), (10, 7)), 0.15)[0][2] == "ok"
    assert TOOL["judge"](_rounds((10, 9.5), (10, 9.4), (10, 9.6)), 0.15)[0][2] == "ok"


def test_figures_with_a_tolerance_are_left_to_check():
    assert TOOL["judge"](_rounds((1, 2), tol=0.1), 0.15) == []


def test_memory_moves_count_when_they_are_large_enough_to_mean_something():
    bench = runpy.run_path(str(ROOT / "tools" / "_bench.py"))
    one = lambda v, unit="MB": {"results": {"m": {"value": v, "unit": unit, "better": "lower", "tol": None}}}
    status = lambda a, b, unit="MB": bench["compare"](one(a, unit), one(b, unit), 0.25)[0][1]
    assert status(100, 160) == "regression"      # +60%, +60 MB
    assert status(20, 30) == "ok"                # +50%, 10 MB: what the allocator happened to hold
    assert status(100, 110) == "ok"
    assert status(20, 30, "s") == "regression"   # (the floor is for memory)
