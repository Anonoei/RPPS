"""tools/find_regression.py: the search by halves"""
import runpy

import pytest

from support.paths import ROOT

TOOL = runpy.run_path(str(ROOT / "tools" / "find_regression.py"))


@pytest.mark.parametrize("first", range(10))
def test_the_first_bad_commit_is_found(first):
    tried = []
    def state(c):
        tried.append(c)
        return "bad" if c >= first else "good"
    assert TOOL["search"](list(range(10)), state) == (first - 1, first)
    assert len(tried) <= 4


def test_commits_that_cannot_run_stay_suspects():
    state = lambda c: "skipped" if c in (3, 4) else "bad" if c >= 4 else "good"
    assert TOOL["search"](list(range(8)), state) == (2, 5)
