"""Every shipped definition says what it is: a "comment" (a system: its "title"), its own or the parent's it extends"""
import json
from pathlib import Path

import pytest

from rpps import _config

ROOT = Path(_config.PATH_CONFIG)
FILES = sorted(p for p in ROOT.rglob("*.json") if p.parent != ROOT)

@pytest.mark.parametrize("path", FILES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_a_definition_says_what_it_is(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw.get("comment") or raw.get("title") or raw.get("extends"), f"{path}: add a \"comment\""
