"""Within a search (rpps.code.sharing) the config is taken as first read; outside one, a changed file is seen"""
import json

import pytest

import rpps as rp
from rpps import _config, code


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(_config, "_EXTRA", list(_config._EXTRA))
    monkeypatch.setattr(_config, "_NAMES", dict(_config._NAMES))
    f = tmp_path / "mine" / "crc" / "mine.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"width": 8, "poly": 7}))
    rp.add_config_path(tmp_path / "mine", "mine")
    return tmp_path / "mine"


def test_a_definition_added_is_found_outside_a_search(root):
    assert _config.find("crc", "later") is None
    (root / "crc" / "later.json").write_text(json.dumps({"width": 8, "poly": 7}))
    assert _config.find("crc", "later") is not None


def test_a_search_finds_and_resolves_once(root):
    with code.sharing() as memo:
        first = _config.find("crc", "mine")
        assert first is not None and _config.search_memo() is memo
        (root / "crc" / "mine.json").write_text(json.dumps({"width": 8, "poly": 99}))
        assert _config.find("crc", "mine") == first
        a = _config.resolve_file(first)
        assert a["poly"] == 99 # (first read, after the edit)
        (root / "crc" / "mine.json").write_text(json.dumps({"width": 8, "poly": 5}))
        assert _config.resolve_file(first)["poly"] == 99 # (taken as first read)
        a["poly"] = -1 # (each caller has a copy of its own)
        assert _config.resolve_file(first)["poly"] != -1
    assert _config.search_memo() is None


def test_a_search_lists_once(root):
    with code.sharing():
        before = _config.ls("crc")
        (root / "crc" / "added.json").write_text(json.dumps({"width": 8, "poly": 7}))
        assert _config.ls("crc") == before
    assert "added" in sum(_config.ls("crc").values(), [])
