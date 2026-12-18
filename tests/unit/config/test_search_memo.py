"""Within a search (rpps.code.sharing) the config is taken as first read; outside one, a changed file is seen"""
import json

import pytest

import rpps as rp
from rpps import _config, code


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(_config.current, "_EXTRA", list(_config.current._EXTRA))
    monkeypatch.setattr(_config.current, "_NAMES", dict(_config.current._NAMES))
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


def test_a_search_shares_a_constellation_and_a_header_but_each_caller_has_its_own():
    from rpps import code, link, symbol
    with code.sharing():
        a, b = symbol.load("psk/qpsk"), symbol.load("psk/qpsk")
        assert a is not b and a.maps is b.maps # (the maps are built once)
        b.set_mapping(1)
        assert a.mapping is a.maps[0] and b.mapping is b.maps[1]
        h1, h2 = link.load("header/ble_adv"), link.load("header/ble_adv")
        assert h1 is not h2 and h1.fields is h2.fields
        h1.control(length=5)
        assert h2.length is None or h2.length != 5
    c = symbol.load("psk/qpsk")
    assert c.mapping is c.maps[0]


def test_a_shared_profile_runs_as_a_fresh_one(rng):
    import numpy as np
    bits = rng.integers(0, 2, 3*1504).astype(bool) # (whole transport packets: dvbs/qpsk)
    def run(name):
        p = rp.profile.load(name)
        return np.asarray(p.tx()(rp.Data(bits, Fs=1e6, sps=1, flush=True)).data)
    for name in ("dvbs/qpsk", "ieee802154/2450"):
        fresh = run(name)
        with code.sharing():
            run(name) # (the first builds what the second shares)
            shared = run(name)
        assert np.array_equal(fresh, shared)


def test_watching_tells_a_changed_definition(root):
    """What a search builds from definitions is kept past it while they are unchanged (`watching`, `seen`, `unchanged`)"""
    import os
    with code.sharing():
        with _config.watching() as files:
            _config.resolve_file(_config.find("crc", "mine"))
    token = _config.seen(files)
    assert [f for f, _ in token] == [str(root / "crc" / "mine.json")]
    assert _config.unchanged(token)
    f = root / "crc" / "mine.json"
    f.write_text(json.dumps({"width": 8, "poly": 5}))
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert not _config.unchanged(token)
    f.unlink()
    assert not _config.unchanged(token)


def test_a_search_looks_at_a_definitions_files_and_the_layers_once(root, monkeypatch):
    from rpps._config import definitions, files
    stamped, dirs = [], []
    stamp, isdir = definitions._stamp, files._isdir
    monkeypatch.setattr(definitions, "_stamp", lambda f: stamped.append(f) or stamp(f))
    monkeypatch.setattr(files, "_isdir", lambda p: dirs.append(p) or isdir(p))
    file = _config.find("crc", "mine")
    _config.resolve_file(file)
    with code.sharing():
        _config.resolve_file(file)
        for _ in range(3):
            _config.find("crc", "mine")
            _config.resolve_file(file)
        seen = (len(stamped), len(dirs))
        for _ in range(5):
            _config.find("crc", "mine")
            _config.resolve_file(file)
        assert (len(stamped), len(dirs)) == seen


def test_a_file_changed_between_searches_is_seen(root):
    file = _config.find("crc", "mine")
    with code.sharing():
        assert _config.resolve_file(file)["poly"] == 7
    (root / "crc" / "mine.json").write_text(json.dumps({"width": 8, "poly": 5}))
    with code.sharing():
        assert _config.resolve_file(file)["poly"] == 5
