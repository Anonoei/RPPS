"""rp.config_cache: the config read once and not looked at again (off by default)"""
import json

import pytest

import rpps as rp
from rpps import _config

pytestmark = pytest.mark.filterwarnings("ignore:config_cache:DeprecationWarning") # (the memory-only mode is deprecated, and is what most of this tests)


@pytest.fixture(autouse=True)
def off():
    yield
    rp.config_cache(False)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(_config.current, "_EXTRA", list(_config.current._EXTRA))
    monkeypatch.setattr(_config.current, "_NAMES", dict(_config.current._NAMES))
    f = tmp_path / "mine" / "crc" / "mine.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"width": 8, "poly": 7}))
    rp.add_config_path(tmp_path / "mine", "mine")
    return tmp_path / "mine"


def poly(name):
    """The poly a definition says now (the file found and read as a load does)"""
    f = _config.find("crc", name)
    if f is None:
        raise FileNotFoundError(name)
    return _config.resolve_file(f)["poly"]


def write(root, name, poly):
    (root / "crc" / f"{name}.json").write_text(json.dumps({"width": 8, "poly": poly}))


def test_off_by_default_and_changes_are_seen(root):
    assert rp.config_cache(False) is False
    assert poly("mine") == 7
    write(root, "mine", 9)
    assert poly("mine") == 9
    write(root, "added", 5)
    assert poly("added") == 5


def test_on_files_are_read_once_and_a_refresh_reads_them_again(root):
    assert rp.config_cache(True) is True
    assert poly("mine") == 7
    _config.ls("crc") # (read: the listing is kept too)
    write(root, "mine", 9)
    write(root, "added", 5)
    assert poly("mine") == 7 # (taken as first read)
    with pytest.raises(FileNotFoundError):
        poly("added")
    assert "added" not in sum(_config.ls("crc").values(), [])
    rp.config_cache(True) # refresh
    assert poly("mine") == 9
    assert poly("added") == 5


def test_off_again_checks_the_files_again(root):
    rp.config_cache(True)
    poly("mine")
    write(root, "mine", 9)
    rp.config_cache(False)
    assert poly("mine") == 9


def test_a_save_is_seen_while_on(root):
    rp.config_cache(True)
    poly("mine")
    _config.save("crc", "crc", "fresh", {"base": "crc", "width": 8, "poly": 3}, dest=root)
    assert poly("fresh") == 3


def test_a_cached_profile_is_the_one_a_fresh_read_gives():
    import numpy as np
    bits = np.random.default_rng(1).integers(0, 2, 2*1504).astype(bool) # (whole transport packets: dvbs/qpsk)
    def tx(name):
        return np.asarray(rp.profile.load(name).tx()(rp.Data(bits, Fs=1e6, sps=1, flush=True)).data)
    names = ("dvbs/qpsk", "ieee802154/2450", "ccsds/tm_rs")
    fresh = [tx(n) for n in names]
    rp.config_cache(True)
    for _ in range(2): # (the second takes what the first kept)
        for n, f in zip(names, fresh):
            assert np.array_equal(tx(n), f)


# ---- on disk: the config tree as one file

@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("RPPS_CACHE_DIR", str(tmp_path / "cache"))
    return tmp_path / "cache"


def test_the_snapshot_stands_in_for_the_files(root, cache):
    f, n = _config.snapshot()
    assert f.parent == cache and f.is_file() and n > 800
    rp.config_cache(True, disk=True)
    assert poly("mine") == 7
    for g in (root / "crc").glob("*.json"): # (the definition's file is gone: the snapshot has it)
        g.unlink()
    assert poly("mine") == 7
    assert "mine" in sum(_config.ls("crc").values(), [])


def test_a_snapshot_is_read_not_built_by_the_next_run(root, cache, monkeypatch):
    _config.snapshot()
    rp.config_cache(True, disk=True)
    walked = []
    monkeypatch.setattr(_config.disk, "_walk", lambda r: walked.append(r) or [])
    monkeypatch.setattr(_config.files, "_walk", lambda r: walked.append(r) or [])
    poly("mine")
    rp.profile.load("dvbs/qpsk")
    assert walked == [] # (nothing walked or read from the directories)


def test_a_changed_file_shows_in_the_status_and_a_rebuild_takes_it(root, cache):
    _config.snapshot()
    assert not any(_config.snapshot_status()[k] for k in ("changed", "added", "removed"))
    write(root, "mine", 9)
    write(root, "added", 5)
    st = _config.snapshot_status()
    assert [p.endswith("mine.json") for p in st["changed"]] == [True] and [p.endswith("added.json") for p in st["added"]] == [True]
    _config.snapshot(rebuild=True)
    assert not any(_config.snapshot_status()[k] for k in ("changed", "added", "removed"))
    rp.config_cache(True, disk=True)
    assert poly("mine") == 9


def test_a_snapshot_of_other_directories_is_not_this_ones(root, cache, tmp_path):
    a = _config.snapshot()[0]
    rp.add_config_path(tmp_path / "other")
    assert _config.snapshot_status()["exists"] is False
    assert _config.snapshot()[0] != a


def test_a_bad_snapshot_is_walked_afresh(root, cache):
    f = _config.snapshot()[0]
    f.write_text("{not json")
    rp.config_cache(True, disk=True)
    assert poly("mine") == 7


def test_a_save_goes_in_the_snapshot_too(root, cache):
    _config.snapshot()
    rp.config_cache(True, disk=True)
    _config.save("crc", "crc", "fresh", {"base": "crc", "width": 8, "poly": 3}, dest=root)
    assert poly("fresh") == 3
    assert any(p.endswith("fresh.json") for p in _config._load_snapshot(tuple(str(r) for r in _config.roots_all())).files)


def test_the_cache_command(root, cache, capsys):
    from rpps.cli import main
    assert main(["cache", "status"]) == 1 # (none yet)
    assert main(["cache", "--no-bytecode"]) == 0
    assert "definition files" in capsys.readouterr().out
    assert main(["cache", "status"]) == 0
    write(root, "mine", 9)
    assert main(["cache", "status"]) == 1
    assert main(["cache", "build", "--no-bytecode"]) == 0
    assert main(["cache", "clear"]) == 0
    assert not list(cache.glob("config-*.json"))


# ---- the same answers as the files give, whichever directories are searched

def _observe():
    """What the config says, from every angle that reads its directories"""
    doms = _config.domains()
    out = {
        "paths": [(n, str(r)) for n, r in rp.config_paths()],
        "ls": {d: _config.ls(d) for d in doms},
        "all": {d: _config.ls(d, all=True) for d in doms},
        "blind": {d: _config.ls(d, blind=True) for d in doms},
        "tagged": _config.tagged(),
        "tags": sorted(_config.tags()),
        "in_path": {n: _config.in_path(n, all=True) for n, _ in rp.config_paths()},
    }
    profiles = [f"{k}/{n}" if k != "profile" else n for k, ns in _config.ls("profile").items() for n in ns][:12]
    out["crcs"] = {n: _config.resolve_file(_config.find("crc", n)) for ns in _config.ls("crc").values() for n in ns[:6]}
    out["profiles"] = {}
    for name in profiles:
        try:
            out["profiles"][name] = repr(rp.profile.load(name))
        except Exception as e:
            out["profiles"][name] = f"{type(e).__name__}: {e}"
    return out


SCENARIOS = {
    "builtin and a named path": dict(shipped=True, paths=["my-hf"], select=None, tags=None),
    "builtin off, a named path": dict(shipped=False, paths=["my-hf"], select=None, tags=None),
    "builtin off, two paths, one selected": dict(shipped=False, paths=["my-hf", "vhf"], select="my-hf", tags=None),
    "builtin on, a path selected": dict(shipped=True, paths=["my-hf"], select="my-hf", tags=None),
    "tags selected": dict(shipped=True, paths=["my-hf"], select=None, tags=["ax.25"]),
}


@pytest.mark.parametrize("how", SCENARIOS)
def test_the_cache_answers_as_the_files_do(how, tmp_path, monkeypatch):
    sc = SCENARIOS[how]
    for name in ("_EXTRA", "_NAMES"):
        monkeypatch.setattr(_config.current, name, type(getattr(_config.current, name))(getattr(_config.current, name)))
    for name in ("_BLIND", "_SELECTED", "_SHIPPED", "_CHECKED"):
        monkeypatch.setattr(_config.current, name, getattr(_config.current, name))
    monkeypatch.setenv("RPPS_CACHE_DIR", str(tmp_path / "cache"))
    for name in sc["paths"]:
        root = tmp_path / name
        if sc["shipped"]: # (a directory searched alone has no builtin parent to extend)
            (root / "profile" / "mine").mkdir(parents=True)
            (root / "profile" / "mine" / "tv.json").write_text(json.dumps({"extends": "dvbs/qpsk", "comment": "x"}))
            (root / "profile" / "mine" / "pkt.json").write_text(json.dumps({"extends": "ax25/afsk1200", "comment": "x"}))
        (root / "constellation" / "psk").mkdir(parents=True)
        (root / "constellation" / "psk" / f"{name.replace('-', '_')}.json").write_text(json.dumps(
            {"points": [[1, 0], [-1, 0]], "comment": "two points", "tags": ["ax.25"]}))
        (root / "crc").mkdir()
        (root / "crc" / f"{name.replace('-', '_')}.json").write_text(json.dumps({"width": 8, "poly": 7, "tags": ["ax.25"]}))
        rp.add_config_path(root, name)
    rp.use_shipped(sc["shipped"])
    if sc["select"]:
        rp.select_paths(sc["select"])
    if sc["tags"]:
        rp.select_tags(sc["tags"])
    try:
        files = _observe()
        rp.config_cache(True)
        assert _observe() == files, "in memory"
        assert _observe() == files, "in memory, again"
        _config.snapshot()
        rp.config_cache(True, disk=True)
        assert _observe() == files, "from the snapshot"
        assert _observe() == files, "from the snapshot, again"
    finally:
        rp.config_cache(False)

def test_a_built_snapshot_is_used_without_being_asked_for(root, cache, monkeypatch):
    monkeypatch.setattr(_config.current, "_AUTO", True)
    _config._drop()
    assert _config._snap() is None # (none built)
    _config.snapshot()
    write(root, "mine", 9) # (changed since: the next process builds it again)
    _config._drop()
    assert poly("mine") == 9
    assert _config._snap() is not None and not _config.snapshot_status()["changed"]


def test_the_memory_only_mode_is_deprecated_and_the_disk_mode_is_not(tmp_path, monkeypatch):
    monkeypatch.setenv("RPPS_CACHE_DIR", str(tmp_path))
    with pytest.warns(DeprecationWarning, match="memory only|in memory only"):
        rp.config_cache(True)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rp.config_cache(True, disk=True)
        rp.config_cache(False)
