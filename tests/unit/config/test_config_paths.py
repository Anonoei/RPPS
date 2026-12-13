"""Named config paths: the directories searched have names, and the blind tools can be narrowed to some of them"""
import json
import os
import warnings

import numpy as np
import pytest

import rpps as rp
from rpps import _config
from rpps.cli import main
from rpps.errors import ConfigError, ConfigWarning


def write(root, ref, obj):
    f = root / f"{ref}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(obj))
    return f


@pytest.fixture
def hf(tmp_path, monkeypatch):
    """A user directory "my-hf" with a child of the DVB-S profile, searched for one test"""
    monkeypatch.setattr(_config.current, "_EXTRA", list(_config.current._EXTRA))
    monkeypatch.setattr(_config.current, "_NAMES", dict(_config.current._NAMES))
    monkeypatch.setattr(_config.current, "_BLIND", None)
    root = tmp_path / "hf"
    write(root, "profile/mine/tv", {"extends": "dvbs/qpsk", "comment": "x"})
    rp.add_config_path(root, "my-hf")
    return root


def blind(domain):
    return _config.ls(domain, blind=True)

def test_directories_have_names(hf, tmp_path):
    rp.add_config_path(tmp_path / "vhf")
    assert [n for n, _ in rp.config_paths()] == ["vhf", "my-hf", "builtin"]
    for bad in ("builtin", "a/b", ""):
        with pytest.raises(ConfigError, match="config path's name"):
            rp.add_config_path(tmp_path, bad)

@pytest.mark.filterwarnings("ignore::rpps.errors.ConfigWarning") # (made-up folders)
def test_the_environment_names_them(monkeypatch):
    monkeypatch.setattr(_config.current, "_NAMES", {})
    got = _config._env_paths(os.pathsep.join(["my-hf=/cfg/hf", "/cfg/other", "", "/cfg/a=b"]))
    assert [p.as_posix() for p in got] == ["/cfg/hf", "/cfg/other", "/cfg/a=b"]
    assert [_config.path_name(p) for p in got] == ["my-hf", "other", "a=b"]

def test_the_blind_tools_try_a_paths_definitions_and_what_they_use(hf):
    everything = blind("fec")
    rp.select_paths("my-hf")
    assert rp.selected_paths() == ("my-hf",)
    assert blind("profile") == {"mine": ["tv"]} # (its parent is only extended)
    assert blind("fec") == {"block/rs": ["204_188"], "conv/k7_171_133": ["1_2"]}
    assert blind("interleave") == {"forney": ["12_17"]} and blind("constellation") == {"psk": ["qpsk"]}
    assert blind("sequence") == {"recurrence": ["dvb_energy"], "word": ["dvbs_sync"]} # (what a used scrambler and align step use)
    assert blind("ofdm") == {}
    assert rp.load("fec/block/rs/ccsds_255_223") is not None # (by name, every directory)
    rp.select_paths(None)
    assert blind("fec") == everything

def test_a_param_choice_and_a_table_bring_their_definitions(hf):
    write(hf, "profile/mine/s2", {"extends": "dvbs2/normal", "comment": "x"})
    rp.select_paths("my-hf")
    constellations = blind("constellation")
    assert "dvbs2_32apsk" in constellations["apsk"] and "8psk" in constellations["psk"] # (a header's table names them)
    assert "k7_171_133" in {k.split("/")[-1] for k in blind("fec")} # (the other profile's)

def test_a_definition_written_later_counts(hf):
    rp.select_paths("my-hf")
    assert blind("crc") == {}
    write(hf, "profile/mine/packet", {"extends": "ax25/afsk1200", "comment": "x"})
    assert "crc16_x25" in blind("crc")["crc"]

def test_builtin_and_tags_combine(hf, monkeypatch):
    monkeypatch.setattr(_config.current, "_SELECTED", None)
    rp.select_paths(["builtin"])
    assert "tv" not in blind("profile").get("mine", []) and blind("profile")["dvbs"]
    rp.select_paths("my-hf")
    rp.select_tags(["ax.25"])
    assert blind("fec") == {} # (used, but tagged for other systems)

def test_an_unknown_name(hf):
    with pytest.raises(ConfigError, match="did you mean 'my-hf'"):
        rp.select_paths("my-hff")

def test_another_process_searches_alike(hf, monkeypatch):
    rp.select_paths("my-hf")
    state = _config.state()
    monkeypatch.setattr(_config.current, "_NAMES", {})
    monkeypatch.setattr(_config.current, "_EXTRA", [])
    _config.current._BLIND = None
    _config.restore(state)
    assert rp.selected_paths() == ("my-hf",) and rp.config_paths()[0] == ("my-hf", hf)

def test_save_to_a_path_by_name(hf, tmp_path):
    obj = {"base": "constellation", "comment": "two points", "points": [[1, 0], [-1, 0]]}
    assert _config.save("constellation", "constellation", "mine/two", obj, dest="my-hf").is_relative_to(hf)
    rp.add_config_path(tmp_path / "other" / "my", "dup")
    rp.add_config_path(tmp_path / "more" / "my", "dup")
    with pytest.raises(ConfigError, match="names several"):
        _config.save("constellation", "constellation", "mine/two", obj, dest="dup")

def test_ls_and_show(hf, capsys):
    assert main(["ls", "--path", "my-hf"]) == 0
    out = capsys.readouterr().out
    assert f"my-hf ({hf})" in out and "mine/tv" in out
    assert main(["ls", "--path", "nope"]) == 1
    capsys.readouterr()
    assert main(["show", "crc/crc32_mpeg2"]) == 0
    shown = capsys.readouterr().out.split("\n", 1)[1]
    write(hf, "crc/copy", json.loads(shown)) # (what is printed saves as a file)
    assert rp.link.load("crc/copy") is not None

def test_no_constellation_to_detect_says_why(hf, tmp_path):
    rp.add_config_path(tmp_path / "empty", "empty")
    rp.select_paths("empty")
    with pytest.raises(ConfigError, match="no constellation to look for"):
        rp.sync.detect(np.random.default_rng(0).standard_normal(4096) + 0j, 1e6)

def test_one_selection_beside_another(hf, tmp_path):
    rp.add_config_path(tmp_path / "vhf", "vhf")
    write(tmp_path / "vhf", "profile/mine/packet", {"extends": "ax25/afsk1200", "comment": "x"})
    everything = blind("profile")
    with rp.selecting(paths=["my-hf"]):
        assert blind("profile") == {"mine": ["tv"]} and rp.selected_paths() == ("my-hf",)
        inside = _config.state()
        with rp.selecting(paths="vhf"):
            assert blind("profile") == {"mine": ["packet"]}
        with rp.selecting(paths=None):
            assert blind("profile") == everything
        assert blind("profile") == {"mine": ["tv"]}
    assert blind("profile") == everything and rp.selected_paths() is None and _config.state() != inside
    rp.select_paths("vhf")
    with rp.selecting(tags=["ax.25"]): # (left out: the program's)
        assert rp.selected_paths() == ("vhf",) and rp.selected_tags() == ("ax.25",)
    with pytest.raises(ConfigError, match="no config path"):
        with rp.selecting(paths="nope"):
            pass

def test_threads_select_apart(hf):
    import threading
    seen = {}
    def run():
        seen["thread"] = rp.selected_paths()
        with rp.selecting(paths="builtin"):
            seen["own"] = rp.selected_paths()
    with rp.selecting(paths="my-hf"):
        t = threading.Thread(target=run)
        t.start()
        t.join()
        assert rp.selected_paths() == ("my-hf",)
    assert seen == {"thread": None, "own": ("builtin",)}

def test_a_stage_has_its_own_paths(hf, monkeypatch):
    """Two AcquireFEC stages in one program, each trying its own definitions"""
    from rpps.analysis import identify as F
    from rpps.sync import Detection
    seen = []
    def identify(*a, **kw):
        seen.append(rp.selected_paths())
        return F.CodeDetection(mod="qpsk", complete=True)
    monkeypatch.setattr(F, "symbols", identify)
    for paths in ("my-hf", "builtin", None):
        d = rp.Data(np.ones(64, np.complex64), Fs=1e6, sps=1, flush=True)
        d.meta.stream.det = Detection(mod="qpsk", baud=1e6, sps=1.0)
        d + rp.sync.AcquireFEC(skip=0, paths=paths)
    assert seen == [("my-hf",), ("builtin",), None]


# ---- locate: a file's parts come from the scan, not from path arithmetic per call

def test_locate_parts_equal_the_folders_below_the_root():
    for domain, ref in (("scramble", "additive/lte_pdcch"), ("crc", "crc16_xmodem"), ("profile", "lte/downlink")):
        file, parts = _config.locate(domain, ref)
        root = next(r for r in _config.layers(domain) if r in file.parents)
        assert parts == file.relative_to(root).with_suffix("").parts


def test_locate_finds_a_file_written_after_the_first_lookup_and_forgets_it_removed(tmp_path):
    root = tmp_path / "mine"
    assert _config.locate("crc", "late_one", path=root) == (None, None)
    f = write(root, "late_one", {"base": "crc", "comment": "x"})
    file, parts = _config.locate("crc", "late_one", path=root)
    assert file == f and parts == ("late_one",)
    f.unlink()
    assert _config.locate("crc", "late_one", path=root) == (None, None)


def test_locate_ambiguous_bare_name_still_raises(tmp_path):
    root = tmp_path / "mine"
    write(root, "a/same", {"comment": "x"})
    write(root, "b/same", {"comment": "x"})
    with pytest.raises(ConfigError, match="ambiguous"):
        _config.locate("crc", "same", path=root)
    assert _config.locate("crc", "a/same", path=root)[1] == ("a", "same")


def test_locate_does_no_path_arithmetic_per_call(monkeypatch):
    import pathlib
    _config.locate("scramble", "additive/lte_pdcch")
    calls = []
    real = pathlib.PurePath.relative_to
    monkeypatch.setattr(pathlib.PurePath, "relative_to", lambda self, *a, **k: calls.append(1) or real(self, *a, **k))
    for _ in range(20):
        _config.locate("scramble", "additive/lte_pdcch")
    assert not calls

def test_a_missing_folder_in_the_environment_is_warned_of(tmp_path, monkeypatch):
    monkeypatch.setattr(_config.current, "_NAMES", dict(_config.current._NAMES))
    with pytest.warns(ConfigWarning, match="not a folder"):
        _config._env_paths(f"mine={tmp_path/'mistyped'}")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _config._env_paths(str(tmp_path))

def test_without_the_shipped_definitions_tables_are_empty_and_searches_still_run(tmp_path, monkeypatch, rng):
    from rpps.analysis import catalogue
    from rpps.analysis.chain import Chain
    monkeypatch.setattr(_config.current, "_EXTRA", [tmp_path])
    monkeypatch.setattr(_config.current, "_SHIPPED", False)
    assert _config.table_rows("analysis/sync_words") == []
    assert catalogue.family("qpsk") == "qpsk"
    bits = rng.integers(0, 2, 20000).astype(np.uint8)
    with Chain(bits, kind="bits") as c:
        c.build()
    with pytest.raises(ConfigError, match="none of the config paths"):
        _config.read(_config.find("table", "analysis/sync_words"))
