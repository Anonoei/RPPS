"""A profile's "profile" and "framed" steps (rpps.profile._compose)"""
import json

import numpy as np
import pytest

import rpps as rp
from rpps import _config
from rpps.base import Data
from rpps.errors import ConfigError

INNER = {"params": {"n": {"default": 120}},
         "steps": [{"code": "line", "name": "invert"},
                   {"code": "scramble", "id": "scr", "name": "feedthrough/v35"}]}


@pytest.fixture
def define(tmp_path):
    def write(name, obj):
        f = tmp_path / "profile" / "t" / f"{name}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(obj))
    rp.add_config_path(str(tmp_path))
    write("inner", INNER)
    yield write
    _config.paths.remove_config_path(str(tmp_path))


def _steps(name, **params):
    return _config.resolve_file(_config.find("profile", name), params)["steps"]


# ---- another profile's steps

def test_steps_stand_where_it_is(define):
    define("outer", {"steps": [{"code": "line", "name": "nrzm"}, {"profile": "t/inner"}, {"code": "line", "id": "last", "name": "invert"}]})
    got = _steps("t/outer")
    assert [s.get("name") for s in got] == ["nrzm", "invert", "feedthrough/v35", "invert"]


def test_runs_as_the_two_in_turn(define):
    define("first", {"steps": [{"code": "scramble", "name": "feedthrough/g3ruh"}]})
    define("both", {"steps": [{"profile": "t/first"}, {"profile": "t/inner"}]})
    bits = np.random.default_rng(0).integers(0, 2, 4000).astype(bool)
    run = lambda name, x: np.asarray(rp.profile.load(name).rx()(Data(x, flush=True)).data).astype(bool)
    np.testing.assert_array_equal(run("t/both", bits), run("t/inner", run("t/first", bits)))


def test_an_id_both_use_is_renamed(define):
    define("outer", {"steps": [{"code": "scramble", "id": "scr", "name": "feedthrough/g3ruh"}, {"profile": "t/inner", "id": "v"}]})
    assert [s["id"] for s in _steps("t/outer") if "scramble" in s.values() or s.get("code") == "scramble"] == ["scr", "v.scr"]


def test_params_reach_it(define):
    define("take", {"params": {"n": {"default": 3}}, "steps": [{"code": "take", "every": 8, "count": {"param": "n"}}]})
    define("outer", {"params": {"keep": {"default": 5}}, "steps": [{"profile": "t/take", "args": {"n": {"param": "keep"}}}]})
    assert _steps("t/outer")[0]["count"] == 5
    assert _steps("t/outer", keep=7)[0]["count"] == 7


def test_its_controls_come_with_it(define):
    define("ctl", {"steps": [{"sync": "find_word", "id": "stx", "word": 2, "bits": 8}, {"code": "scramble", "id": "scr", "name": "additive/ccsds"}],
                   "controls": {"stx": {"drive": {"scr": {"frame": "frame"}}}}})
    define("outer", {"steps": [{"code": "scramble", "id": "scr", "name": "feedthrough/v35"}, {"profile": "t/ctl", "id": "c"}]})
    got = _config.resolve_file(_config.find("profile", "t/outer"))
    assert got["controls"] == {"stx": {"drive": {"c.scr": {"frame": "frame"}}}}


def test_a_change_to_it_is_seen(define):
    define("outer", {"steps": [{"profile": "t/inner"}]})
    assert len(_steps("t/outer")) == 2
    define("inner", {"steps": [{"code": "line", "name": "nrzm"}]})
    import os
    import time
    f = _config.find("profile", "t/inner")
    os.utime(f, (time.time() + 5, time.time() + 5))
    assert [s["name"] for s in _steps("t/outer")] == ["nrzm"]


def test_one_that_includes_itself(define):
    define("a", {"steps": [{"profile": "t/b"}]})
    define("b", {"steps": [{"profile": "t/a"}]})
    with pytest.raises(ConfigError, match="include each other"):
        _steps("t/a")


def test_one_that_is_not_there(define):
    define("outer", {"steps": [{"profile": "t/innr"}]})
    with pytest.raises(ConfigError, match="no such profile"):
        _steps("t/outer")


# ---- a framed block of symbols

WORD = 0xF8DE_A558


def _framed(**over):
    spec = {"constellation": "qpsk", "word": WORD, "bits": 32, "length": 400, "threshold": 0.8, "errors": 3, **over}
    return {"steps": [{"framed": {k: v for k, v in spec.items() if v is not None}, "id": "uw"}]}


def test_the_steps_it_is():
    got = _config.resolve({"base": "profile", **_framed()})["steps"]
    w = {"word": WORD, "bits": 32}
    assert got == [{"sync": "find_word", "id": "uw", "length": 400, **w, "threshold": 0.8},
                   {"symbol": "constellation", "id": "uw.map", "name": "qpsk"},
                   {"sync": "find_word", "id": "uw.delimit", "length": 768, **w, "errors": 3}]


def test_unaligned():
    got = _config.resolve({"base": "profile", **_framed(unaligned=True)})["steps"]
    assert got[0]["before"] == 1 and got[0]["unaligned"] == 2
    assert got[2] == {"code": "insert", "id": "uw.edges", "lead": {"word": 0, "bits": 1}, "tail": {"word": WORD << 1, "bits": 33}}


def test_the_word_as_symbols():
    labels = [WORD >> s & 3 for s in range(30, -1, -2)]
    a = _config.resolve({"base": "profile", **_framed()})
    b = _config.resolve({"base": "profile", **_framed(word=None, bits=None, symbols=labels)})
    assert a == b


@pytest.mark.parametrize("over, says", [
    ({"symbols": [0, 1]}, "either"), ({"bits": None}, "needs `bits`"), ({"word": 1 << 40}, "does not fit"),
    ({"length": 16}, "no longer than its word"), ({"lenght": 16}, "no key 'lenght'"),
    ({"constellation": "bpsk", "unaligned": True}, "one bit"), ({"word": None, "bits": None, "symbols": [0, 7]}, "labels 0 to 3")])
def test_said_wrong(over, says):
    with pytest.raises(ConfigError, match=says):
        _config.resolve({"base": "profile", **_framed(**over)})


def test_receives():
    """Frames of the word and random data, as QPSK symbols: the data out, the word gone"""
    rng = np.random.default_rng(1)
    q = rp.symbol.load("qpsk")
    frames = []
    for _ in range(12):
        data = rng.integers(0, 2, 768).astype(bool)
        word = np.array([WORD >> s & 1 for s in range(31, -1, -1)], bool)
        frames.append((data, np.asarray((Data(np.concatenate((word, data)), flush=True) * q).data)))
    x = np.concatenate([s for _, s in frames]).astype(np.complex64)
    p = rp.profile.Profile.load("t", _config.resolve({"base": "profile", **_framed()}))
    got = np.asarray(p.rx()(Data(x, Fs=1.0, sps=1, flush=True)).bits()).astype(bool)
    want = np.concatenate([d for d, _ in frames])
    assert len(got) >= 10*768
    i = next(k for k in range(12) if np.array_equal(got[:768], frames[k][0]))
    np.testing.assert_array_equal(got[:10*768], want[i*768:(i + 10)*768])
