"""Params picked by what was measured (a param's "from": "mod" or "rolloff"): rp.profile.matched, the variants a blind
search tries, and rp.profile.Decoder"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

import rpps as rp
from rpps.analysis import signal_profile as SP
from rpps.analysis.identify import identify, match_profile

MEASURED = {
    "comment": "test: PSK of a measured modulation and roll-off",
    "params": {
        "modulation": {"default": "qpsk", "from": "mod",
                       "choices": {"qpsk": {"name": "qpsk"}, "8psk": {"name": "8psk"}}},
        "rolloff": {"default": "0p35", "from": "rolloff",
                    "choices": {"0p35": {"rolloff": 0.35, "pulse": "rrc/0p35"},
                                "0p20": {"rolloff": 0.20, "pulse": "rrc/0p20"}}}},
    "steps": [
        {"wave": "shape", "pulse": {"param": "rolloff.pulse"}, "sps": 4},
        {"sync": "timing"},
        {"symbol": "constellation", "name": {"param": "modulation.name"}},
        {"code": "conv", "name": "k7_171_133/3_4"}]}

def put(tmp_path, name, obj):
    f = tmp_path/"profile"/"test"/f"{name}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(obj))

@pytest.fixture
def layer(tmp_path, config_layer):
    put(tmp_path, "measured", MEASURED)
    config_layer(tmp_path)
    return tmp_path

# ---- matching

def test_each_param_is_picked_by_its_own_measurement(layer):
    got = rp.profile.matched("test/measured", {"mod": "8psk", "rolloff": 0.23})
    assert got == {"modulation": "8psk", "rolloff": "0p20"}
    assert rp.profile.matched("test/measured", {"rolloff": 0.31}) == {"rolloff": "0p35"}
    assert rp.profile.matched("test/measured", {"mod": "QPSK"}) == {"modulation": "qpsk"}

def test_what_matches_nothing_or_was_not_measured_picks_nothing(layer):
    assert rp.profile.matched("test/measured", {"mod": "16qam", "rolloff": None}) == {}
    assert rp.profile.matched("test/measured", {}) == {}

def test_a_measured_param_is_tried_once(layer):
    V = rp.profile.variants
    assert len(V("test/measured")) == 4
    one = V("test/measured", measured={"mod": "8psk"})
    assert len(one) == 2 and {v["modulation"] for v in one} == {"8psk"}
    assert V("test/measured", measured={"mod": "8psk", "rolloff": 0.19}) == [{"modulation": "8psk", "rolloff": "0p20"}]
    got = rp.profile.candidates(names=["test/measured"], measured={"mod": "qpsk"})
    assert [v["modulation"] for _, v in got] == ["qpsk", "qpsk"]

def test_a_measurement_picks_even_a_param_a_search_leaves_alone(layer):
    obj = json.loads(json.dumps(MEASURED))
    obj["params"]["rolloff"]["blind"] = False
    put(layer, "quiet", obj)
    assert all("rolloff" not in v for v in rp.profile.variants("test/quiet"))
    assert all(v["rolloff"] == "0p20" for v in rp.profile.variants("test/quiet", measured={"rolloff": 0.2}))

def test_list_choices_are_their_own_values(layer):
    obj = {"params": {"beta": {"default": 0.35, "from": "rolloff", "choices": [0.35, 0.2]}},
           "steps": [{"symbol": "constellation", "name": "psk/qpsk"}]}
    put(layer, "listed", obj)
    assert rp.profile.matched("test/listed", {"rolloff": 0.23}) == {"beta": 0.2}

@pytest.mark.parametrize("spec", [
    {"default": "a", "from": "baud", "choices": ["a"]},
    {"default": "a", "from": "mod"},
    {"default": "wide", "from": "rolloff", "choices": ["wide"]}])
def test_a_from_that_can_never_pick_is_refused_at_load(layer, spec):
    put(layer, "bad", {"params": {"p": spec}, "steps": [{"symbol": "constellation", "name": "psk/qpsk"}]})
    with pytest.raises(rp.errors.ConfigError, match="from"):
        rp.profile.load("test/bad")
    with pytest.raises(rp.errors.ConfigError, match="from"):
        rp.profile.info("test/bad")

# ---- the blind search

def eight(layer):
    """The profile with a code no shipped 8PSK profile has, so that it is the one named"""
    obj = json.loads(json.dumps(MEASURED))
    obj["steps"][3]["name"] = "k7_171_133/7_8"
    put(layer, "eight", obj)
    return rp.profile.load("test/eight", modulation="8psk")

def test_match_profile_takes_the_measured_roll_off(layer):
    steps = eight(layer).obj["steps"]
    name, got, params = match_profile(steps, measured={"rolloff": 0.21})
    assert name == "test/eight" and params == {"modulation": "8psk", "rolloff": "0p20"}
    assert got[0]["pulse"] == "rrc/0p20"
    assert match_profile(steps)[2]["rolloff"] == "0p35" # (not measured: the default first, as before)

def test_identify_names_the_profile_at_the_measured_roll_off(layer, rng):
    p = eight(layer)
    d = rp.Data(rng.integers(0, 2, 30000).astype(bool))
    for how, op in p.tx():
        if how == "*":
            d = d*op
    s = np.asarray(d.data)
    s = (s + 0.05*(rng.normal(size=len(s)) + 1j*rng.normal(size=len(s)))).astype(np.complex64)
    got = identify(s, "8psk", differential=False, rolloff=0.21)
    assert got.profile_name == "test/eight" and got.profile_params["rolloff"] == "0p20"

def test_framed_builds_the_measured_choice(layer, rng, monkeypatch):
    """A frame-sync profile of the user's: only the choice measured is tried, and named with it"""
    put(layer, "pl", {"extends": "dvbs2/normal", "params": {
        "edge": {"default": "0p35", "from": "rolloff", "choices": ["0p35", "0p20"]}}})
    frames = [{"modcod": 4, "pilots": 1, "sis": 1, "isi": 0}]*6
    p = rp.profile.load("dvbs2/normal")
    dfl = rp.profile.table("dvbs2/modcod").row({**frames[0], "short": 0})["kbch"] - 80
    o = p.tx()(rp.Data(rng.integers(0, 2, dfl*len(frames)).astype(bool), Fs=1e6, sps=1, flush=True), fields=frames)
    y = rp.Data(o.data, Fs=o.Fs, sps=o.sps, delay=o.delay, flush=True) + rp.wave.Matched(rp.signal.filters.load("pulse/rrc/0p35"))
    z = np.tile(np.asarray(y.data)[::o.sps], 3)
    real, tried = rp.profile.load, []
    def load(name, *a, **k):
        if name == "test/pl":
            tried.append(k.get("edge"))
        return real(name, *a, **k)
    monkeypatch.setattr(rp.profile, "load", load)
    det = SimpleNamespace(cfo=0.0, baud=1e6, mod="qpsk", rolloff=0.19)
    got = {t[0]: t[4] for t in SP.framed(z, det, skip=0)}
    assert tried == ["0p20"] and got["test/pl"]["edge"] == "0p20"
