"""Params picked by what was measured (a param's "from": "mod" or "rolloff"): rp.profile.matched, the variants a blind
search tries, and rp.profile.Decoder"""
import json

import pytest

import rpps as rp

MEASURED = {
    "comment": "test: PSK of a measured modulation and roll-off",
    "params": {
        "modulation": {"default": "qpsk", "from": "mod",
                       "choices": {"qpsk": {"name": "psk/qpsk"}, "8psk": {"name": "psk/8psk"}}},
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
