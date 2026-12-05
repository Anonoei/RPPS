"""Profile variants (a param's "choices") in blind analysis: rp.profile.variants, identify's match_profile"""
import json

import pytest

import rpps as rp
from rpps.analysis.identify import match_profile, _named

VARIANT = {
    "comment": "test: a convolutional code on QPSK or 8PSK",
    "params": {
        "modulation": {"default": "qpsk", "choices": {"qpsk": {"shape": "QPSK"}, "8psk": {"shape": "8PSK"}}},
        "rate": {"default": "1_2", "choices": ["1_2", "3_4"]},
        "payload": {"default": 32, "choices": [32, 64], "identify": False}},
    "steps": [
        {"symbol": "constellation", "shape": {"param": "modulation.shape"}},
        {"code": "conv", "name": {"expr": "'k7_171_133/' + rate"}}]}

@pytest.fixture
def layer(tmp_path, config_layer):
    f = tmp_path/"profile"/"test"/"variant.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(VARIANT))
    config_layer(tmp_path)

def test_variants_defaults_first_blind_false_left_out(layer):
    vs = rp.profile.variants("test/variant")
    assert vs[0] == {"modulation": "qpsk", "rate": "1_2"}
    assert len(vs) == 4 and {(v["modulation"], v["rate"]) for v in vs} == {("qpsk", "1_2"), ("qpsk", "3_4"),
                                                                           ("8psk", "1_2"), ("8psk", "3_4")}
    assert rp.profile.variants("test/variant", limit=3) == vs[:3]
    assert rp.profile.variants("dvbs/qpsk") == [{}] # no choices: the defaults alone

def test_match_profile_finds_a_variant(layer):
    steps = rp.profile.load("test/variant", modulation="8psk", rate="3_4").obj["steps"]
    name, got, params = match_profile(steps)
    assert name == "test/variant" and params == {"modulation": "8psk", "rate": "3_4"} and got == steps
    assert _named(name, params) == "test/variant (modulation=8psk, rate=3_4)"

def test_match_profile_without_a_match():
    assert match_profile([{"symbol": "constellation", "shape": "64QAM"}, {"code": "conv", "name": "k7_171_133/7_8"}]) == \
        (None, None, None)

AUTOS = ("dvbt/auto", "isdbt/auto", "dvbt2/auto", "drm/am", "drm/plus", "dab/auto", "dvbsh/tdm_auto")
COVERED = ("dvbt/native", "isdbt/native", "dvbt2/base", "dvbsh/tdm", "dab/mode1", "dab/mode2", "dab/mode3", "dab/mode4")

@pytest.mark.parametrize("name", AUTOS)
def test_what_a_profile_finds_itself_is_not_tried_value_by_value(name):
    assert rp.profile.variants(name) == ([{"mode": "e"}] if name == "drm/plus" else [{}]) # (DRM+ has the one mode, given)

def test_every_choice_is_still_there_for_a_check():
    every = rp.profile.variants("dvbt/auto", detected=True)
    assert {(v["mode"], v["guard"]) for v in every} >= {("2k", "1/32"), ("8k", "1/4")} and len(every) == 8
    assert rp.profile.check("dab/auto").variants == len(rp.profile.variants("dab/auto", detected=True))

def test_a_search_tries_the_profile_that_detects_not_the_ones_it_covers():
    tried = [n for n, _ in rp.profile.candidates()]
    assert all(tried.count(n) == 1 for n in AUTOS)
    assert not set(tried) & set(COVERED)

def test_a_covered_profile_is_still_loaded_and_tried_by_name():
    assert rp.profile.candidates(["dab/mode3"]) == [("dab/mode3", {})]
    assert len(rp.profile.candidates(["dvbt/native"])) > 1
    assert rp.profile.load("isdbt/native").steps

def test_a_search_leaves_out_a_profile_marked_so(layer, tmp_path):
    f = tmp_path/"profile"/"test"/"variant.json"
    f.write_text(json.dumps({**VARIANT, "identify": False}))
    child = tmp_path/"profile"/"test"/"child.json"
    child.write_text(json.dumps({"extends": "variant", "identify": True}))
    tried = {n for n, _ in rp.profile.candidates()}
    assert "test/child" in tried and "test/variant" not in tried
