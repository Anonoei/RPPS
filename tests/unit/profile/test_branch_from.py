"""A branch step with "from": a param of its name whose choices are the branches, the chosen one's steps in its place"""
import json

import numpy as np
import pytest

import rpps as rp

CHOSEN = {
    "comment": "test: the symbols and code of the branch chosen",
    "steps": [
        {"wave": "shape", "pulse": "rrc/0p35", "sps": 4},
        {"sync": "timing"},
        {"branch": "psk", "from": "mod", "default": "qpsk", "branches": {
            "qpsk": [{"symbol": "constellation", "id": "map", "name": "psk/qpsk"}],
            "8psk": [{"symbol": "constellation", "id": "map", "name": "psk/8psk"},
                     {"code": "scramble", "id": "mix", "name": "additive/ccsds"}]}},
        {"code": "conv", "id": "fec", "name": "k7_171_133/7_8"}]}

def put(tmp_path, name, obj):
    f = tmp_path/"profile"/"test"/f"{name}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(obj))

@pytest.fixture
def layer(tmp_path, config_layer):
    put(tmp_path, "chosen", CHOSEN)
    config_layer(tmp_path)
    return tmp_path

def ids(p):
    return [s.id for s in p.steps]

def test_the_chosen_branch_joins_the_chain(layer):
    assert ids(rp.profile.load("test/chosen")) == ["shape", "timing", "map", "fec"]
    p = rp.profile.load("test/chosen", psk="8psk")
    assert ids(p) == ["shape", "timing", "map", "mix", "fec"]
    assert not any(s.category == "branch" for s in p.steps)
    with pytest.raises(rp.errors.ConfigError, match="psk"):
        rp.profile.load("test/chosen", psk="16qam")

def test_it_is_a_param_a_measurement_picks_and_a_search_tries(layer):
    assert rp.profile.info("test/chosen").params["psk"] == {"default": "qpsk", "comment": None, "choices": ["qpsk", "8psk"]}
    assert rp.profile.variants("test/chosen") == [{"psk": "qpsk"}, {"psk": "8psk"}]
    assert rp.profile.matched("test/chosen", {"mod": "8psk"}) == {"psk": "8psk"}

def test_without_a_default_the_first_branch_and_a_branch_may_be_empty(layer):
    obj = json.loads(json.dumps(CHOSEN))
    step = obj["steps"][2]
    del step["default"]
    step.update({"branch": "extra", "from": "baud",
                 "branches": {"4800": [], "9600": [{"code": "scramble", "id": "mix", "name": "additive/ccsds"}]}})
    obj["steps"].insert(2, {"symbol": "constellation", "id": "map", "name": "psk/qpsk"})
    put(layer, "numbered", obj)
    assert ids(rp.profile.load("test/numbered")) == ["shape", "timing", "map", "fec"]
    assert rp.profile.matched("test/numbered", {"baud": 9500}) == {"extra": "9600"}
    for given in ("9600", 9600): # (a number names the branch of that text)
        assert ids(rp.profile.load("test/numbered", extra=given)) == ["shape", "timing", "map", "mix", "fec"]

def test_a_blind_false_branch_stays_at_its_default(layer):
    obj = json.loads(json.dumps(CHOSEN))
    obj["steps"][2]["identify"] = False
    put(layer, "quiet", obj)
    assert rp.profile.variants("test/quiet") == [{}]

def test_a_when_on_the_branch_step_and_on_a_step_in_it_both_hold(layer):
    obj = json.loads(json.dumps(CHOSEN))
    obj["params"] = {"on": {"default": True}, "mixed": {"default": True}}
    obj["steps"][2]["when"] = "on"
    obj["steps"][2]["branches"]["8psk"][1]["when"] = "mixed"
    put(layer, "gated", obj)
    file = rp._config.find("profile", "test/gated")
    def kept(**k):
        return [x.get("id") for x in rp._config.resolve_file(file, {"psk": "8psk", **k})["steps"] if "id" in x]
    assert kept() == ["map", "mix", "fec"]
    assert kept(mixed=False) == ["map", "fec"]
    assert kept(on=False) == ["fec"]

def test_a_child_patches_a_step_beside_the_branch_and_the_branch_itself(layer):
    put(layer, "child", {"extends": "test/chosen", "steps": {"fec": {"name": "k7_171_133/5_6"}, "psk": {"default": "8psk"}}})
    p = rp.profile.load("test/child")
    assert ids(p) == ["shape", "timing", "map", "mix", "fec"] and p.obj["steps"][-1]["name"] == "k7_171_133/5_6"

def test_a_definition_given_as_a_dict_reads_the_same(layer):
    obj = rp._config.resolve(json.loads(json.dumps(CHOSEN)), {"psk": "8psk"})
    assert [s.get("id") for s in obj["steps"]] == [None, None, "map", "mix", "fec"]

@pytest.mark.parametrize("change,says", [
    ({"default": "16qam"}, "default"), ({"branches": {}}, "branches"), ({"frame": 8}, "frame"),
    ({"branch": "taken"}, "taken"), ({"branch": "a b"}, "name"), ({"from": "colour"}, "from")])
def test_a_branch_with_from_that_cannot_work_is_refused(layer, change, says):
    obj = json.loads(json.dumps(CHOSEN))
    obj["params"] = {"taken": {"default": 1}}
    obj["steps"][2].update(change)
    put(layer, "bad", obj)
    with pytest.raises(rp.errors.ConfigError, match=says):
        rp.profile.load("test/bad")

def test_a_branch_without_from_is_as_it_was():
    p = rp.profile.load("p25/tsdu")
    assert p.steps[-1].category == "branch" and "p25_fs" in str(p.obj)

def test_the_chosen_chain_runs_as_the_same_chain_written_out(layer, rng):
    plain = json.loads(json.dumps(CHOSEN))
    plain["steps"][2:3] = CHOSEN["steps"][2]["branches"]["8psk"]
    put(layer, "plain", plain)
    bits = rp.Data(rng.integers(0, 2, 70000).astype(bool), sps=1, flush=True)
    chosen, written = (rp.profile.load(n, **k) for n, k in (("test/chosen", {"psk": "8psk"}), ("test/plain", {})))
    sent = np.asarray(chosen.tx()(bits).data)
    assert np.array_equal(sent, np.asarray(written.tx()(bits).data))
    s = rp.Data(sent, sps=4, flush=True)
    got = np.asarray(chosen.rx()(s).data)
    assert len(got) > 50000 and np.array_equal(got, np.asarray(written.rx()(s).data))

def test_the_schema_takes_it():
    jsonschema = pytest.importorskip("jsonschema")
    from rpps.profile._schema import schema
    jsonschema.validate(CHOSEN, schema())
