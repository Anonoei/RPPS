"""Every step kind and sync method declares its keys: checked at load, printed, and written as a JSON Schema"""
import json
from pathlib import Path

import numpy as np
import pytest

import rpps as rp
from rpps import _config
from rpps.cli import main
from rpps.errors import ConfigError, ConfigWarning
from rpps.profile import steps
from rpps.profile.steps import _core

Rep = rp.base.types.Rep


def build(spec, **ctx):
    return steps.build(spec, Rep.SAMPLES, steps.context(**ctx))

def test_every_shipped_kind_and_method_declares_its_keys():
    missing = [(c, k) for c, kinds in steps.kinds().items() for k in kinds
               if (c, k) not in _core.KEYS]
    missing += [(k, m) for k in _core.METHODS for m in steps.methods(k) if (k, m) not in _core.METHOD_KEYS]
    assert missing == []

def test_the_tests_catch_a_key_a_builder_reads_undeclared(monkeypatch):
    def builder(kind, spec, rep, ctx):
        spec.get("hidden")
        return [], [], rep
    monkeypatch.setitem(steps.REGISTRY["signal"], "sly", builder)
    monkeypatch.setitem(_core.KEYS, ("signal", "sly"), {})
    assert _config.current.STRICT
    with pytest.raises(AssertionError, match="'hidden'"):
        build({"signal": "sly"})

@pytest.mark.parametrize("spec, said", [
    ({"code": "diversity", "unit": 7}, "needs 'step', 'copies'"),
    ({"wave": "shape", "pulse": "rrc/0p35", "sps": "four"}, "'sps' takes a number, not 'four'"),
    ({"signal": "decimate", "ratio": 2.5}, "'ratio' takes a whole number"),
    ({"wave": "ssb", "sideband": "both"}, "'sideband' is one of usb, lsb"),
    ({"code": "diversity", "unit": 7, "stepp": 1, "copies": [0]}, "needs 'step'; is 'stepp' meant to be 'step'"),
    ({"sync": "carrier", "method": "dd"}, "sync carrier dd: needs 'constellation'"),
    ({"sync": "timing", "window": "long"}, "sync timing oerder_meyr: 'window' takes a number"),
    ({"sync": "tone"}, "needs 'freq'"),
])
def test_a_wrong_step_says_what_is_wrong(spec, said):
    with pytest.raises(ConfigError, match=said):
        build(spec)

def test_null_leaves_the_default_and_numpy_values_will_do():
    build({"wave": "am", "alpha": None})
    build({"signal": "decimate", "ratio": np.int64(2)})

def test_a_setting_from_the_defaults_counts():
    spec = {"sync": "carrier", "method": "dd"}
    build(spec, defaults={"carrier": {"constellation": "psk/qpsk"}})
    with pytest.raises(ConfigError, match="'window' takes"):
        build(spec, overrides={"carrier": {"constellation": "psk/qpsk", "window": [1]}})

def test_an_unknown_key_is_suggested(tmp_path, config_layer):
    f = tmp_path / "profile" / "mine" / "p.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"comment": "x", "steps": [{"sync": "timing", "windw": 1e-3}]}))
    config_layer(tmp_path)
    with pytest.warns(ConfigWarning, match="did you mean 'window'"):
        rp.profile.load("mine/p")

def test_your_own_kind_declares_too(monkeypatch):
    monkeypatch.setattr(_core, "KEYS", dict(_core.KEYS))
    monkeypatch.setitem(steps.REGISTRY, "signal", dict(steps.REGISTRY["signal"]))
    steps.register_step("signal", "gain", keys={"k": "float! the gain"})(lambda kind, spec, rep, ctx: ([], [], rep))
    with pytest.raises(ConfigError, match="needs 'k'"):
        build({"signal": "gain"})
    build({"signal": "gain", "k": 2})
    with pytest.raises(ValueError, match="no type"):
        steps.Key.of("number the gain")

def test_the_command_says_what_a_step_takes(capsys):
    assert main(["steps", "sync", "timing", "mat"]) == 0
    out = capsys.readouterr().out
    assert "relock" in out and "windows off" in out
    assert main(["steps", "wave"]) == 0 and "wave shape" in capsys.readouterr().out
    assert main(["steps", "sync", "timing", "matt"]) == 1 and "did you mean 'mat'" in capsys.readouterr().err
    assert "### sync timing method mat" in steps.reference()

def test_the_schema(tmp_path):
    assert main(["schema", "-o", str(tmp_path / "s.json")]) == 0
    s = json.loads((tmp_path / "s.json").read_text())
    assert "decimate" in s["$defs"]["step"]["properties"]["signal"]["enum"]
    jsonschema = pytest.importorskip("jsonschema")
    v = jsonschema.Draft7Validator(s)
    for f in sorted((_config.PATH_CONFIG / "profile").rglob("*.json")):
        errors = [f"{list(e.path)}: {e.message[:200]}" for e in v.iter_errors(json.loads(f.read_text()))]
        assert not errors, (f, errors[:3])
    for bad in ([{"signal": "decimate"}], [{"signal": "decimate", "ratio": "x"}], [{"signal": "decimate", "ratio": 2, "rat": 1}],
                [{"signal": "decimat", "ratio": 2}]):
        assert not v.is_valid({"steps": bad}), bad
    assert v.is_valid({"steps": [{"signal": "decimate", "ratio": {"param": "r"}}]})

def test_every_top_level_key_of_a_profile_is_listed(capsys):
    from rpps.profile._schema import KEYS
    have = {k for f in (Path(rp.__file__).parents[2]/"config"/"profile").glob("*/*.json") for k in json.loads(f.read_text())}
    assert have and have <= set(KEYS)
    assert main(["keys", "profile"]) == 0
    said = capsys.readouterr().out
    assert all(f"  {k} " in said for k in KEYS)
