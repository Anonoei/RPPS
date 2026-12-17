"""Every step kind and sync method declares its keys: checked at load, printed, and written as a JSON Schema"""
import inspect
import json
from operator import attrgetter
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

def test_a_step_that_is_one_class_takes_only_its_arguments():
    for path, keys, rename, fixed in _core.BUILT_FROM.values():
        takes = inspect.signature(attrgetter(path)(rp)).parameters
        assert {*(rename.get(k, k) for k in keys), *fixed} <= set(takes), path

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
    ({"signal": "resample", "down": 2.5, "taps": 0}, "'down' takes a whole number"),
    ({"wave": "ssb", "sideband": "both"}, "'sideband' is one of usb, lsb"),
    ({"code": "diversity", "unit": 7, "stepp": 1, "copies": [0]}, "needs 'step'; is 'stepp' meant to be 'step'"),
    ({"sync": "carrier", "method": "dd"}, "sync carrier dd: needs 'constellation'"),
    ({"sync": "timing", "window_s": "long"}, "sync timing oerder_meyr: 'window_s' takes a number"),
    ({"sync": "tone"}, "needs 'freq'"),
])
def test_a_wrong_step_says_what_is_wrong(spec, said):
    with pytest.raises(ConfigError, match=said):
        build(spec)

def test_null_leaves_the_default_and_numpy_values_will_do():
    build({"wave": "am", "alpha": None})
    build({"signal": "resample", "down": np.int64(2), "taps": 0})

def test_a_setting_from_the_defaults_counts():
    spec = {"sync": "carrier", "method": "dd"}
    build(spec, defaults={"carrier": {"constellation": "psk/qpsk"}})
    with pytest.raises(ConfigError, match="'window_symbols' takes"):
        build(spec, overrides={"carrier": {"constellation": "psk/qpsk", "window_symbols": [1]}})

def test_an_unknown_key_is_suggested(tmp_path, config_layer):
    f = tmp_path / "profile" / "mine" / "p.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"comment": "x", "steps": [{"sync": "timing", "windw_s": 1e-3}]}))
    config_layer(tmp_path)
    with pytest.warns(ConfigWarning, match="did you mean 'window_s'"):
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
    assert "misses" in out and "windows off" in out
    assert main(["steps", "wave"]) == 0 and "wave shape" in capsys.readouterr().out
    assert main(["steps", "sync", "timing", "matt"]) == 1 and "did you mean 'mat'" in capsys.readouterr().err
    assert "### sync timing method mat" in steps.reference()

def test_the_schema(tmp_path):
    assert main(["schema", "-o", str(tmp_path / "s.json")]) == 0
    s = json.loads((tmp_path / "s.json").read_text())
    assert "resample" in s["$defs"]["step"]["properties"]["signal"]["enum"]
    jsonschema = pytest.importorskip("jsonschema")
    v = jsonschema.Draft7Validator(s)
    for f in sorted((_config.PATH_CONFIG / "profile").rglob("*.json")):
        errors = [f"{list(e.path)}: {e.message[:200]}" for e in v.iter_errors(json.loads(f.read_text()))]
        assert not errors, (f, errors[:3])
    for bad in ([{"signal": "resample"}], [{"signal": "resample", "down": "x", "taps": 0}], [{"signal": "resample", "down": 2, "taps": 0, "rat": 1}],
                [{"signal": "decimat", "ratio": 2}]):
        assert not v.is_valid({"steps": bad}), bad
    assert v.is_valid({"steps": [{"signal": "resample", "down": {"param": "r", "taps": 0}}]})

def test_every_top_level_key_of_a_profile_is_listed(capsys):
    from rpps.profile._schema import KEYS
    have = {k for f in (Path(rp.__file__).parents[2]/"config"/"profile").glob("*/*.json") for k in json.loads(f.read_text())}
    assert have and have <= set(KEYS)
    assert main(["keys", "profile"]) == 0
    said = capsys.readouterr().out
    assert all(f"  {k} " in said for k in KEYS)

def test_a_key_the_methods_of_a_kind_take_as_different_types_takes_them_all():
    """sync timing: `preamble` takes `word` as a number or text, `word` as a list of levels: a profile with either is valid"""
    word = _core.step_keys("sync", "timing")["word"]
    assert "any" in word.type.split("|") or "list" in word.type.split("|")

def test_a_failed_step_names_every_mistake_of_it():
    """a wrong value says what the key is for, and a key the step does not take what it may have meant: all in one error"""
    with pytest.raises(ConfigError) as e:
        rp.profile.steps.build({"sync": "tone", "search": "lots", "frequency": 1}, None, {"params": {}})
    text = str(e.value)
    assert "'search' takes a number, not 'lots'" in text and "does not take 'frequency' (did you mean 'freq'?)" in text

def test_a_param_with_a_key_that_is_not_one_is_warned_about():
    obj = {"params": {"sps": {"deafult": 2, "type": "int"}}}
    with pytest.warns(ConfigWarning, match=r"param sps: 'deafult'.*did you mean 'default'"):
        _config.params.typed(obj, {"sps": 2})

def test_the_schema_lists_the_methods_of_a_sync_kind_with_what_each_does():
    s = rp.profile.schema()
    rule = next(r for r in s["$defs"]["step"]["allOf"] if r.get("if", {}).get("properties", {}).get("sync", {}).get("const") == "timing")
    names = rule["then"]["properties"]["method"]["anyOf"][0]
    assert set(names["enum"]) == set(_core.METHODS["timing"]) and "word" in names["enum"]
    assert len(names["enumDescriptions"]) == len(names["enum"]) and all(names["enumDescriptions"])

def test_every_step_says_what_it_does():
    from rpps.profile.steps import REGISTRY, _describe
    silent = [title for category in REGISTRY for title, about, _ in _describe.sections(category)
              if not about and title.split()[1] not in ("class",)
              and REGISTRY[category].get(title.split()[1], _describe.sections).__module__.startswith("rpps.")]
    assert not silent

def test_a_profile_says_its_resource_map_once():
    """`defaults.map` is the map of the OFDM steps that name none; a step that names one, or gives its FFT, keeps its own"""
    from rpps.profile.steps._core import mapped
    d = {"map": {"name": "a/b", "args": {"cp": 8}}}
    assert mapped({"symbol": "carriers"}, d) == {"symbol": "carriers", "map": "a/b", "args": {"cp": 8}}
    assert mapped({"sync": "equalize", "method": "pilots"}, {"map": "a/b"})["map"] == "a/b"
    for own in ({"symbol": "carriers", "map": "c/d"}, {"wave": "ofdm", "n_fft": 64}, {"sync": "preamble"},
                {"sync": "equalize"}, {"symbol": "constellation"}):
        assert mapped(own, d) is own

def test_timing_feeds_a_fractionally_spaced_equalizer():
    """A timing step gives the equalizer right after it its samples a symbol, unless it says `out` itself"""
    from rpps.profile.steps._core import context, timing_for
    eq, ctx = {"sync": "equalize", "sps": 2}, context()
    assert timing_for({"sync": "timing"}, eq, ctx)["out"] == 2
    for spec, after in (({"sync": "timing", "out": 1}, eq), ({"sync": "timing"}, {"sync": "equalize"}),
                        ({"sync": "timing", "method": "mm"}, eq), ({"sync": "carrier"}, eq)):
        assert timing_for(spec, after, ctx) is spec

@pytest.mark.parametrize("step, word", [
    ({"period": 16, "markers": [0x1b], "polarity": False}, None),
    ({"period": 128, "check": {"all": [{"word": "0xb38", "bits": 12, "at": [0]}]}}, None),
    ({"period": 128, "check": {"same": [128], "bits": 12}, "send": {"word": "0xb38"}}, "given")])
def test_find_period_sends_its_framing(step, word):
    """A `find_period` that says `send` writes its framing on transmit, and finds it again"""
    period = 128
    step = {"sync": "find_period", "id": "frame", "send": True, "acquire_periods": 8, "threshold": 0.95, **step}
    p = rp._config.load_obj("profile", "test/framed", {"base": "profile", "steps": [step, {"code": "take", "every": period, "first": 16, "count": period - 16}]})
    sent = np.random.default_rng(3).integers(0, 2, 60*(period - 16)).astype(bool)
    bits = p.tx()(rp.Data(sent, flush=True))
    assert len(bits.data) == 60*period
    back = np.asarray((p.rx()(rp.Data(np.asarray(bits.data), flush=True))).data).astype(bool)
    assert len(back) >= 40*(period - 16) and np.array_equal(back, sent[len(sent) - len(back):])
