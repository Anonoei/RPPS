"""Mistakes in definitions and profiles say where they are and what was likely meant"""
import json

import pytest

import rpps as rp
from rpps.errors import ConfigError

STEPS = [{"wave": "shape", "pulse": "rrc/0p35", "sps": 4}, {"sync": "timing"},
         {"symbol": "constellation", "name": "psk/qpsk"}, {"code": "conv", "name": "k7_171_133/1_2"}]


@pytest.fixture
def write(tmp_path, config_layer):
    """A profile mine/p in a user layer: its steps (or text as it is)"""
    (tmp_path / "profile" / "mine").mkdir(parents=True)
    config_layer(tmp_path)
    def put(steps, text=None):
        f = tmp_path / "profile" / "mine" / "p.json"
        f.write_text(text if text is not None else json.dumps({"comment": "x", "steps": steps}))
        return f
    return put

def changed(i, **keys):
    return [({**s, **keys} if n == i else s) for n, s in enumerate(STEPS)]

def test_bad_json_names_the_file_and_line(write):
    f = write(None, '{"steps": [\n {"sync": "timing"}\n {}]}') # (a missing comma: every Python places it alike)
    with pytest.raises(ConfigError, match=rf"{f.name}:3:2"):
        rp.profile.load("mine/p")

def test_a_step_error_names_the_profile_and_step(write):
    write([STEPS[0], STEPS[1], STEPS[2], {"code": "conv", "id": "viterbi"}])
    with pytest.raises(ConfigError, match=r"profile mine/p: step 4 'viterbi' \(code conv\): .*needs 'name'"):
        rp.profile.load("mine/p")

def test_a_value_of_the_wrong_type_is_a_config_error(write):
    write(changed(0, sps="four"))
    with pytest.raises(ConfigError, match="step 1"):
        rp.profile.load("mine/p")

def test_every_failed_step_is_reported(write):
    write([STEPS[0], STEPS[1], {"symbol": "constellation", "name": "psk/qpks"}, {"code": "conv", "name": "k7_171_133/1_3x"}])
    with pytest.raises(ConfigError) as e:
        rp.profile.load("mine/p")
    assert "2 steps failed" in str(e.value) and "step 3" in str(e.value) and "step 4" in str(e.value)
    assert "did you mean 'psk/qpsk'" in str(e.value)

def test_a_missing_definition_stays_file_not_found(write):
    write(changed(3, name="k7_171_133/9_10"))
    with pytest.raises(FileNotFoundError, match="step 4"):
        rp.profile.load("mine/p")

def test_steps_that_cannot_follow_each_other(write):
    write([STEPS[0], STEPS[1], STEPS[3], STEPS[2]])
    with pytest.raises(ConfigError, match="step 4 .*takes SYMBOLS, but step 'conv' gives DATA"):
        rp.profile.load("mine/p")

def test_the_first_step_takes_what_the_source_gives(write):
    write(STEPS[2:])
    rp.profile.load("mine/p")

def test_a_branch_says_which(write):
    write([*STEPS[:3], {"branch": "b", "branches": {"one": [{"code": "conv", "id": "v"}]}}])
    with pytest.raises(ConfigError, match="branch 'one' step 1 'v'"):
        rp.profile.load("mine/p")

@pytest.mark.parametrize("steps, near", [
    (changed(1, sync="timming"), "'timing'"),
    (changed(1, method="oerder_meyer"), "'oerder_meyr'"),
])
def test_a_misspelt_kind_is_suggested(write, steps, near):
    write(steps)
    with pytest.raises(ConfigError, match=f"did you mean {near}"):
        rp.profile.load("mine/p")

def test_a_misspelt_profile_and_param_are_suggested(write):
    with pytest.raises(FileNotFoundError, match="did you mean 'dvbs/qpsk'"):
        rp.profile.load("dvbs/qpks")
    with pytest.raises(ConfigError, match="did you mean 'sps'"):
        rp.profile.load("ieee802154/2450", spss=8)

def test_a_misspelt_definition_is_suggested():
    for load, ref, near in ((rp.symbol.load, "psk/qpks", "psk/qpsk"), (rp.code.load, "block/rs/204_187", "block/rs/204_188"),
                            (rp.link.load, "crc/crc32_mpg2", "crc32_mpeg2")):
        with pytest.raises((ConfigError, FileNotFoundError), match=f"did you mean.*{near}"):
            load(ref)

def test_close_names():
    from rpps import _config
    have = ["psk/qpsk", "psk/bpsk", "qam/16qam"]
    assert _config.close("qpks", have)[0] == "psk/qpsk"
    assert _config.close("zzzzzz", have) == []

# ---- a user's own files

@pytest.fixture
def layer(tmp_path, config_layer):
    """put(path, text): a file of a user layer"""
    config_layer(tmp_path)
    def put(path, text):
        f = tmp_path / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
        return f
    return put

@pytest.mark.parametrize("text", ['{"width": 16, "poly": "0x1021",}', '[1, 2]'], ids=["syntax", "not an object"])
def test_a_broken_file_fails_alone(layer, text):
    layer("crc/broken.json", text)
    assert rp.load("crc/crc32_mpeg2") is not None
    assert "crc32_mpeg2" in rp._config.ls("crc")["crc"]
    with pytest.raises(ConfigError, match="broken.json"):
        rp.load("crc/broken")

def test_a_misspelt_required_key_says_which_was_meant(layer):
    layer("crc/mine.json", '{"widht": 16, "poly": "0x1021", "comment": "x"}')
    with pytest.raises(ConfigError, match="needs 'width'; is 'widht' meant to be 'width'"):
        rp.load("crc/mine")

def test_check_says_a_folder_is_no_resource(tmp_path, config_layer, capsys):
    from rpps.cli import main
    (tmp_path / "crcs").mkdir()
    (tmp_path / "crcs" / "mine.json").write_text('{"width": 16, "poly": 1}')
    assert main(["check", str(tmp_path)]) == 1
    assert "'crcs' is not a resource's folder; did you mean 'crc'" in capsys.readouterr().out

def test_a_pulse_without_a_type_says_it_needs_one(layer):
    layer("pulse/mine.json", '{"beta": 0.3, "comment": "x"}')
    with pytest.raises(ConfigError, match="needs 'type'"):
        rp.load("pulse/mine")
