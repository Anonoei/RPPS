"""rp.profile.check and `rpps check`: whether a definition is right, said at once"""
import json

import pytest

import rpps as rp
from rpps.cli import main
from rpps.errors import ConfigError

STEPS = [{"wave": "shape", "pulse": "rrc/0p35", "sps": 4}, {"sync": "timing"},
         {"symbol": "constellation", "name": "psk/qpsk"}, {"code": "uncoded"}]


def write(root, steps, name="p", **more):
    f = root / "profile" / "mine" / f"{name}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"comment": "x", **more, "steps": steps}))
    return f



def test_a_file_is_checked_where_it_lies(tmp_path):
    roots = rp._config.roots()
    r = rp.profile.check(write(tmp_path, STEPS))
    assert r.ok and r.variants == 1 and r.transmits is True
    assert [s["id"] for s in r.steps] == ["shape", "timing", "constellation", "uncoded"]
    assert rp._config.roots() == roots # (the layer was the call's)


def test_a_file_outside_a_config_directory(tmp_path):
    f = tmp_path / "loose.json"
    f.write_text("{}")
    with pytest.raises(ConfigError, match="not in a config directory"):
        rp.profile.check(f)


def test_everything_wrong_is_listed(tmp_path):
    steps = [{**STEPS[0], "spss": 4}, STEPS[1], {"symbol": "constellation", "name": "psk/qpks"},
             {"code": "conv"}]
    r = rp.profile.check(write(tmp_path, steps))
    assert not r.ok and len(r.errors) == 1 and "step 3" in r.errors[0] and "step 4" in r.errors[0]
    r = rp.profile.check(write(tmp_path, [steps[0], *STEPS[1:]]))
    assert r.ok and any("'spss'" in w for w in r.warnings)


def test_a_mistake_one_choice_reaches(tmp_path):
    params = {"mod": {"default": "qpsk", "choices": {"qpsk": {"name": "psk/qpsk"}, "other": {"name": "psk/nope"}}}}
    steps = [*STEPS[:2], {"symbol": "constellation", "name": {"param": "mod.name"}}]
    r = rp.profile.check(write(tmp_path, steps, params=params))
    assert r.variants == 1 and len(r.errors) == 1 and "(with mod=other)" in r.errors[0]
    assert rp.profile.check(write(tmp_path, steps, params=params), mod="qpsk").ok


@pytest.mark.parametrize("name, params, n", [("ax25/afsk1200", {"centre": 0}, 200), ("ble/adv", {}, 20)])
def test_a_loopback_gets_the_data_back(name, params, n):
    r = rp.profile.check(name, loopback=True, data_bytes=n, **params)
    got, of = r.loopback["recovered"]
    assert r.loopback["error"] is None and got == of > 0, r.text()
    assert all(ok == count for count, ok in r.loopback["messages"].values())


LONG = {"gps/l2c": "74 M samples, 6 GB", "gps/l5": "246 M samples, 6 GB, a minute"} # (a message 12 s / 6 s at Mchip/s)

def _looped():
    return [pytest.param(n, marks=pytest.mark.slow) if n in LONG else n
            for n in (f"{fam}/{m}" for fam, modes in rp.profile.ls().items() for m in modes)
            if rp._config.read(rp._config.find("profile", n)).get("loopback")]

@pytest.mark.parametrize("name", _looped())
def test_every_profiles_own_loopback_works(name):
    """What a profile's "loopback" says is a transmission it receives: messages that pass, or most of the data back"""
    r = rp.profile.check(name, loopback=True)
    b = r.loopback
    assert r.ok and b["error"] is None, r.text()
    got, of = b["recovered"] or (0, 0)
    assert any(ok for _, ok in b["messages"].values()) or got > of//2, r.text()

def test_over_the_air():
    """The loopback through a pysdrlib air: a run a lead (and one ending with the signal), each found in full here"""
    r = rp.profile.check("ble/adv", air={"leads": (0, 3000), "snr": 25.0, "offset": 2e3})
    a = r.loopback["air"]
    assert [label for label, _ in a["runs"]] == ["lead 0", "lead 3000", "ends with the signal"]
    assert all(found == of > 0 for _, (found, of) in a["runs"]) and not r.warnings, r.text()
    assert "over the air (4096-sample blocks, 25 dB SNR, the transmitter 2000 Hz off)" in r.text()

def test_over_the_air_a_step_at_a_time(monkeypatch):
    """A transmission longer than an air's ring holds (2^24 samples) goes through it a step at a time: written, then heard;
    the same found with steps that cut the lead, the signal and the tail"""
    monkeypatch.setattr(rp.profile.settings.check, "AIR_STEP", 777)
    r = rp.profile.check("ble/adv", air={"leads": (1000,), "snr": 25.0})
    assert all(found == of > 0 for _, (found, of) in r.loopback["air"]["runs"]) and not r.warnings, r.text()

def test_less_over_the_air_is_a_warning(monkeypatch):
    """A run that finds less than the plain loopback says where: here the noise drowns the signal"""
    r = rp.profile.check("ble/adv", air={"leads": (0,), "snr": -20.0})
    assert any("over the air, lead 0" in w for w in r.warnings), r.text()

def test_a_loopback_that_cannot_run_says_why():
    r = rp.profile.check("lte/downlink", loopback=True)
    assert r.ok and "does not transmit" in r.loopback["error"] and "does not transmit" in r.text()


def test_other_definitions():
    assert rp.profile.check("crc/crc32_mpeg2").ok
    with pytest.raises(FileNotFoundError, match="did you mean"):
        rp.profile.check("dvbs/qpks")


def test_the_command(tmp_path, capsys):
    assert main(["check", str(write(tmp_path, STEPS))]) == 0
    assert "ok: 1 variant, 0 errors" in capsys.readouterr().out
    assert main(["check", str(write(tmp_path, [{"code": "conv"}]))]) == 1
    assert "FAILED" in capsys.readouterr().out
    assert main(["show", "profile/ax25/afsk1200", "--param", "centre=0"]) == 0
    assert '"freq": 0' in capsys.readouterr().out
