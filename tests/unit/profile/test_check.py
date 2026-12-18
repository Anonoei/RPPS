"""rp.profile.check and `rpps check`: whether a definition is right, said at once"""
import json

import numpy as np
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


def test_an_abstract_parent_is_checked_as_a_parent(tmp_path):
    parent = rp.profile.check("p25/base")
    assert parent.ok and parent.abstract and not parent.variants
    assert "abstract" in parent.text()
    assert "doesn't read" not in parent.text()
    bad = write(tmp_path, STEPS, name="parent", abstract=True, extends="profile/mine/no_such_file")
    assert not rp.profile.check(bad).ok # (a parent that does not read is still wrong)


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


@pytest.mark.parametrize("name, params, n", [("ax25/afsk1200", {"center": 0}, 200), ("ble/adv", {}, 20)])
def test_a_loopback_gets_the_data_back(name, params, n):
    r = rp.profile.check(name, loopback=True, data_bytes=n, **params)
    got, of = r.loopback["recovered"]
    assert r.loopback["error"] is None and got == of > 0, r.text()
    assert all(ok == count for count, ok in r.loopback["messages"].values())


LONG = {"gps/l2c": "74 M samples", "gps/l5": "246 M samples, a minute"} # (a message 12 s / 6 s at Mchip/s: one at a time, 1.4 GB)

LONG_WITHOUT_KERNELS = ("dvbsh/tdm", "gps/cnav2", "jt65/a", "wspr/wspr2")

def _looped():
    return [pytest.param(n, marks=[pytest.mark.slow]*(n in LONG) + [pytest.mark.kernels]*(n in LONG_WITHOUT_KERNELS))
            for n in (f"{fam}/{m}" for fam, modes in rp.profile.ls().items() for m in modes)
            if (spec := rp._config.read(rp._config.find("profile", n)).get("loopback")) and not spec.get("unframed")]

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
    r = rp.profile.check("drm/am", loopback=True)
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
    assert main(["show", "profile/ax25/afsk1200", "--param", "center=0"]) == 0
    assert '"freq": 0' in capsys.readouterr().out

def test_what_the_air_adds_loses_no_samples():
    """The impairments alone (check's own: the delay and the clocks) keep the signal's end and shift it as asked"""
    from rpps.profile._check import _impair
    like = rp.Data(np.zeros(1, np.complex64), Fs=1e6, sps=4)
    x = np.exp(2j*np.pi*0.05*np.arange(20000)).astype(np.complex64)
    late = _impair(x, like, 0.0, 0.5, 0.0, None)
    assert len(late) == len(x) + 1 and np.abs(late[100:-101] - x[100:-100]*np.exp(-2j*np.pi*0.025)).max() < 1e-2
    for ppm in (50.0, -50.0):
        y = _impair(x, like, 0.0, 0.0, ppm, None)
        assert len(y) == round(len(x)*(1 + ppm*1e-6)) and np.abs(y[-40:]).min() > 0.9

def test_the_air_s_impairments_are_said_and_checked():
    r = rp.profile.check("ble/adv", air={"leads": (1000,), "snr": 25.0, "clock": 20.0, "delay": 0.4, "drift": 500.0,
                                         "channel": rp.signal.channel.Multipath([1.0, 0.1], [0, 1])})
    assert "drifting 500 Hz/s, 0.4 samples late, clocks 20 ppm apart, through Multipath" in r.text()
    assert all(found == of > 0 for _, (found, of) in r.loopback["air"]["runs"]), r.text()
    assert "air takes" in rp.profile.check("ble/adv", air={"wow": 1}).loopback["error"]

# Over the air with a lead of quiet and ending with the signal, these find less than the plain loopback
SHORT_OVER_THE_AIR = {
    "ieee802154/2450": "bare symbols don't say where an octet starts (ieee802154/frames finds it)",
    "ieee802154/oqpsk_868": "its chip sequences are rotations of each other: bare chips don't say where a symbol starts",
    "ieee802154/oqpsk_915": "as oqpsk_868",
}

@pytest.mark.slow
@pytest.mark.parametrize("name", [f"{f}/{m}" for f, modes in rp.profile.ls().items() for m in modes if f"{f}/{m}" not in LONG])
def test_every_profiles_loopback_over_the_air(name):
    """Where a signal starts and ends is not what a receiver reads: through an air (pysdrlib.air) after quiet, and ending
    the stream, as much comes out as from the plain loopback. With noise 30 dB under the signal: a detector that needs
    the silence cleaner than any radio gives it reads at 60 dB and not here"""
    r = rp.profile.check(name, air={"leads": (1000,), "snr": 30.0})
    b = r.loopback
    if b["error"] or not (b["recovered"] or (0,))[0] or not b["air"]:
        pytest.skip(b["error"] or "the plain loopback gives no data to look for")
    short = [label for label, got in b["air"]["runs"] if got is None or got[0] < b["recovered"][0]]
    if name in SHORT_OVER_THE_AIR:
        pytest.xfail(SHORT_OVER_THE_AIR[name]) if short else pytest.fail("no longer short: take it off the list")
    assert not short, r.text()


def test_a_loopback_that_gets_nothing_back_fails(monkeypatch):
    """`ok` says the profile's loopback worked, not only that its definition loads: nothing heard is an error"""
    from rpps.profile import _check
    real = _check._receive

    def deaf(name, params, like, chunks, *a, **k):
        return real(name, params, like, [np.zeros_like(c) for c in chunks], *a, **k)
    monkeypatch.setattr(_check, "_receive", deaf)
    r = rp.profile.check("dvbs/qpsk", loopback=True)
    assert not r.ok and any("pieces of the data and no message passed" in e for e in r.errors), r.text()


def test_an_unframed_profile_is_not_failed_for_misaligned_octets():
    """Bits with no frame: where a byte starts is not known, so what comes back misaligned is told, not an error"""
    r = rp.profile.check("ieee802154/bpsk_868", loopback=True)
    assert r.ok, r.text()

def test_loopback_fields_are_compared():
    calls = lambda ssid: [{"call": "APRS  ", "ch": 1, "ssid": 0, "ext": 0}, {"call": "N0CALL", "ch": 0, "ssid": ssid, "ext": 1}]
    sent = [{"addresses": calls(1), "pid": 0xF0}, {"addresses": calls(2), "pid": 0xCF}]
    r = rp.profile.check("aprs/afsk1200", fields=sent)
    assert r.ok, r
    assert [(k, same) for k, _, _, same in r.loopback["fields"]] == [("addresses", True), ("pid", True)]
    assert "field pid: sent 240, 207: received" in r.text()

def test_loopback_fields_that_no_message_has():
    r = rp.profile.check("aprs/afsk1200", fields={"pid": 0xCF, "nonesuch": 4})
    assert not r.ok and r.loopback.get("fields") is not None
    assert any("field nonesuch: sent 4, and no message received has it" in e for e in r.errors), r
