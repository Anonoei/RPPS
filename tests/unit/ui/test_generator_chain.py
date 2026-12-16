"""The Generator's chain of steps, and what a TAP interface's packets are sent by (rpps.ui.generator, rpps tx)"""
import json

import numpy as np
import pytest

import rpps as rp
from rpps import cli
from rpps.ui import generator
from rpps.ui.generator import Generator
from rpps.ui.work import Work

RADIO = {"device": "sim", "cf": 915e6, "gain": "0.1"}

def samples(gen, name):
    return gen.made[name][0]

@pytest.mark.parametrize("name", ["zwave/r2", "ax25/afsk1200"])
def test_a_profiles_steps_sent_as_a_chain_are_the_profile(tmp_path, name):
    gen = Generator(Work(tmp_path))
    steps = gen.steps(name)
    as_is, _ = gen.make(name, None, "text", "hello")
    built, said = gen.make(name, None, "text", "hello", steps=steps)
    np.testing.assert_allclose(samples(gen, built), samples(gen, as_is))
    assert "through steps" in said
    assert gen.form(name, steps)["fields"] == gen.form(name)["fields"]

def test_a_chain_of_ones_own(tmp_path):
    gen = Generator(Work(tmp_path))
    own = [{"code": "line", "name": "manchester"}, {"symbol": "constellation", "name": "bpsk"}, {"wave": "shape", "pulse": "rect", "sps": 8}]
    name, _ = gen.make("", "1k", "text", "hi", steps=own)
    assert gen.made[name][1] == 8e3 and len(samples(gen, name)) > 2*16*8 # (8 a chip: 16 bits, two chips each)
    with pytest.raises(ValueError, match="one step or more"):
        gen.make("", "1k", "text", "hi", steps=[])
    with pytest.raises(ValueError, match="profile's as it is"):
        gen.make("zwave/r2", None, "test", "", steps=own)

class FakeTun:
    """A TAP interface that gives these packets and no more"""
    packets_given = [b"a"*20, b"x"*500, b"b"*10]
    def __init__(self, name, mode="tun", linktype=None):
        self.name = name
    def packets(self, timeout=None):
        yield from self.packets_given

def test_tap_packets_go_out_as_a_frames_data_and_one_too_long_is_left(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rp.source, "Tun", FakeTun)
    out = tmp_path/"tap.cf32"
    assert cli.main(["tx", "zwave/r2", str(out), "--rate", "40k", "--from-tap", "rpps0", "--raw-packets", "--report"]) == 0
    said = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert said[0] == {"ready": True}
    assert (said[-1]["packets"], said[-1]["bytes"], said[-1]["left"]) == (2, 30, 1)
    assert said[-1]["samples"] == len(np.fromfile(out, np.complex64)) > 0

def test_a_radio_that_cannot_transmit_ends_a_tap(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rp.source, "Tun", FakeTun)
    assert cli.main(["tx", "zwave/r2", "--device", "sim", "--cf", "915M", "--gain", "0.1", "--rate", "40k",
                     "--from-tap", "rpps0", "--raw-packets", "--report"]) == 1
    out = capsys.readouterr()
    assert "transmit" in out.err and '"left"' not in out.out

def test_a_tap_is_refused_before_anything_starts(tmp_path, monkeypatch):
    monkeypatch.setattr(generator, "Tap", lambda args, about: (args, about))
    with pytest.raises(ValueError, match="allow-tx"):
        Generator(Work(tmp_path)).tap("rpps0", RADIO, "zwave/r2", None)
    gen = Generator(Work(tmp_path), allow_tx=True)
    with pytest.raises(ValueError, match="interface's name"):
        gen.tap("a/b", RADIO, "zwave/r2", None)
    with pytest.raises(ValueError, match="nothing is assumed"):
        gen.tap("rpps0", {**RADIO, "gain": None}, "zwave/r2", None)
    args, about = gen.tap("rpps0", RADIO, "zwave/r2", None)
    assert args[0] == "zwave/r2" and "--raw-packets" in args and about["profile"] == "zwave/r2"
    args, about = gen.tap("rpps0", RADIO, "zwave/r2", None, steps=gen.steps("zwave/r2"), raw=False)
    assert args[0] == "custom/chain" and "--raw-packets" not in args and about["profile"] == "your steps"
    assert (tmp_path/"chain"/"profile"/"custom"/"chain.json").is_file()

def test_a_tap_sends_a_profile_with_an_idle_as_a_stream_and_the_rest_a_burst_a_packet(tmp_path, monkeypatch):
    """The profile says which: `rpps tx` reads it, and the Generator tells the page"""
    monkeypatch.setattr(generator, "Tap", lambda args, about: (args, about))
    gen = Generator(Work(tmp_path), allow_tx=True)
    args, about = gen.tap("rpps0", RADIO, "ax25/afsk1200", "1200")
    assert about["continuous"] and "--continuous" not in args and "--no-continuous" not in args
    args, about = gen.tap("rpps0", RADIO, "zwave/r2", None)
    assert not about["continuous"]
