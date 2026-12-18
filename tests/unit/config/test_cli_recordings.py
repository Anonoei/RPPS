"""The command line on a recording: WAV in and out, resampling to the profile, a step's output saved, frames beside another
decoder's, and that what the hints and AGENTS.md tell someone to type exists"""
import argparse
import contextlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pytest

import rpps as rp
from rpps import cli
from rpps.cli import definitions
from rpps.sequence.pattern import Pattern

ROOT = Path(__file__).resolve().parents[3]
P = "inmarsat/aero_10500"


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = cli.main([str(a) for a in argv])
    return status, out.getvalue(), err.getvalue()


@pytest.fixture(scope="module")
def wav(tmp_path_factory):
    """A transmission at twice the profile's rate, as a WAV"""
    path = tmp_path_factory.mktemp("rec") / "tx.wav"
    assert run("tx", P, path, "--rate", "5250", "--param", "sps=8", "--random", "4000")[0] == 0
    return path

@pytest.fixture(scope="module")
def frames(wav):
    status, out, _ = run("rx", P, wav, "--freq", "0", "--messages")
    assert status == 0
    good = [m["frame"] for m in map(json.loads, out.splitlines()) if m["crc_ok"]]
    assert len(good) > 100
    return good


def test_wav_holds_i_and_q_at_the_transmitted_rate(wav):
    src = rp.source.Wav(wav)
    assert src.iq and src.Fs == 42000

def test_rx_says_when_the_rate_is_not_the_profiles(wav):
    status, _, err = run("rx", P, wav, "--messages")
    assert status == 0 and "42 kS/s" in err and "21 kS/s" in err and "--freq 0" in err

def test_trace_says_the_same(wav):
    status, out, _ = run("trace", P, wav)
    assert status == 0 and "expects 21 kS/s: add --freq 0" in out

def test_trace_resamples_and_names_the_next_command(wav, frames):
    status, out, _ = run("trace", P, wav, "--freq", "0")
    assert status == 0 and "messages: header" in out
    assert f"every message: rpps rx {P}" in out and "--freq 0 --messages" in out

def test_trace_saves_a_steps_output(wav, tmp_path):
    status, out, _ = run("trace", P, wav, "--freq", "0", "--until", "carrier", "--out", tmp_path / "c.npy")
    assert status == 0 and "wrote" in out
    x = np.load(tmp_path / "c.npy")
    assert np.iscomplexobj(x) and len(x) > 1000

def test_trace_out_wants_a_npy(wav, tmp_path):
    status, _, err = run("trace", P, wav, "--freq", "0", "--until", "carrier", "--out", tmp_path / "c.bin")
    assert status == 1 and ".npy" in err

def test_against_counts_matched_missed_and_extra(wav, frames, tmp_path):
    ref = tmp_path / "other.txt"
    ref.write_text("\n".join(["# another decoder's frames", *frames[2:], "00112233445566778899aabb", "no frame here"]))
    status, out, _ = run("rx", P, wav, "--freq", "0", "--against", ref)
    assert status == 0
    assert f"{len(frames) - 2} of {len(frames) - 1} frames received, 1 missed, 2 extra" in out
    assert "missed: 00112233445566778899aabb" in out and f"extra: {frames[0]}" in out
    assert "1 lines of the file hold no hex" in out

def test_against_needs_frames(tmp_path, wav):
    ref = tmp_path / "empty.txt"
    ref.write_text("nothing\n")
    status, _, err = run("rx", P, wav, "--against", ref)
    assert status == 1 and "no line holds a frame" in err


def test_check_warns_of_a_receive_only_conjugate(tmp_path):
    d = tmp_path / "profile" / "mine"
    d.mkdir(parents=True)
    src = rp._config.read_raw(rp._config.find("profile", "template/psk_burst"))
    obj = {k: v for k, v in json.loads(json.dumps(src, default=list)).items() if k != "base"}
    obj["steps"] = [{"signal": "conjugate", "id": "flip"}, *obj["steps"]]
    obj.pop("loopback", None)
    (d / "flipped.json").write_text(json.dumps(obj))
    r = rp.profile.check(str(d / "flipped.json"))
    if r.transmits is True:
        assert any("signal conjugate" in w and "mirrored" in w for w in r.warnings), r.text()
    else:
        pytest.fail(f"the profile should transmit: {r.text()}")


def test_a_recurrence_is_a_spreading_code():
    p = Pattern.load("t", {"unit": 511, "rate": 1.0, "segments": [{"at": 0, "sequence": "atsc_pn511", "chips": 511}]})
    assert np.array_equal(p.waves[0].real, 1 - 2.0*rp.sequence.load("atsc_pn511").bits(511))

def test_a_recurrence_says_how_many_chips():
    with pytest.raises(rp.errors.ConfigError, match="chips"):
        Pattern.load("t", {"unit": 511, "rate": 1.0, "segments": [{"at": 0, "sequence": "atsc_pn511"}]})


def _flags():
    sub = next(a for a in cli.parser()._actions if isinstance(a, argparse._SubParsersAction))
    return {name: {o for a in p._actions for o in a.option_strings} for name, p in sub.choices.items()}

def _named(text):
    """The --flags in `text`"""
    return set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", text))

def test_agents_md_names_flags_its_commands_have():
    text = (ROOT / "AGENTS.md").read_text()
    table = text.split("## If you have a recording", 1)[1].split("## Commands", 1)[0]
    flags, checked = _flags(), 0
    for line in table.splitlines():
        if not line.startswith("|"):
            continue
        for code in re.findall(r"`([^`]+)`", line):
            m = re.match(r"rpps (\w+)", code)
            if m:
                assert m[1] in flags, code
                missing, checked = _named(code) - flags[m[1]], checked + 1
            else: # (a flag to add to rx or trace)
                missing = _named(code) - (flags["rx"] & flags["trace"])
            assert not missing, f"{code}: {sorted(missing)}"
    assert checked >= 6

def test_rate_hint_names_flags_rx_and_trace_both_have():
    from rpps.cli.common import _rate_hint
    named = _named(_rate_hint(rp, P, 48000.0, {}))
    flags = _flags()
    assert named and named <= flags["rx"] & flags["trace"]

def test_trace_hints_name_flags_trace_has():
    from rpps.profile import _trace
    said = " ".join(_trace._why_timing({"best": 0.5, "gate": 2}))
    assert _named(said) <= _flags()["trace"]
    class Empty:
        first_empty = "timing"
    args = cli.parser().parse_args(["trace", P, "x.cf32"])
    line = definitions._trace_next(args, Empty(), 0)
    assert _named(line) <= _flags()["trace"]

@pytest.mark.parametrize("value", ["-1687.5k", "-250000", "-.5M", "250k"])
def test_a_frequency_can_be_negative(value):
    args = cli.parser().parse_args(cli._signed(["trace", P, "x.cf32", "--freq", value, "--fs", "1M"]))
    assert args.freq == rp.cli.common._hz(value) and args.fs == 1e6
