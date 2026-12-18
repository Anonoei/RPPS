"""rpps.profile.Responder: rules turn a decoded message into the frame to send"""
import json

import numpy as np
import pytest

import rpps as rp
from rpps.cli import main
from rpps.errors import ConfigError

ACK = {"state": {"n": 0}, "rules": [{"name": "ack", "when": "header_type == 1 and dst == 5", "set": {"n": "n + 1"},
       "send": {"fields": {"header_type": 3, "dst": "src", "src": "dst", "seq": "seq"}, "payload": "echo"}}]}

def encoder():
    return rp.profile.Encoder("zwave/r2", rate=40e3)

def air(out):
    pad = np.zeros(4000, np.complex64)
    return rp.profile.Decoder("zwave/r2", Fs=320e3).feed(np.concatenate((pad, np.asarray(out.data), pad, pad)), flush=True)

def request(**fields):
    (m,) = air(encoder().single(b"ping", override={"src": 4, "dst": 5, "seq": 2, **fields}))
    return m

class Clock:
    t = 0.0
    def __call__(self):
        return self.t

def test_the_reply_is_built_from_the_message():
    answer = rp.profile.Responder(encoder(), ACK)
    (r,) = air(answer(request()))
    assert (r.fields["header_type"], r.fields["src"], r.fields["dst"], r.fields["seq"], r.payload) == (3, 5, 4, 2, b"ping")
    assert answer.state == {"n": 1} and answer.sent == 1
    assert answer(request(dst=9)) is None and answer.state == {"n": 1}

def test_a_failed_frame_is_not_answered():
    (bad,) = air(encoder().single(b"ping", override={"dst": 5}, spoil=True))
    assert rp.profile.Responder(encoder(), ACK)(bad) is None

def test_our_own_frame_heard_and_the_limit():
    clock = Clock()
    rules = [{"send": {"fields": {"seq": "seq"}, "payload": "echo"}}] # (answers anything, itself too)
    answer = rp.profile.Responder(encoder(), rules, limit=2, clock=clock)
    first = answer(request())
    (own,) = air(first)
    assert answer(own) is None
    clock.t = 5.0
    assert answer(own) is not None
    clock.t = 10.0
    assert answer(request()) is None and answer.sent == 2

def test_rate(monkeypatch):
    monkeypatch.setattr(rp.profile.settings.reply, "RATE", 2)
    answer = rp.profile.Responder(encoder(), [{"send": {"fields": {"seq": 7}}}], clock=Clock())
    assert [answer(request(seq=k)) is not None for k in range(4)] == [True, True, False, False]

def test_a_function_and_a_state_that_moves():
    def count(message, state):
        state["seen"] = state.get("seen", 0) + 1
        return (bytes([state["seen"]]), {"header_type": 3}) if state["seen"] > 1 else None
    answer = rp.profile.Responder(encoder(), [count], clock=Clock())
    assert answer(request()) is None
    (r,) = air(answer(request(seq=3)))
    assert r.payload == b"\x02"

@pytest.mark.parametrize("rules", ({"rule": []}, [{"if": "1"}], [{"send": {"data": ""}}]))
def test_rules_that_cannot_be_are_refused(rules):
    with pytest.raises(ConfigError):
        rp.profile.Responder(encoder(), rules)

def test_command_line(tmp_path, capsys):
    rules, heard, out = tmp_path/"ack.json", tmp_path/"in.cf32", tmp_path/"out.cf32"
    rules.write_text(json.dumps(ACK))
    pad = np.zeros(4000, np.complex64)
    x = np.asarray(encoder().single(b"ping", override={"src": 4, "dst": 5}).data)
    np.concatenate((pad, x, pad, pad)).astype(np.complex64).tofile(heard)
    main(["reply", "zwave/r2", str(rules), str(heard), "--fs", "320e3", "--rate", "40e3", "--out", str(out)])
    assert json.loads(capsys.readouterr().out.splitlines()[0])["rule"] == "ack"
    (r,) = air(rp.Data(np.fromfile(out, np.complex64), Fs=320e3))
    assert r.fields["header_type"] == 3

def test_a_reply_on_another_profile_at_a_time():
    """A mobile hears one link and answers on another, in a slot: the rule names the profile and when it belongs"""
    cell = {"mcc": 1, "mnc": 2, "cc": 3}
    rules = [{"name": "ask", "send": {"profile": "tetra/uplink", "params": {**cell, "cc": "seq + 1"}, "rate": 18000,
              "at": "0.5 + seq/100", "bits": 62, "payload": "c0ffee",
              "fields": {"mac": {"pdu_type": 0, "ssi": "src*1000"}}}}]
    answer = rp.profile.Responder(None, rules)
    m = request()
    m.time = 2.0
    out = answer(m)
    assert answer.at == pytest.approx(2.52)
    x = np.concatenate((np.zeros(8000, np.complex64), np.asarray(out.data), np.zeros(8000, np.complex64)))
    g = np.random.default_rng(3) # (a recording has a floor of noise everywhere: the burst search takes its threshold from it)
    x = x + (1e-3*(g.standard_normal(len(x)) + 1j*g.standard_normal(len(x)))).astype(np.complex64)
    (r,) = rp.profile.Decoder("tetra/uplink", Fs=144000, **cell).feed(x, flush=True)
    assert r.crc_ok and r.fields["ssi"] == 4000 and r.payload[:3] == b"\xc0\xff\xee"

def test_a_rule_without_a_profile_needs_an_encoder():
    with pytest.raises(ConfigError, match="no profile to send with"):
        rp.profile.Responder(None, [{"send": {"payload": ""}}])(request())
