"""rpps.profile.fuzz: frames made wrong on purpose arrive as they were made"""
import json

import numpy as np
import pytest

import rpps as rp
from rpps.cli import main
from rpps.errors import ConfigError


def encoder():
    return rp.profile.Encoder("zwave/r2", rate=40e3)

def receive(x, Fs=320e3):
    pad = np.zeros(4000, np.complex64)
    return rp.profile.Decoder("zwave/r2", Fs=Fs).feed(np.concatenate((pad, x, pad, pad)), flush=True)

def sent(enc, **kw):
    return receive(np.asarray(enc.single(b"hello", **kw).data))

def test_override_and_spoil_reach_the_air_and_do_not_stay():
    enc = encoder()
    (m,) = sent(enc, override={"header_type": 7, "seq": 9})
    assert (m.crc_ok, m.fields["header_type"], m.fields["seq"], m.payload) == (True, 7, 9, b"hello")
    (m,) = sent(enc, spoil=True)
    assert m.crc_ok is False
    (m,) = sent(enc)
    assert (m.crc_ok, m.fields["header_type"], m.fields["seq"]) == (True, 1, 1)

def test_a_worked_out_length_can_be_sent_wrong():
    enc = encoder()
    (m,) = sent(enc, override={"length": 14}) # (a byte less than there is: the check is where the receiver doesn't look)
    assert m.fields["length"] == 14 and len(m.payload) == 4
    with pytest.raises(ConfigError):
        enc.single(b"x", override={"nothing": 1})

def test_sweeps_and_random_variants_repeat():
    h = encoder().header()
    v = list(rp.profile.fuzz.variants(h, b"ab", {"header_type": "all", "seq": "edges", "payload_bytes": "0,5"}))
    assert [x.override["header_type"] for x in v[:16]] == list(range(16))
    assert [x.override["seq"] for x in v[16:21]] == [0, 1, 8, 14, 15]
    assert [x.payload for x in v[21:]] == [b"", b"ababa"]
    a, b = ([x.to_dict() for x in rp.profile.fuzz.variants(h, b"ab", count=50, seed=3)] for _ in range(2))
    assert a == b and len(a) == 50 and any(x["spoil"] for x in a) and any(x["override"] for x in a)

@pytest.mark.parametrize("sweeps", ({"nothing": "all"}, {"home_id": "all"}, {"seq": "some"}))
def test_a_sweep_that_cannot_be_is_refused(sweeps):
    with pytest.raises(ConfigError):
        list(rp.profile.fuzz.variants(encoder().header(), b"", sweeps))

def test_command_line(tmp_path, capsys):
    out, log = tmp_path/"f.cf32", tmp_path/"f.jsonl"
    main(["tx", "zwave/r2", str(out), "--rate", "40e3", "--random", "6", "--sweep", "header_type=0..3", "--log", str(log)])
    lines = [json.loads(l) for l in log.read_text().splitlines()]
    assert [l["override"]["header_type"] for l in lines] == [0, 1, 2, 3]
    got = receive(np.fromfile(out, np.complex64))
    assert [m.fields["header_type"] for m in got] == [0, 1, 2, 3]
