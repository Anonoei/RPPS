"""What a header publishes beyond its fields (a link header step's "publish"): that it failed, and its payload's fields
once its check has ruled (rpps.link.header)"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from rpps.errors import ConfigError
from rpps.profile.profile import Profile

FRAME = 96

@pytest.fixture(autouse=True)
def definitions(tmp_path, monkeypatch):
    """A header of 24 bits (a kind and its CRC-16), 16 bits of payload read as two fields, and an FCS"""
    f = tmp_path / "header" / "link" / "test_publish" / "sig.json"
    f.parent.mkdir(parents=True)
    f.write_text('{"type": "link", "comment": "test", "fields": [{"name": "kind", "bits": 8}], "crc": "crc16_genibus",'
                 ' "fcs": "crc16_xmodem", "payload": "16",'
                 ' "payload_fields": [{"name": "start", "bits": 8}, {"name": "count", "bits": 8}]}')
    monkeypatch.setattr(rp._config.current, "_EXTRA", [tmp_path] + list(rp._config.current._EXTRA))

def frames(values, rng, bad_head=(), bad_payload=()):
    head = rp.link.load("header/test_publish/sig")
    out = []
    for k, (start, count) in enumerate(values):
        f = rng.integers(0, 2, FRAME).astype(bool)
        payload = np.unpackbits(np.array([start, count], np.uint8)).astype(bool)
        hdr = head.build({"kind": k})
        f[:56] = np.concatenate((hdr, payload, head.fcs.field(np.concatenate((hdr, payload)))))
        if k in bad_head:
            f[12] ^= True
        if k in bad_payload:
            f[30] ^= True
        out.append(f)
    return out

def profile(publish, body):
    """The signalling at each frame's start, read by a branch; `body`: the rules of the other"""
    spec = {"branch": "split", "frame": FRAME, "take": {"head": [[0, 56]]}, "branches": {
        "head": [{"code": "uncoded", "id": "u"},
                 {"link": "header", "id": "sig", "name": "test_publish/sig", "publish": publish}],
        "body": [{"code": "uncoded", "id": "v"}]}}
    for how, rule in body.items():
        spec.setdefault(how, {})["body"] = rule
    # (a framed stream: each frame's header starts where the branch step's frame does)
    return Profile("test/publish", {"steps": [spec], "controls": {"split": {"drive": {"sig": {"frame": "frame"}}}}})

def run(p, sent, rng, whole=False):
    bits = np.concatenate(sent)
    rx, stream, at, got = p.rx(), None, 0, []
    while at < len(bits):
        n = len(bits) if whole else int(rng.integers(0, 130))
        d = rp.Data(bits[at:at + n], stream=stream, flush=at + n >= len(bits))
        d, stream, at = d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL), d.stream, at + n
        out = rx(d)
        got.append(np.asarray(out["body"].bits() if len(out["body"]) else np.zeros(0, bool), bool))
    return np.concatenate(got)

def joined(sent, ranges):
    return np.concatenate([f[a:b] for f, r in zip(sent, ranges) if r is not None for a, b in [r]] + [np.zeros(0, bool)])

def test_a_failed_header_says_so(rng):
    """"else": the frames whose header did not read"""
    sent = frames([(56, 4)]*6, rng, bad_head={1, 4})
    for rule, which in (("not ok", {1, 4}), ("ok", {0, 2, 3, 5})):
        p = profile(["failed"], {"select": {"step": "sig", "when": rule, "fresh": True}})
        want = joined(sent, [(0, FRAME) if k in which else None for k in range(6)])
        for whole in (True, False, False):
            assert np.array_equal(run(p, sent, rng, whole), want), rule

def test_without_it_a_failed_header_publishes_nothing(rng):
    sent = frames([(56, 4)]*4, rng, bad_head={1})
    p = profile([], {"select": {"step": "sig", "when": "kind != 99", "fresh": True}})
    assert np.array_equal(run(p, sent, rng), joined(sent, [(0, FRAME), None, (0, FRAME), (0, FRAME)]))

def test_payload_fields_once_the_check_has_ruled(rng):
    """The payload's fields signal this frame's range; a frame whose FCS fails publishes only ok false"""
    values = [(56, 8), (64, 16), (60, 4), (88, 8), (56, 40)]
    sent = frames(values, rng, bad_payload={2})
    take = {"step": "sig", "fresh": True, "ranges": [[{"calc": "start"}, {"calc": "start + count"}]]}
    p = profile(["payload"], {"take": take, "select": {"step": "sig", "when": "ok", "fresh": True}})
    want = joined(sent, [None if k == 2 else (s, s + n) for k, (s, n) in enumerate(values)])
    for whole in (True, False, False):
        assert np.array_equal(run(p, sent, rng, whole), want)

def test_payload_fields_for_the_next_frame(rng):
    values = [(56, 8), (64, 16), (60, 4), (88, 8)]
    sent = frames(values, rng)
    take = {"step": "sig", "delay": 1, "ranges": [[{"calc": "start"}, {"calc": "start + count"}]]}
    want = joined(sent, [None] + [(s, s + n) for s, n in values[:-1]])
    assert np.array_equal(run(profile(["payload"], {"take": take}), sent, rng), want)

@pytest.mark.parametrize("publish", [["nope"], "later"])
def test_publish_is_checked(publish):
    with pytest.raises(ConfigError, match="publish"):
        profile(publish, {}).rx()
