"""HDLC framing with each byte sent most significant bit first ("order": "msb"): flags, payload and FCS, both ways,
whatever the block cut, against a transmitter written here"""
import json

import numpy as np
import pytest

import rpps as rp
from support.signals import as_data_bits, hard


def fcs16(data):
    """CRC-16/X.25 bit by bit"""
    c = 0xFFFF
    for b in data:
        c ^= b
        for _ in range(8):
            c = (c >> 1) ^ 0x8408 if c & 1 else c >> 1
    return (c ^ 0xFFFF).to_bytes(2, "little")

def wire(payloads, order, nrzi=False):
    """The bits of frames between flags, stuffed after five ones"""
    def byte_bits(v):
        return [(v >> i) & 1 for i in (range(8) if order == "lsb" else range(7, -1, -1))]
    flag = byte_bits(0x7E)
    out = flag*2
    for p in payloads:
        ones = 0
        for v in p + fcs16(p):
            for b in byte_bits(v):
                out.append(b)
                ones = ones + 1 if b else 0
                if ones == 5:
                    out.append(0)
                    ones = 0
        out += flag
    out = np.array(out + flag, np.uint8)
    return (np.cumsum(1 - out) % 2 if nrzi else out).astype(bool)

@pytest.fixture
def frames(tmp_path, monkeypatch):
    d = tmp_path/"frame"
    d.mkdir()
    (d/"msb_test.json").write_text(json.dumps({"extends": "hdlc", "tags": ["example"], "order": "msb"}))
    (d/"msb_nrzi_test.json").write_text(json.dumps({"extends": "hdlc", "tags": ["example"], "order": "msb", "nrzi": True}))
    monkeypatch.setattr(rp._config.current, "_EXTRA", [tmp_path, *rp._config.current._EXTRA])

@pytest.mark.parametrize("name,order,nrzi", [("msb_test", "msb", False), ("msb_nrzi_test", "msb", True), ("hdlc", "lsb", False)])
def test_bit_order_against_a_transmitter(frames, rng, name, order, nrzi):
    fr = rp.link.load(f"frame/{name}")
    pk = [bytes(rng.integers(0, 256, n).astype(np.uint8)) for n in (10, 33, 100, 4)] + [b"\xff"*20 + b"\x01\x80"]
    sent = wire(pk, order, nrzi)
    ref = np.unpackbits(np.frombuffer(b"".join(pk), np.uint8)).astype(bool)
    got, aborts = fr.encoder.deframe(sent)
    assert aborts == 0 and got == [(p, True) for p in pk]
    for cuts in ([len(sent)], [0, 1, 0] + [7]*(len(sent)//7 + 1), [0, 333, 5, len(sent)]):
        outs, ctx, i = [], None, 0
        for k, c in enumerate(cuts):
            seg = sent[i:i + c]
            end = k == len(cuts) - 1
            o = (as_data_bits(seg, flush=end) if ctx is None else as_data_bits(seg, ctx=ctx, flush=end)) / fr
            ctx, i = o.ctx, i + c
            outs.append(hard(o))
        assert np.array_equal(np.concatenate(outs), ref), cuts[:4]
    # Transmit: the same frames, read back, and bit for bit the independent transmitter's one frame
    one = np.asarray((rp.Data(pk[0]) * fr).data)
    mine = wire(pk[:1], order, False)
    if not nrzi:
        assert np.array_equal(one, np.concatenate((mine[:8], mine, mine[-8:])))  # (one idle flag more each side)
    assert fr.encoder.deframe(one)[0] == [(pk[0], True)]

def test_the_other_order_reads_nothing(frames, rng):
    p = bytes(rng.integers(0, 256, 40).astype(np.uint8))
    got, _ = rp.link.load("frame/hdlc").encoder.deframe(wire([p]*3, "msb"))
    assert not any(ok for _, ok in got)

def test_order_is_checked():
    with pytest.raises(ValueError, match="order"):
        rp.link.hdlc(rp.link.load("frame/hdlc").encoder.log, None, order="middle")
