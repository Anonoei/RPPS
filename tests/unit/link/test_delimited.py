"""Records behind checked delimiters (rpps.link.delimited)"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from rpps.errors import ConfigError
from rpps.link.delimited import Delimited

SPEC = {"skip": 4, "order": "msb", "align": 2, "check": "crc16_genibus", "length": "length",
        "delimiter": {"fields": [{"name": "length", "bits": 8}], "crc": "crc8_smbus",
                      "after": [{"name": "mark", "bits": 8}], "match": "mark == 165"}}

def packed(bytes_):
    return np.unpackbits(np.frombuffer(bytes(bytes_), np.uint8)).astype(bool)

def record(data):
    """A delimiter (length, CRC-8, 0xA5) and the data with its CRC-16, padded to 2 bytes"""
    crc = rp.link.load("crc/crc16_genibus").encoder
    body = np.concatenate((packed(data), crc.field(packed(data))))
    head = packed([len(data) + 2])
    head = np.concatenate((head, rp.link.load("crc/crc8_smbus").encoder.field(head), packed([0xA5])))
    out = np.concatenate((head, body))
    return np.concatenate((out, np.zeros(-len(out) % 16, bool)))

def run(op, bits, cuts=None):
    stream, at, out, ctx = None, 0, [], {}
    for n in cuts if cuts is not None else [len(bits)]:
        d = rp.Data(bits[at:at + n], stream=stream, flush=at + n >= len(bits))
        d, stream, at = d.derive(d.data, d.CAT, d.DT, rep=Rep.DATA), d.stream, at + n
        d.ctx.update(ctx)
        y = d / op
        ctx = dict(y.ctx)
        out.append(np.asarray(y.bits()))
    got = [(m[3] if m[3] is None else np.packbits(m[3]).tobytes(), m[4], m[2]["index"])
           for m in rp.base.control.of(stream).messages]
    return np.concatenate(out), got, stream.est[op.name]

def test_records_resync_and_any_block_cut(rng):
    sent = [rng.integers(0, 256, n, np.uint8).tobytes() for n in (7, 20, 1, 12)]
    parts = [record(s) for s in sent]
    parts[1][9] ^= True                    # the second delimiter's CRC
    parts[2][30] ^= True                   # inside the third record
    bits = np.concatenate([np.zeros(4, bool), *parts, np.zeros(40, bool)])
    out, got, est = run(Delimited(SPEC), bits)
    assert [(ok, i) for _, ok, i in got] == [(True, 0), (False, 1), (True, 2)]
    assert [b for b, ok, _ in got if ok] == [sent[0], sent[3]]
    assert np.packbits(out).tobytes() == sent[0] + sent[3]
    assert est["records"] == 2 and est["failed"] == 1 and est["skipped"] > 0
    for _ in range(4):
        sizes = [0, 0]
        while sum(sizes) < len(bits):
            sizes.append(int(rng.integers(0, 60)))
        again, same, _ = run(Delimited(SPEC), bits, sizes)
        assert np.array_equal(again, out) and same == got

def test_area_and_a_record_cut_off(rng):
    sent = [rng.integers(0, 256, 10, np.uint8).tobytes() for _ in range(3)]
    bits = np.concatenate([np.zeros(4, bool), *map(record, sent)])
    one = len(record(sent[0]))
    out, got, _ = run(Delimited({**SPEC, "bits": 2*one + 40}), bits, [11]*(len(bits)//11 + 1))
    assert [b for b, ok, _ in got] == sent[:2] and np.packbits(out).tobytes() == b"".join(sent[:2])

def test_not_delimited_is_one_record(rng):
    data = rng.integers(0, 256, 30, np.uint8).tobytes()
    crc = rp.link.load("crc/crc16_genibus").encoder
    bits = np.concatenate((np.zeros(4, bool), packed(data), crc.field(packed(data)), np.zeros(21, bool)))
    for cuts in (None, [0, 5, 100, 0, len(bits)]):
        out, got, _ = run(Delimited({**SPEC, "delimited": False, "bits": 8*32}), bits, cuts)
        assert got == [(data, True, 0)] and np.packbits(out).tobytes() == data

def test_definitions_checked():
    for bad in ({**SPEC, "what": 1}, {k: v for k, v in SPEC.items() if k != "length"}, {**SPEC, "order": "x"}):
        with pytest.raises(ConfigError):
            Delimited(bad)

def test_transmits_a_record_as_it_reads(rng):
    """encode: the skipped bits, the delimiter (its length from the record, the mark its default), the record, its
    check, the trailer and the pad; what it sends reads back"""
    spec = {**SPEC, "delimiter": {**SPEC["delimiter"], "after": [{"name": "mark", "bits": 8, "default": 165}]},
            "trailer": 6}
    data = rng.integers(0, 256, 9, np.uint8).tobytes()
    op = Delimited(spec)
    op.control(pad_to=24)
    d = rp.Data(packed(data))
    y = np.asarray((d.derive(d.data, d.CAT, d.DT, rep=Rep.PACKETS) * op).bits())
    want = np.concatenate((np.zeros(4, bool), record(data)[:8*(3 + 11)]))
    assert np.array_equal(y[:len(want)], want) and not y[len(want):].any() and len(y) % 24 == 0
    assert len(y) - len(want) >= 6
    _, got, _ = run(Delimited(spec), y)
    assert got == [(data, True, 0)]
    with pytest.raises(ConfigError, match="match"): # (a mark of 0 by default)
        d.derive(d.data, d.CAT, d.DT, rep=Rep.PACKETS) * Delimited(SPEC)
