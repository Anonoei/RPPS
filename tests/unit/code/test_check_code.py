"""A check over fixed blocks, as a block code"""
import numpy as np
import pytest

from rpps.code import serial
from rpps.link import serial as link


def load(crc="crc16_ccitt_false", k=200):
    return serial.init("test", {"base": "block", "type": "check", "crc": crc, "k": k}, None)


def test_round_trip_and_status():
    c = load()
    m = np.random.default_rng(1).integers(0, 2, 600).astype(bool)
    w = c.encoder.encode(m)
    assert len(w) == 3*216
    out, errors = c.decoder.decode(w, status=True)
    assert np.array_equal(out, m) and list(errors) == [0, 0, 0]
    bad = w.copy()
    bad[216 + 7] ^= True
    out, errors = c.decoder.decode(bad, status=True)
    assert list(errors) == [0, -1, 0] and len(out) == 600


def test_is_the_crc():
    c = load("crc32_ieee", 96)
    m = np.random.default_rng(2).integers(0, 2, 96).astype(bool)
    assert np.array_equal(c.encoder.encode(m), link.load("crc/crc32_ieee").encoder.encode(m))


def test_written_out():
    c = load({"type": "crc", "width": 24, "poly": "0x00080f"}, 500)
    m = np.random.default_rng(3).integers(0, 2, 500).astype(bool)
    assert list(c.decoder.decode(c.encoder.encode(m), status=True)[1]) == [0]


def test_soft():
    c = load()
    m = np.random.default_rng(4).integers(0, 2, 200).astype(bool)
    llr = 1.0 - 2.0*c.encoder.encode(m).astype(np.float32)
    out, errors = c.decoder.decode(llr, status=True)
    assert np.array_equal(out, m) and list(errors) == [0]
