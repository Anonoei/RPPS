"""Checksums sent as ASCII hex digits ("digits": "hex")"""
import numpy as np
import pytest

from rpps import _config
from rpps.errors import ConfigError


def checksum(**o):
    return _config.load_obj("crc", "t", {"base": "crc", "type": "checksum", **o}).encoder


def _bits(data):
    return np.unpackbits(np.frombuffer(data, np.uint8)).astype(bool)


def test_nmea_xor():
    c = checksum(algorithm="xor", digits="hex")
    body = b"GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,"
    assert c.width == 16
    assert c.to_bytes(c.compute(body)) == b"47"
    assert np.array_equal(c.encode(_bits(body)), _bits(body + b"47"))


@pytest.mark.parametrize("order, sent", [("big", b"01DD"), ("little", b"DD01")])
def test_sum16(order, sent):
    c = checksum(algorithm="sum", width=16, order=order, digits="hex")
    assert c.width == 32
    assert c.to_bytes(c.compute(b"123456789")) == sent


@pytest.mark.parametrize("sent, ok", [(b"01DD", True), (b"01dd", True), (b"01DE", False), (b"01D?", False)])
def test_receive(sent, ok):
    c = checksum(algorithm="sum", width=16, digits="hex")
    assert (c.syndrome(_bits(b"123456789" + sent)) == 0) == ok


def test_fletcher_value_is_unchanged():
    plain = checksum(algorithm="fletcher", width=16)
    text = checksum(algorithm="fletcher", width=16, digits="hex")
    assert text.compute(b"abcde") == plain.compute(b"abcde")


@pytest.mark.parametrize("kw", [{"digits": "dec"}, {"digits": "hex", "algorithm": "sum", "width": 5, "modulus": 31},
                                {"digits": "hex", "algorithm": "parity", "taps": [[0]]}])
def test_refused(kw):
    with pytest.raises(ConfigError):
        checksum(**kw)

@pytest.mark.parametrize("end", [b"", b"\n", b"\r\n"])
def test_blind_search_finds_hex_digits(end):
    from rpps.analysis.framing.checksum import search
    rng = np.random.default_rng(3)
    frames = []
    for _ in range(60):
        body = bytes(rng.integers(32, 90, int(rng.integers(12, 40))).astype(np.uint8))
        x = 0
        for b in body:
            x ^= b
        frames.append(np.unpackbits(np.frombuffer(body + f"{x:02X}".encode() + end, np.uint8)))
    fit = search(frames)
    assert fit is not None and (fit.algorithm, fit.digits, fit.tail, fit.hits) == ("xor8", "hex", 8*len(end), fit.frames)
    assert fit.definition["digits"] == "hex" and all(fit.check(f) for f in frames)
    bad = frames[0].copy()
    bad[9] ^= 1
    assert not fit.check(bad)
