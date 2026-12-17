"""Checksums with a modulus of their own (rpps.link.checksum), and the Orbcomm / Inmarsat-C packet checksum"""
import numpy as np
import pytest

import rpps as rp
from rpps import _config
from rpps.errors import ConfigError


def checksum(**o):
    return _config.load_obj("crc", "t", {"base": "crc", "type": "checksum", **o}).encoder

def appendix_f(packet):
    """ORBCOMM E80050015 rev F, appendix F, fletcher_encode: the two check bytes, from sums kept in unsigned chars over
    the packet with zeros where they go (Inmarsat-C decoders compute the same)"""
    c0 = c1 = 0
    for b in bytes(packet) + b"\0\0":
        c0 = (c0 + b) & 0xFF
        c1 = (c1 + c0) & 0xFF
    return bytes(((c0 - c1) & 0xFF, (c1 - 2*c0) & 0xFF))

def sums(data, mod):
    s1 = s2 = 0
    for b in data:
        s1 = (s1 + b) % mod
        s2 = (s2 + s1) % mod
    return s1, s2

@pytest.mark.parametrize("n", [0, 1, 12, 24, 255, 256, 700])
def test_orbcomm_inmarsat_checksum(n, rng):
    c = rp.link.load("crc/fletcher16_mod256").encoder
    msg = bytes(rng.integers(0, 256, n).astype(np.uint8))
    sent = msg + c.to_bytes(c.compute(msg))
    assert sent[n:] == appendix_f(msg)
    assert sums(sent, 256) == (0, 0) # what a receiver checks
    bits = np.unpackbits(np.frombuffer(sent, np.uint8)).astype(bool)
    assert c.decode(bits, status=True)[1][0] == 0
    bits[len(bits)//2] ^= True
    assert c.decode(bits, status=True)[1][0] == -1

def test_fletcher_modulus():
    data = bytes(range(200, 256))*3
    for mod in (256, 255, 251):
        s1, s2 = sums(data, mod)
        assert checksum(algorithm="fletcher", width=16, modulus=mod).compute(data) == s2 << 8 | s1
    assert checksum(algorithm="fletcher", width=16).compute(data) == checksum(algorithm="fletcher", width=16, modulus=255).compute(data)

@pytest.mark.parametrize("width,mod", [(16, 255), (16, 256), (32, 65535), (32, 65536)])
def test_fletcher_check_values_bring_the_sums_to_zero(width, mod, rng):
    c = checksum(algorithm="fletcher", width=width, modulus=mod, negate=True)
    msg = bytes(rng.integers(0, 256, 40).astype(np.uint8))
    sent = msg + c.to_bytes(c.compute(msg))
    half = width//16
    words = [int.from_bytes(sent[i:i + half], "big") for i in range(0, len(sent), half)]
    assert sums(words, mod) == (0, 0)

def test_sum_modulus():
    data = bytes([200, 100, 250])
    assert checksum(algorithm="sum").compute(data) == 550 % 256
    assert checksum(algorithm="sum", modulus=255).compute(data) == 550 % 255
    c = checksum(algorithm="sum", modulus=251, negate=True)
    assert (sum(data) + c.compute(data)) % 251 == 0

@pytest.mark.parametrize("o,what", [({"algorithm": "xor", "modulus": 256}, "sum or fletcher"),
                                    ({"algorithm": "adler", "modulus": 256}, "sum or fletcher"),
                                    ({"algorithm": "fletcher", "width": 16, "modulus": 257}, "2 to 256"),
                                    ({"algorithm": "sum", "width": 8, "modulus": 1}, "2 to 256")])
def test_modulus_errors(o, what):
    with pytest.raises(ConfigError, match=what):
        checksum(**o)

def test_a_sum_narrower_than_a_byte(rng):
    """A sum mod N in a field of its own width (DMR's 5-bit checksum, mod 31), as sent after the message"""
    c = checksum(algorithm="sum", width=5, modulus=31)
    msg = bytes(rng.integers(0, 256, 9).astype(np.uint8))
    bits = np.unpackbits(np.frombuffer(msg, np.uint8)).astype(bool)
    sent = c.encode(bits)
    assert len(sent) == 77 and int("".join("01"[int(b)] for b in sent[72:]), 2) == sum(msg) % 31
    assert c.decode(sent, status=True)[1][0] == 0
    sent[3] ^= True
    assert c.decode(sent, status=True)[1][0] == -1
    with pytest.raises(ConfigError):
        checksum(algorithm="sum", width=5) # (a narrow field only with a modulus)
