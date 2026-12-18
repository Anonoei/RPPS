"""identify.bits on bits a file holds: HDLC frames as they are, and a defined convolutional code over frames"""
import numpy as np

import rpps.analysis.identify as identify


def _crc(data):
    c = 0xFFFF
    for b in data:
        c ^= b
        for _ in range(8):
            c = (c >> 1) ^ (0x8408 if c & 1 else 0)
    return c ^ 0xFFFF

def _lsb(data):
    return np.unpackbits(np.frombuffer(bytes(data), np.uint8), bitorder="little")

def _hdlc(frames):
    out = []
    for body in frames:
        c = _crc(body)
        ones, stuffed = 0, []
        for b in _lsb(body + bytes([c & 255, c >> 8])):
            stuffed.append(b)
            ones = ones + 1 if b else 0
            if ones == 5:
                stuffed.append(0)
                ones = 0
        out += [_lsb([0x7E, 0x7E]), np.array(stuffed, np.uint8), _lsb([0x7E])]
    return np.concatenate(out)

def test_hdlc_frames_are_read_as_such():
    rng = np.random.default_rng(1)
    bits = _hdlc([rng.integers(0, 256, 40, dtype=np.uint8).tobytes() for _ in range(40)])
    (h, _), = identify.bits(bits)
    assert (h.kind, h.name) == ("hdlc", "hdlc")

def test_a_defined_convolutional_code_is_found_on_coded_bits():
    rng = np.random.default_rng(2)
    info = np.concatenate([np.r_[_lsb([0x1A, 0xCF]), rng.integers(0, 2, 240)] for _ in range(60)]).astype(np.uint8)
    reg, coded = 0, []
    for b in info:
        reg = (int(b) << 6) | (reg >> 1)
        coded += [bin(reg & g).count("1") & 1 for g in (0o171, 0o133)]
    h, _ = identify.bits(np.array(coded, np.uint8))[0]
    assert (h.kind, h.name) == ("conv-config", "k7_171_133/1_2")
