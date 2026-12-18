"""Fragments of IP packets recognized from packets (rpps.analysis.framing.segments)"""
import numpy as np
import pytest

from rpps.analysis.framing.segments import search


def udp(k, data):
    seg = (5000).to_bytes(2, "big") + (53).to_bytes(2, "big") + (8 + len(data)).to_bytes(2, "big") + b"\0\0" + data
    ip = bytearray(b"\x45\0" + (20 + len(seg)).to_bytes(2, "big") + k.to_bytes(2, "big") + b"\x40\0\x40\x11\0\0" + bytes([10, 0, 0, 1, 10, 0, 0, 2]))
    s = sum(int.from_bytes(ip[i:i + 2], "big") for i in range(0, 20, 2))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    ip[10:12] = (~s & 0xFFFF).to_bytes(2, "big")
    return bytes(ip) + seg


def cut(header, bit, last, size=48):
    rng = np.random.default_rng(2)
    out = []
    for k in range(40):
        p = udp(k, rng.integers(0, 256, int(rng.integers(10, 200))).astype(np.uint8).tobytes())
        parts = [p[i:i + size] for i in range(0, len(p), size)]
        for i, part in enumerate(parts):
            h = int.from_bytes(rng.integers(0, 256, header).astype(np.uint8).tobytes(), "big")
            mask = 1 << (8*header - 1 - bit)
            h = h | mask if (i == len(parts) - 1) == bool(last) else h & ~mask
            out.append(h.to_bytes(header, "big") + part)
    return out


@pytest.mark.parametrize("header,bit,last", [(1, 0, 1), (1, 7, 0), (2, 9, 1), (4, 30, 1)])
def test_the_header_and_its_last_bit_are_found(header, bit, last):
    fit = search(cut(header, bit, last))
    assert (fit.header, fit.bit, fit.last) == (header, bit, last)
    assert fit.valid == fit.messages == 40


def test_random_packets_are_no_fragments():
    rng = np.random.default_rng(3)
    assert search([rng.integers(0, 256, 60).astype(np.uint8).tobytes() for _ in range(200)]) is None


def test_whole_packets_behind_a_header_are_no_fragments():
    assert search([b"\x80" + udp(k, bytes(30)) for k in range(30)]) is None


def test_identify_notes_them_on_bursts_with_a_crc():
    from types import SimpleNamespace

    from rpps.analysis.identify.capture._waveforms import _compression
    rows = [np.concatenate((np.unpackbits(np.frombuffer(p, np.uint8)), np.ones(16, np.uint8))) for p in cut(1, 0, 1)]
    steps = []
    _compression(SimpleNamespace(add=lambda *a, **k: steps.append((a, k))), "the bursts", rows, 16)
    assert len(steps) == 1 and steps[0][1]["detail"]["bit"] == 0
