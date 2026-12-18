"""Header compression recognized from packets (rpps.analysis.framing.compression)"""
from types import SimpleNamespace

import numpy as np
import pytest

import rpps as rp
from rpps.analysis.framing.compression import search
from support.packets import feed


def udp(k, data):
    seg = (5000).to_bytes(2, "big") + (53).to_bytes(2, "big") + (8 + len(data)).to_bytes(2, "big") + b"\0\0" + data
    ip = bytearray(b"\x45\0" + (20 + len(seg)).to_bytes(2, "big") + k.to_bytes(2, "big") + b"\x40\0\x40\x11\0\0" + bytes([10, 0, 0, 1, 10, 0, 0, 2]))
    s = sum(int.from_bytes(ip[i:i + 2], "big") for i in range(0, 20, 2))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    ip[10:12] = (~s & 0xFFFF).to_bytes(2, "big")
    return bytes(ip) + seg

NAMES = ["rohc", "deflate_raw"]

def test_rohc_is_named():
    got, _, _ = feed(rp.link.load("compression/rohc"), [(udp(k, bytes([k])*40), {}) for k in range(60)], decode=False)
    fits = search([p for p, _ in got], NAMES)
    assert [f.name for f in fits] == ["rohc"] and fits[0].rebuilt == 60

def test_ip_as_it_is_is_not_compressed():
    assert search([udp(k, bytes([k])*40) for k in range(20)], NAMES) == []

def test_random_packets_are_not():
    rng = np.random.default_rng(1)
    assert search([rng.integers(0, 256, 50).astype(np.uint8).tobytes() for _ in range(60)], NAMES) == []

@pytest.mark.parametrize("header", [b"", b"\xff\x03"])
def test_identify_notes_it_on_bursts_with_a_crc(header):
    from rpps.analysis.identify.capture._waveforms import _compression
    got, _, _ = feed(rp.link.load("compression/rohc"), [(udp(k, bytes([k])*40), {}) for k in range(30)], decode=False)
    rows = [np.concatenate((np.unpackbits(np.frombuffer(header + p, np.uint8)), np.ones(16, np.uint8))) for p, _ in got]
    steps = []
    _compression(SimpleNamespace(add=lambda *a, **k: steps.append((a, k))), "the bursts", rows, 16)
    assert len(steps) == 1 and steps[0][1]["detail"]["compression"] == "rohc"


def test_identify_notes_none_on_random_bursts():
    from rpps.analysis.identify.capture._waveforms import _compression
    rng = np.random.default_rng(4)
    steps = []
    _compression(SimpleNamespace(add=lambda *a, **k: steps.append(a)), "the bursts", [rng.integers(0, 2, 416).astype(np.uint8) for _ in range(20)], 16)
    assert steps == []
