"""ROHC (config/compression/rohc.json, RFC 3095 and RFC 3843): both ways, the packet types, and what a bad packet does"""
import struct

import numpy as np
import pytest

import rpps as rp
from rpps.link.serial import load
from support.packets import feed


def internet(b):
    s = sum(struct.unpack(f">{len(b)//2}H", b))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return ~s & 0xFFFF


def packet(profile, i, ttl=64, marker=False, jump=0):
    pay = bytes([i & 255])*24
    if profile == 4:
        proto, body = 253, pay
    else:
        rtp = struct.pack(">BBHII", 0x80, 0x80 if marker else 0, (500 + i) & 0xFFFF, 9000 + 160*(i + jump), 0x1234) if profile == 1 else b""
        proto, body = 17, struct.pack(">HHHH", 5004, 5006, 8 + len(rtp) + len(pay), 0x1111 + i) + rtp + pay
    h = bytearray(struct.pack(">BBHHHBBH4s4s", 0x45, 0, 20 + len(body), 1000 + i, 0x4000, ttl, proto, 0, b"\x0a\0\0\1", b"\x0a\0\0\2"))
    struct.pack_into(">H", h, 10, internet(bytes(h)))
    return bytes(h) + body


def run(packets, encode, **controls):
    op = load("compression/rohc")
    op.control(**controls)
    out, y = [], None
    for p in packets:
        d = rp.Data(np.unpackbits(np.frombuffer(p, np.uint8)).astype(bool),
                    **({} if y is None else {"ctx": y.ctx, "stream": y.stream}))
        y = (d * op) if encode else (d / op)
        out.append(np.packbits(np.asarray(y.data).astype(bool)).tobytes())
    return out


@pytest.mark.parametrize("profile", [1, 2, 4])
@pytest.mark.parametrize("flow", [0, 5])
def test_both_ways(profile, flow):
    sent = [packet(profile, i, ttl=64 if i < 25 else 61) for i in range(40)]
    wire = run(sent, True, profile=profile, flow=flow, kept_stride=160)
    assert run(wire, False) == sent
    head = 1 if flow else 0
    kinds = [w[head] for w in wire]
    assert kinds[:3] == [0xFD]*3        # three IR packets to begin
    assert kinds[25] == 0xF8            # the TTL changed: IR-DYN
    assert all(k < 0x80 for k in kinds[4:25]) # UO-0 while everything follows the sequence number
    assert all(w[0] == 0xE0 + flow for w in wire) if flow else all(w[0] < 0xE0 or w[0] >= 0xF0 for w in wire)


def test_uo0_is_one_octet_for_ip():
    sent = [packet(4, i) for i in range(12)]
    wire = run(sent, True, profile=4)
    assert [len(w) - 24 for w in wire[3:]] == [1]*9


def test_uor2_for_an_rtp_marker():
    sent = [packet(1, i, marker=i == 8) for i in range(12)]
    wire = run(sent, True, profile=1, kept_stride=160)
    assert wire[8][0] >> 5 == 0b110 and run(wire, False) == sent


@pytest.mark.parametrize("lost", [1, 9, 14])
def test_lost_packets_within_the_sequence_bits(lost):
    sent = [packet(2, i) for i in range(40)]
    wire = run(sent, True, profile=2)
    keep = [k for k in range(40) if not 10 <= k < 10 + lost]
    assert run([wire[k] for k in keep], False) == [sent[k] for k in keep]


def test_a_corrupt_header_is_dropped_and_the_context_kept():
    sent = [packet(2, i) for i in range(15)]
    wire = run(sent, True, profile=2)
    bad = bytearray(wire[8])
    bad[0] ^= 0x01 # the CRC of a UO-0
    out = run(wire[:8] + [bytes(bad)] + wire[9:], False)
    assert out == sent[:8] + [b""] + sent[9:]


def test_a_corrupt_ir_sets_nothing_up():
    sent = [packet(2, i) for i in range(6)]
    wire = run(sent, True, profile=2, irs=1)
    bad = bytearray(wire[0])
    bad[6] ^= 0x10 # in the static chain
    assert run([bytes(bad)] + wire[1:], False) == [b""]*6

# headers as rohc-lib compressed them (the payload is 40 bytes of the packet's number), for traffic where the RTP flow's
# IP-ID jumps at packet 37 and is called random: an extension that changes how the UOR-2 before it is read
REFERENCE = {
    1: "fd01a440110a0000010a000002138c138e0000123400400514a0001111900001fa000026e80004 fd016640110a0000010a000002138c138e0000123400400515a0001112900001fb00002788000580a0 "
       "fd015f40110a0000010a000002138c138e0000123400400516a0001113900001fc00002828000580a0 fd016040110a0000010a000002138c138e0000123400400517a0001114900001fd000028c8000580a0 "
       "d2beded1684280a01115 7b1116 041117 0d1118 101119 1e111a 26111b 28111c 33111d 3a111e 42111f 481120 541121 5d1122 631123 6d1124 741125 7a1126 041127 0d1128 171129 "
       "18112a 20112b 2e112c 35112d 3c112e 44112f 4e1130 521131 5b1132 641133 6a1134 731135 d19fb5ca2606641136 c020ddde246404451137 c021f8de246504451138 c02293de246604451139 "
       "c7a38ace240445113a 26113b 2f113c 31113d",
    2: "fd02b240110a0000010a000002138c138e00400514a00011110002 fd02c340110a0000010a000002138c138e00400515a00011120003 fd029540110a0000010a000002138c138e00400516a00011130004 "
       "fd022640110a0000010a000002138c138e00400517a00011140005 341115 3e1116 421117 4e1118 511119 5b111a 67111b 6f111c 72111d 78111e",
    4: "fd042440fd0a0000010a000002004003e8a0000002 fd045c40fd0a0000010a000002004003e9a0000003 fd04d340fd0a0000010a000002004003eaa0000004 fd04ab40fd0a0000010a000002004003eba0000005 "
       "30 39 42 4b 57 5e 65 6c 72 7b",
}

def _reference_packets(p, n):
    out, ident, seq, ts = [], 1000, 500, 9000
    for i in range(n):
        pay = bytes([i])*40
        if p != 4:
            ident = (ident + (1 if i % 37 else 300)) & 0xFFFF
        else:
            ident = 1000 + i
        step = 1 if i % 53 else 6
        seq += step
        ts += 160*step
        proto, body = 253, pay
        if p != 4:
            rtp = struct.pack(">BBHII", 0x80, 0, seq, ts, 0x1234) if p == 1 else b""
            proto, body = 17, struct.pack(">HHHH", 5004, 5006, 8 + len(rtp) + 40, 0x1111 + i) + rtp + pay
        h = bytearray(struct.pack(">BBHHHBBH4s4s", 0x45, 0, 20 + len(body), ident, 0x4000, 64, proto, 0, b"\x0a\0\0\1", b"\x0a\0\0\2"))
        s = sum(struct.unpack(">10H", h))
        while s >> 16:
            s = (s & 0xFFFF) + (s >> 16)
        struct.pack_into(">H", h, 10, ~s & 0xFFFF)
        out.append(bytes(h) + body)
    return out

@pytest.mark.parametrize("p", sorted(REFERENCE))
def test_reads_what_rohc_lib_sends(p):
    headers = REFERENCE[p].split()
    wire = [bytes.fromhex(h) + bytes([i])*40 for i, h in enumerate(headers)]
    got, _, _ = feed(rp.link.load("compression/rohc"), [(w, {}) for w in wire])
    assert [g for g, _ in got] == _reference_packets(p, len(headers))
