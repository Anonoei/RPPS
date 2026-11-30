"""Van Jacobson TCP/IP header compression (RFC 1144), the definitions compression/vj_ppp and vj_slip, against vectors
made by the RFC's own sample code (appendix A, compiled): its compressor's packets for a short exchange between two
connections. Decompressing them gives the datagrams back; compressing the datagrams gives them bit for bit"""
import numpy as np
import pytest

import rpps as rp
from support.packets import feed

PPP = {0x40: 0x21, 0x70: 0x2F, 0x80: 0x2D} # The RFC code's packet types as PPP protocol numbers (RFC 1332)

# (datagram, the RFC code's packet type, what its compressor sent): special cases (unidirectional data, echoed typing),
# one and three byte deltas, data after a bare ack, a retransmission, a second connection with TCP options, a negative
# window change, an IP ID that repeats or jumps, an urgent pointer of 0, a sequence jump past 16 bits
VECTORS = [
    ("4500002900fe4000400625cf0a0000010a00000203e80017ffffff00000010005010100037d1000041",
     0x70, "4500002900fe4000400025cf0a0000010a00000203e80017ffffff00000010005010100037d1000041"),
    ("4500002900ff4000400625ce0a0000010a00000203e80017ffffff01000010005010100016d0000062",
     0x80, "0f16d062"),
    ("4500002901004000400625cd0a0000010a00000203e80017ffffff02000010015010100015ce000063",
     0x80, "0b15ce63"),
    ("4500002a01014000400625cb0a0000010a00000203e80017ffffff030000100250181000145f00006464",
     0x80, "1b145f6464"),
    ("4500002801024000400625cc0a0000010a00000203e80017ffffff050000112e50101000779f0000",
     0x80, "0c779f00012c02"),
    ("4500002901034000400625ca0a0000010a00000203e80017ffffff050000112e50101000129e000065",
     0x80, "00129e65"),
    ("4500002901044000400625c90a0000010a00000203e80017ffffff050000112e50101000129e000065",
     0x70, "4500002901044000400025c90a0000010a00000203e80017ffffff050000112e50101000129e000065"),
    ("4500003900ff4000400625be0a0000010a00000203e90017ffffff000000100080101000fbe200000101080a000000000000000068656c6c6f",
     0x70, "4500003900ff4000400125be0a0000010a00000203e90017ffffff000000100080101000fbe200000101080a000000000000000068656c6c6f"),
    ("4500003901064000400625b70a0000010a00000203e90017ffffff050000100080100f9cf23700000101080a0000000000000000776f726c64",
     0x80, "2af23700ff9c0507776f726c64"),
    ("4500002901044000400625c90a0000010a00000203e80017ffffff060000112e50101000119d000066",
     0x80, "6f00119d00000066"),
    ("45000029023040004006249d0a0000010a00000203e80017ffffff070000112e50301000107c000067",
     0x80, "29107c0000000100012c67"),
    ("45000029023140004006249c0a0000010a00000203e800170001ff070000112e501010000f9b000068",
     0x70, "45000029023140004000249c0a0000010a00000203e800170001ff070000112e501010000f9b000068"),
    ("45000029023240004006249b0a0000010a00000203e800170001ff080000112e501010010e99000069",
     0x80, "0a0e99010169"),
]
VECTORS = [(bytes.fromhex(p), t, bytes.fromhex(c)) for p, t, c in VECTORS]

def slip(t, c):
    """The packet as SLIP sends it: its type in the first byte's top bits (RFC 1144 B.1)"""
    return bytes([c[0] | t]) + c[1:] if t in (0x70, 0x80) else c

@pytest.mark.parametrize("name", ["vj_ppp", "vj_slip"])
def test_decompresses_the_rfc_codes_packets(name):
    op = rp.link.load(f"compression/{name}")
    if name == "vj_ppp":
        sent = [(c, {"ppp": PPP[t]}) for _, t, c in VECTORS]
    else:
        sent = [(slip(t, c), {}) for _, t, c in VECTORS]
    got, messages, est = feed(op, sent, decode=True)
    assert [g for g, _ in got] == [p for p, _, _ in VECTORS]
    # Rebuilt packets pass the TCP checksum; a full one is as sent, with nothing checked
    assert [ok for _, ok in messages] == [None if t == 0x70 else True for _, t, _ in VECTORS] and est["dropped"] == 0

@pytest.mark.parametrize("name", ["vj_ppp", "vj_slip"])
def test_compresses_as_the_rfc_code_does(name):
    op = rp.link.load(f"compression/{name}")
    got, _, _ = feed(op, [(p, {}) for p, _, _ in VECTORS], decode=False)
    if name == "vj_ppp":
        assert [(c, pub["ppp"]) for c, pub in got] == [(c, PPP[t]) for _, t, c in VECTORS]
    else:
        assert [c for c, _ in got] == [slip(t, c) for _, t, c in VECTORS]

def test_other_packets_pass():
    udp = bytes.fromhex("4500001c000040004011000a0a0000010a000002") + bytes(8)
    syn = bytearray(VECTORS[0][0])
    syn[33] = 0x02
    for p in (udp, bytes(syn), b"\x60" + bytes(50), b""):
        got, _, _ = feed(rp.link.load("compression/vj_ppp"), [(p, {})], decode=False)
        assert got == ([(p, {**got[0][1], "ppp": 0x21})] if p else [])

def test_a_lost_packet_drops_until_refreshed():
    """A compressed packet that never arrives: the next rebuilds a header whose TCP checksum fails, and its connection's
    packets are dropped until one comes uncompressed. RFC 1144 4.1: after an error indication, packets that name no
    connection are tossed"""
    sent = [(c, {"ppp": PPP[t]}) for _, t, c in VECTORS]
    original = [p for p, _, _ in VECTORS]
    got, messages, est = feed(rp.link.load("compression/vj_ppp"), sent[:2] + sent[3:], decode=True)
    out = [g for g, _ in got]
    assert out[:2] == original[:2] and set(out) <= set(original) # Never a wrong datagram
    assert out == original[:2] + original[6:] # Connection 0 again from its refresh (6) on
    assert est["dropped.check"] == 1 and est["dropped"] == len(sent) - 1 - len(out)
    # With an error indication, no check needed: implicit packets are tossed until one names its connection
    op = rp.link.load("compression/vj_ppp", verify=0)
    sent[3] = (sent[3][0], {"ppp": 0x2D, "lost": 1})
    got, _, est = feed(op, sent[:2] + sent[3:], decode=True)
    assert [g for g, _ in got][:3] == original[:2] + original[6:7]
    assert est["dropped.tossed"] == 3
