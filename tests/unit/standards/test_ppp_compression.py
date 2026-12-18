"""Payload compression against its standards' formats, from transmitters written here: PPP Deflate (RFC 1979) over zlib,
IP payload compression (RFC 2394), LZS's bit stream (RFC 1967 2.5.7, RFC 2395) written out bit by bit, and its PPP
packets (RFC 1974 sequence numbers, RFC 1967 LZS-DCP). Compression of Stac / LZS data has no published test vectors"""
import gzip
import zlib

import numpy as np
import pytest

import rpps as rp
from rpps.link import lzs
from support.packets import feed


def text(rng, n):
    words = [b"link", b"packet", b"0123456789", b" ", b"\0\0\0\0", bytes(rng.integers(0, 256, 6).astype(np.uint8))]
    out = b""
    while len(out) < n:
        out += words[int(rng.integers(len(words)))]
    return out[:n]

def ppp_packets(rng, n=60):
    """PPP packets from the protocol field: IP (00 21), some LCP (C0 21), some that won't compress"""
    out = []
    for k in range(n):
        if k % 11 == 5:
            out.append(b"\xc0\x21" + text(rng, 20))
        elif k % 7 == 3:
            out.append(b"\x00\x21" + bytes(rng.integers(0, 256, 80).astype(np.uint8)))
        else:
            out.append(b"\x00\x21" + text(rng, int(rng.integers(1, 700))))
    return out

class Deflater:
    """RFC 1979's transmitter"""
    def __init__(self):
        self.c, self.seq = zlib.compressobj(9, zlib.DEFLATED, -15), 0

    def send(self, p):
        """(the packet on the link, what a receiver gives back)"""
        if p[0] >= 0x40: # Not compressed, nor in the history
            return p, p
        plain = p[1:] if p[0] == 0 else p
        body = self.c.compress(plain) + self.c.flush(zlib.Z_SYNC_FLUSH)
        assert body.endswith(b"\0\0\xff\xff")
        seq, self.seq = self.seq.to_bytes(2, "big"), (self.seq + 1) % 65536
        wire = b"\x00\xfd" + seq + body[:-4]
        if len(wire) >= len(p): # Sent as it is, but part of the history and the count
            return p, p
        return wire, plain

def test_ppp_deflate_with_its_history(rng):
    tx = Deflater()
    sent = [tx.send(p) for p in ppp_packets(rng)]
    assert any(w == p and w[0] == 0 for w, p in sent) and any(w[:2] == b"\x00\xfd" for w, _ in sent)
    for framed in (False, True):
        got, messages, est = feed(rp.link.load("compression/deflate_ppp"), [(w, {}) for w, _ in sent], rng=rng if framed else None,
                                  framed=framed)
        assert [g for g, _ in got] == [p for _, p in sent] and est["dropped"] == 0

def test_ppp_deflate_loss_drops_until_the_reset_ack(rng):
    tx = Deflater()
    sent = [tx.send(p) for p in ppp_packets(rng, 20)]
    tx = Deflater() # (the Reset-Ack: dictionary and sequence start again)
    after = [tx.send(p) for p in ppp_packets(rng, 20)]
    lost = [i for i, (w, _) in enumerate(sent) if w[:2] == b"\x00\xfd"][3]
    link = [(w, {}) for w, _ in sent[:lost] + sent[lost + 1:]] + [(after[0][0], {"reset": 1})] + [(w, {}) for w, _ in after[1:]]
    got, _, est = feed(rp.link.load("compression/deflate_ppp"), link)
    want = [p for _, p in sent[:lost]] + [p for w, p in sent[lost + 1:] if w[:2] != b"\x00\xfd"] + [p for _, p in after]
    assert [g for g, _ in got] == want # Uncompressed ones still come through, nothing wrong does
    assert est["dropped.sequence"] >= 1 and est["dropped"] == len(link) - len(got)

def test_ppp_deflate_started_mid_stream_is_untrusted(rng):
    tx = Deflater()
    sent = [tx.send(p) for p in ppp_packets(rng, 12)]
    got, _, est = feed(rp.link.load("compression/deflate_ppp"), [(w, {}) for w, _ in sent[2:]])
    assert [g for g, _ in got] == [p for w, p in sent[2:] if w[:2] != b"\x00\xfd"]

def test_ppp_deflate_transmit_reads_back_as_the_standard_says(rng):
    pk = ppp_packets(rng)
    got, _, _ = feed(rp.link.load("compression/deflate_ppp"), [(p, {}) for p in pk], decode=False)
    d, seq = zlib.decompressobj(-15), 0
    for p, (w, _) in zip(pk, got):
        if w[:2] == b"\x00\xfd":
            assert int.from_bytes(w[2:4], "big") == seq
            assert d.decompress(w[4:] + b"\0\0\xff\xff") == p[1:]
            seq += 1
        else:
            assert w == p
            if p[0] == 0: # In the history, as a stored block
                n = (len(p) - 1).to_bytes(2, "little")
                d.decompress(b"\0" + n + bytes(255 - x for x in n) + p[1:])
                seq += 1
    assert seq > 40

def raw_deflate(p):
    c = zlib.compressobj(6, zlib.DEFLATED, -15) # (zlib.compress takes wbits from 3.11)
    return c.compress(p) + c.flush()

@pytest.mark.parametrize("name,compress", [("deflate_raw", raw_deflate),
                                           ("deflate_zlib", zlib.compress), ("deflate_gzip", gzip.compress)])
def test_datagrams_alone(rng, name, compress):
    pk = [text(rng, n) for n in (1, 90, 4000, 300)]
    sent = [(compress(p), {}) for p in pk]
    got, _, _ = feed(rp.link.load(f"compression/{name}"), [sent[i] for i in (0, 2, 1, 3)]) # (any order: no history)
    assert [g for g, _ in got] == [pk[i] for i in (0, 2, 1, 3)]
    out, _, _ = feed(rp.link.load(f"compression/{name}"), [(p, {}) for p in pk], decode=False)
    wbits = {"deflate_raw": -15, "deflate_zlib": 15, "deflate_gzip": 31}[name]
    for (c, pub), p in zip(out, pk):
        assert c == p or zlib.decompress(c, wbits) == p # (as it was when no smaller: "expand": false)
    assert len(out) == 4 and len(out[2][0]) < len(pk[2])
    if name != "deflate_raw": # A damaged check, or a packet cut short, drops it
        bad = bytearray(sent[1][0])
        bad[-6] ^= 1
        got, _, est = feed(rp.link.load(f"compression/{name}"), [(bytes(bad), {}), (sent[2][0][:-3], {})])
        assert not got and est["dropped"] == 2

# ---- LZS

def packed(*fields):
    """Bit strings run together, zeros to a whole byte"""
    s = "".join(fields).replace(" ", "")
    s += "0"*(-len(s) % 8)
    return int(s, 2).to_bytes(len(s)//8, "big")

def lit(b):
    return "0" + format(b, "08b")

END = "1 1 0000000"

LZS = [
    (b"", packed(END), b""),
    (b"AB", packed(lit(65), lit(66), END), b""),
    (b"ABAB", packed(lit(65), lit(66), "11 0000010", "00", END), b""),           # 7-bit offset 2, length 2
    (b"A"*8, packed(lit(65), "11 0000001", "1110", END), b""),                    # a copy into itself, length 7
    (b"A"*9, packed(lit(65), "11 0000001", "1111 0000", END), b""),               # 8
    (b"A"*23, packed(lit(65), "11 0000001", "1111 1110", END), b""),              # 22
    (b"A"*24, packed(lit(65), "11 0000001", "1111 1111 0000", END), b""),         # 23
    (b"A"*101, packed(lit(65), "11 0000001", "1111" + "1111"*6 + "0010", END), b""),   # 8 + 6*15 + 2 = 100
    (b"xyz", packed("10 00100101100", "01", END), b"xyz" + bytes(297)),           # 11-bit offset 300, length 3
]

@pytest.mark.parametrize("plain,wire,history", LZS)
def test_lzs_bit_stream(plain, wire, history):
    assert lzs.decompress(wire, history) == (plain, None)
    assert lzs.decompress(lzs.compress(plain, history), history) == (plain, None)

def test_lzs_encodes_these_as_written():
    for plain, wire, history in LZS[:2] + LZS[3:7]:
        assert lzs.compress(plain, history) == wire, plain

def test_lzs_bad_data():
    assert lzs.decompress(b"")[1] == "truncated"
    assert lzs.decompress(packed(lit(65)))[1] == "truncated"
    assert lzs.decompress(packed("11 0000001", "00", END))[1] == "corrupt"   # before anything
    assert lzs.decompress(packed("10 00000000000", "00", END), b"abc")[1] == "corrupt"
    bomb = packed(lit(0), "11 0000001", "1111"*100000 + "0000", END)
    assert lzs.decompress(bomb, limit=5000) == (None, "too large")
    assert lzs.decompress(packed(lit(1), lit(2), END), limit=1) == (None, "too large")

def test_lzs_round_trips(rng):
    history = b""
    for n in (1, 2, 3, 40, 3000, 5000, 70):
        for p in (text(rng, n), bytes(rng.integers(0, 256, n).astype(np.uint8)), bytes([7])*n):
            c = lzs.compress(p, history)
            assert lzs.decompress(c, history) == (p, None)
            assert len(c) <= len(p)*9//8 + 3 # At worst every byte a literal
            history = (history + p)[-lzs.WINDOW:]

class Stac:
    """RFC 1974, sequence numbers, one history: 00 FD, sequence, LZS of the packet from its protocol"""
    def __init__(self):
        self.history, self.seq = b"", 1

    def send(self, p):
        if p[0] >= 0x40:
            return p
        wire = b"\x00\xfd" + bytes([self.seq]) + lzs.compress(p, self.history)
        if len(wire) >= len(p): # Sent as it is, outside the history
            return p
        self.history, self.seq = (self.history + p)[-2047:], (self.seq + 1) % 256
        return wire

def test_ppp_lzs_receive_and_loss(rng):
    tx, pk = Stac(), ppp_packets(rng, 300) # (past the sequence number's wrap)
    sent = [tx.send(p) for p in pk]
    got, _, est = feed(rp.link.load("compression/lzs_ppp"), [(w, {}) for w in sent], rng=rng, framed=True)
    assert [g for g, _ in got] == pk and est["dropped"] == 0
    mine, _, _ = feed(rp.link.load("compression/lzs_ppp"), [(p, {}) for p in pk], decode=False)
    assert [w for w, _ in mine] == sent
    lost = [i for i, w in enumerate(sent) if w[:2] == b"\x00\xfd"][5]
    got, _, est = feed(rp.link.load("compression/lzs_ppp"), [(w, {}) for w in sent[:lost] + sent[lost + 1:40]])
    assert [g for g, _ in got] == pk[:lost] + [p for p, w in zip(pk[lost + 1:40], sent[lost + 1:40]) if p == w]
    assert est["dropped.sequence"] >= 1

def test_ppp_lzs_dcp(rng):
    """RFC 1967: protocol, a DCP header (E, C/U, R-A), the sequence number, the data and the check byte when compressed"""
    pk = [b"\x00\x21" + text(rng, 200), b"\x00\x21" + text(rng, 100), bytes(rng.integers(0, 256, 40).astype(np.uint8)),
          b"\x00\x21" + text(rng, 120)]
    history, wire = b"", []
    for k, p in enumerate(pk):
        ra = 0x20 if k == 0 else 0
        body = lzs.compress(p, history)
        if len(body) + 6 >= len(p):
            wire.append(b"\x00\xfd" + bytes([0x80 | ra, k + 1]) + p)
            continue
        check = 0xFF
        for b in p:
            check ^= b
        if body[-1] == 0: # "MAY be removed"
            body = body[:-1]
        wire.append(b"\x00\xfd" + bytes([0xC0 | ra, k + 1]) + body + bytes([check]))
        history = (history + p)[-2047:]
    assert wire[2][2] == 0x80
    got, _, est = feed(rp.link.load("compression/lzs_ppp_dcp"), [(w, {}) for w in wire])
    assert [g for g, _ in got] == pk and est["dropped"] == 0
    mine, _, _ = feed(rp.link.load("compression/lzs_ppp_dcp"), [(p, {}) for p in pk], decode=False)
    assert [w for w, _ in mine] == wire
    bad = wire[1][:-1] + bytes([wire[1][-1] ^ 1])
    got, _, est = feed(rp.link.load("compression/lzs_ppp_dcp"), [(w, {}) for w in (wire[0], bad, wire[2], wire[3])])
    assert est["dropped.check"] == 1 and est["dropped.untrusted"] == 1 and len(got) == 2 # (raw ones need no history)
    again = b"\x00\xfd\xe0\x09" + lzs.compress(pk[1])
    check = 0xFF
    for b in pk[1]:
        check ^= b
    got, _, _ = feed(rp.link.load("compression/lzs_ppp_dcp"), [(w, {}) for w in (wire[0], bad, again + bytes([check]))])
    assert [g for g, _ in got] == [pk[0], pk[1]] # R-A: the history starts again
