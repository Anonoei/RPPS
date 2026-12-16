"""Packet compression operators (rpps.link.compression, .context, .payload): any block cut, status instead of exceptions,
bounded output, a definition with a link sequence of its own, and the profile step (PPP over HDLC, built here)"""
import json
import zlib

import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError
from support.packets import feed, bits

ALL = rp.link.ls()["compression"]

def datagram(k, data, port=5000):
    """A TCP/IPv4 datagram of one connection, the k-th, with its checksums"""
    def csum(b):
        b += b"\0"*(len(b) % 2)
        s = sum(int.from_bytes(b[i:i + 2], "big") for i in range(0, len(b), 2))
        while s >> 16:
            s = (s & 0xFFFF) + (s >> 16)
        return (~s & 0xFFFF).to_bytes(2, "big")
    src, dst = bytes([10, 0, 0, 1]), bytes([10, 0, 0, 2])
    tcp = port.to_bytes(2, "big") + (80).to_bytes(2, "big") + (1000*k).to_bytes(4, "big") + (7).to_bytes(4, "big") \
        + b"\x50\x10\x10\x00\0\0\0\0" + data
    tcp = tcp[:16] + csum(src + dst + b"\0\6" + len(tcp).to_bytes(2, "big") + tcp) + tcp[18:]
    ip = b"\x45\0" + (20 + len(tcp)).to_bytes(2, "big") + k.to_bytes(2, "big") + b"\x40\0\x40\6\0\0" + src + dst
    return ip[:10] + csum(ip) + ip[12:] + tcp

def udp(k, data):
    """A UDP/IPv4 datagram of one flow, the k-th, without a UDP checksum"""
    seg = (5000).to_bytes(2, "big") + (53).to_bytes(2, "big") + (8 + len(data)).to_bytes(2, "big") + b"\0\0" + data
    ip = bytearray(b"\x45\0" + (20 + len(seg)).to_bytes(2, "big") + k.to_bytes(2, "big") + b"\x40\0\x40\x11\0\0" + bytes([10, 0, 0, 1, 10, 0, 0, 2]))
    s = sum(int.from_bytes(ip[i:i + 2], "big") for i in range(0, 20, 2))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    ip[10:12] = (~s & 0xFFFF).to_bytes(2, "big")
    return bytes(ip) + seg

def traffic(rng, size, n=40):
    return [datagram(k, bytes(rng.integers(97, 101, size).astype(np.uint8)), 5000 + k % 3 % 2) for k in range(n)]

def compressed(name, rng):
    """(plain packets, [(packet on the link, controls to read it with)])"""
    # (PPP payload compression gives the protocol field back in one byte)
    if name == "rohc":
        pk = [udp(k, bytes(rng.integers(97, 101, 30).astype(np.uint8))) for k in range(40)]
    else:
        pk = traffic(rng, 30) if name.startswith("vj") else [b"\x21" + p for p in traffic(rng, 600)]
    sent, _, est = feed(rp.link.load(f"compression/{name}"), [(p, {}) for p in pk], decode=False)
    assert est["dropped"] == 0
    given = rp.link.load(f"compression/{name}").values
    return pk, [(w, {k: pub[k] for k in given}) for w, pub in sent]

@pytest.mark.parametrize("name", ALL)
def test_both_ways_however_the_stream_is_cut(name, rng):
    pk, sent = compressed(name, rng)
    assert sum(len(w) for w, _ in sent) < sum(map(len, pk))*0.8
    for framed, cut in ((False, None), (True, None), (True, rng)):
        got, messages, est = feed(rp.link.load(f"compression/{name}"), sent, rng=cut, framed=framed)
        assert [g for g, _ in got] == pk and est["packets"] == len(pk) and est["dropped"] == 0
        # True only where a check ran: the TCP checksum of a rebuilt header, a check byte, zlib's and gzip's own
        want = {"deflate_zlib": {True}, "deflate_gzip": {True}, "lzs_ppp_dcp": {True, None}, "vj_ppp": {True, None},
                "vj_slip": {True, None}, "rohc": {True}}.get(name, {None})
        assert {ok for _, ok in messages} <= want and (True in want) == (True in {ok for _, ok in messages})
    # Compressing a packet that arrives in pieces
    out, _, _ = feed(rp.link.load(f"compression/{name}"), [(p, {}) for p in pk], decode=False, rng=rng, framed=True)
    assert [w for w, _ in out] == [w for w, _ in sent]

@pytest.mark.parametrize("name", ALL)
def test_junk_gives_status_not_exceptions(name, rng):
    pk, sent = compressed(name, rng)
    junk = []
    for k in range(600):
        w, c = sent[int(rng.integers(len(sent)))]
        w = bytearray(w[:int(rng.integers(0, len(w) + 1))] if k % 3 == 0 else w)
        for _ in range(int(rng.integers(0, 4))):
            if w:
                w[int(rng.integers(min(len(w), 12 if k % 2 else len(w))))] ^= 1 << int(rng.integers(8))
        if k % 5 == 0:
            w = bytearray(rng.integers(0, 256, int(rng.integers(0, 60))).astype(np.uint8).tobytes())
        junk.append((bytes(w), c))
    op = rp.link.load(f"compression/{name}")
    got, messages, est = feed(op, junk)
    assert all(len(g) <= 70000 for g, _ in got)
    assert est.get("dropped", 0) == sum(ok is False for _, ok in messages)
    feed(rp.link.load(f"compression/{name}"), junk[:200], decode=False)

@pytest.mark.parametrize("name", ["deflate_raw", "deflate_zlib", "lzs_raw"])
def test_output_is_bounded(name):
    if name == "lzs_raw":
        s = "0" + "0"*8 + "11" + "0000001" + "1111"*20000 + "0000" + "110000000"
        s += "0"*(-len(s) % 8)
        bomb = int(s, 2).to_bytes(len(s)//8, "big")
    else:
        c = zlib.compressobj(9, zlib.DEFLATED, -15 if name == "deflate_raw" else 15)
        bomb = c.compress(bytes(50_000_000)) + c.flush()
    got, messages, est = feed(rp.link.load(f"compression/{name}"), [(bomb, {})])
    assert not got and est["dropped.too large"] == 1 and messages == [(messages[0][0], False)]
    assert messages[0][0]["dropped"] == "too large"

def test_a_part_packet_is_dropped_and_loses_the_history(rng):
    pk, sent = compressed("deflate_ppp", rng)
    op = rp.link.load("compression/deflate_ppp")
    op.control(frame=0, length=8*len(sent[0][0]))
    o = rp.Data(bits(sent[0][0])[:40]) / op
    assert len(o.data) == 0
    op.control(frame=1, length=8*len(sent[1][0]))
    o = rp.Data(bits(sent[1][0]), ctx=o.ctx, stream=o.stream) / op
    est = o.stream.est["deflate_ppp"]
    assert est["dropped.cut short"] == 1 and est["packets"] == 0

def test_a_failed_decode_before_drops_the_packet(rng):
    pk, sent = compressed("vj_ppp", rng)
    got, _, est = feed(rp.link.load("compression/vj_ppp"), sent, framed=True, failed=(0,))
    assert est["dropped.failed"] == 1 and set(g for g, _ in got) <= set(pk)

def test_controls_are_checked():
    op = rp.link.load("compression/vj_ppp")
    with pytest.raises(ConfigError, match="no parameter"):
        op.control(protocol=1)
    with pytest.raises(ConfigError, match="unknown parameter"):
        rp.link.load("compression/lzs_raw", window=9)

SEQUENCE = {
    "type": "context", "tags": ["example"], "contexts": 4,
    "header": [{"name": "kind", "at": 0, "bits": 8}, {"name": "counter", "at": 8, "bits": 16}, {"name": "tag", "at": 24, "bits": 8},
               {"name": "port", "at": 32, "bits": 8}],
    "length": 5,
    "codes": {"delta": [{"bits": 7, "prefix": "0"}, {"bits": 15, "prefix": "1", "offset": -16384}]},
    "types": {
        "full": {"if": "first >= 128", "full": {"cid": "kind & 3", "restore": {"kind": 1}, "keep": {"n": 0}}},
        "short": {"if": "first < 128", "flags": ["_t", "t"], "cid": {"bits": 2},
                  "items": [{"var": "n", "bits": 4}, {"field": "counter", "op": "add", "code": "delta"},
                            {"field": "tag", "if": "t"}],
                  "require": "n == (kept_n + 1) % 16", "keep": {"n": "n"}}},
    "tx": {"flow": ["port"], "full": "full", "compressed": "short", "set": {"kind": "128 | cid"},
           "vars": {"n": "(kept_n + 1) % 16"}, "flags": {"t": "d_tag != 0"}}}

def test_a_definition_with_its_own_sequence(tmp_path, monkeypatch, rng):
    """Context variables and "require": a gap in a link sequence distrusts that context only, until a full packet"""
    (tmp_path/"compression").mkdir()
    (tmp_path/"compression"/"demo_sequence.json").write_text(json.dumps(SEQUENCE))
    monkeypatch.setattr(rp._config.current, "_EXTRA", [tmp_path, *rp._config.current._EXTRA])
    pk = [b"\x01" + (300*k - 40*(k % 3)).to_bytes(2, "big") + bytes([k//5, k % 2]) + bytes([k])*3 for k in range(20)]
    sent, _, _ = feed(rp.link.load("compression/demo_sequence"), [(p, {}) for p in pk], decode=False)
    wire = [w for w, _ in sent]
    assert sum(w[0] >= 128 for w in wire) == 2 and sum(map(len, wire)) < sum(map(len, pk))
    got, _, est = feed(rp.link.load("compression/demo_sequence"), [(w, {}) for w in wire])
    assert [g for g, _ in got] == pk
    got, _, est = feed(rp.link.load("compression/demo_sequence"), [(w, {}) for w in wire[:6] + wire[7:]])
    assert [g for g, _ in got] == pk[:6] + [p for k, p in enumerate(pk) if k > 6 and k % 2 != 6 % 2]
    assert est["dropped.sequence"] == 1 and est["dropped.no context"] == len(pk) - 7 - 1 - len(got) + 6

def test_profile_step_ppp_over_hdlc(tmp_path, monkeypatch, rng):
    """{"link": "compression"} after a frame and a header step that says each packet's PPP protocol and length"""
    for d in ("header/link", "profile/demo"):
        (tmp_path/d).mkdir(parents=True)
    (tmp_path/"header/link/demo_ppp.json").write_text(json.dumps({
        "type": "link", "tags": ["example"], "framed": True,
        "fields": [{"name": "address", "bits": 8, "default": 255}, {"name": "control", "bits": 8, "default": 3},
                   {"name": "protocol", "bits": 16, "default": 33}]}))
    (tmp_path/"profile/demo/ppp_vj.json").write_text(json.dumps({
        "tags": ["example"],
        "steps": [{"link": "framing", "id": "frame", "name": "hdlc"}, {"link": "header", "id": "hdr", "name": "demo_ppp"},
                  {"link": "compression", "id": "vj", "name": "vj_ppp"}],
        "controls": {
            "frame": {"on": "rx", "drive": {"hdr": {"frame": "frame", "length": "frame_bits"}}},
            "hdr": {"on": "rx", "drive": {"vj": {"frame": "bits", "length": "bits", "ppp": "protocol"}}},
            "vj": {"on": "tx", "drive": {"hdr": {"protocol": "ppp"}}}}}))
    monkeypatch.setattr(rp._config.current, "_EXTRA", [tmp_path, *rp._config.current._EXTRA])
    pk, sent = compressed("vj_ppp", rng)
    pk, sent = pk[:12], sent[:12]
    fr = rp.link.load("frame/hdlc")
    wire = [b"\xff\x03" + c["ppp"].to_bytes(2, "big") + w for w, c in sent]
    line = np.concatenate([np.asarray((rp.Data(w) * fr).data) for w in wire])
    p = rp.profile.load("demo/ppp_vj")
    for size in (len(line), 700, 61):
        rx = p.rx()
        stream, got = None, []
        for i in range(0, len(line), size):
            d = rp.Data(line[i:i + size], stream=stream, flush=i + size >= len(line))
            stream = d.stream
            rx(d)
            got += [m.payload for m in rx.take_messages() if m.kind == "vj" and m.crc_ok is not False]
        assert got == pk, size
    # Transmitting: the compression step names each packet's protocol to the header step, which frames it
    tx, rx, stream, rstream, got = p.tx(), p.rx(), None, None, []
    for k, w in enumerate(pk):
        d = rp.Data(w, stream=stream, flush=k == len(pk) - 1)
        stream = d.stream
        r = rp.Data(np.asarray((tx(d)).data), stream=rstream, flush=k == len(pk) - 1)
        rstream = r.stream
        rx(r)
        got += [m.payload for m in rx.take_messages() if m.kind == "vj" and m.crc_ok is not False]
    assert got == pk

@pytest.mark.parametrize("spec", [
    {"type": "deflate", "wrap": "zlib", "history": True, "tx": {}},
    {"type": "lzs", "history": True, "fields": [{"name": "seq", "bits": 8}], "count": "seq", "modulo": 256,
     "check": {"crc": "crc16_x25", "at": "start"}, "tx": {"fields": {"seq": "n % 256"}}}])
def test_payload_variants_with_a_history(spec, rng):
    """A zlib stream across packets; a check before the data (RFC 1974's CRC mode); a loss asks for a reset"""
    def op():
        return rp.link.Compression.load("demo", spec)
    pk = [bytes(rng.integers(97, 101, 300).astype(np.uint8)) for _ in range(8)]
    sent, _, _ = feed(op(), [(p, {}) for p in pk], decode=False)
    wire = [(w, {}) for w, _ in sent]
    got, _, est = feed(op(), wire, rng=rng, framed=True)
    assert [g for g, _ in got] == pk
    got, _, est = feed(op(), wire[:3] + [(wire[3][0], {"lost": 1})] + wire[4:])
    assert [g for g, _ in got] == pk[:3] and est["dropped"] == 5
    again, _, _ = feed(op(), [(p, {"reset": 1} if k == 4 else {}) for k, p in enumerate(pk)], decode=False)
    got, _, _ = feed(op(), [wire[0], (again[4][0], {"lost": 1, "reset": 1})] + [(w, {}) for w, _ in again[5:]])
    assert [g for g, _ in got] == [pk[0], *pk[4:]]

@pytest.mark.parametrize("name", ["vj_ppp", "vj_slip"])
def test_headers_unverified_junk(name, rng):
    """Without the checksum, damaged packets still only give status"""
    pk, sent = compressed(name, rng)
    op = rp.link.load(f"compression/{name}", verify=0)
    junk = []
    for k in range(3000):
        w, c = sent[int(rng.integers(len(sent)))]
        w = bytearray(w[:int(rng.integers(0, len(w) + 1))] if k % 4 == 0 else w)
        for _ in range(int(rng.integers(0, 3))):
            if w:
                w[int(rng.integers(min(len(w), 45)))] ^= 1 << int(rng.integers(8))
        junk.append((bytes(w), c))
    got, messages, est = feed(op, junk)
    assert est["packets"] + est["dropped"] == len(messages) and all(len(g) <= 65536 for g, _ in got)
    feed(rp.link.load(f"compression/{name}"), junk, decode=False)

def test_losing_every_context(tmp_path, monkeypatch):
    spec = {**SEQUENCE, "lost": "all"}
    pk = [b"\x01" + k.to_bytes(2, "big") + b"\x07\x09abc" for k in range(6)]
    sent, _, _ = feed(rp.link.Compression.load("demo", spec), [(p, {}) for p in pk], decode=False)
    link = [(w, {"lost": 1} if k == 3 else {}) for k, (w, _) in enumerate(sent)]
    got, _, est = feed(rp.link.Compression.load("demo", spec), link)
    assert [g for g, _ in got] == pk[:3] and est["dropped.no context"] == 3
