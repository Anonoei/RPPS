"""tx "refresh" of a context compression: full packets sent again by count and by a clock"""

import pytest

import rpps as rp
from rpps import _config
from rpps.errors import ConfigError
from rpps.link.context import HeaderCompression
from support.packets import feed


def datagram(k, data):
    """A TCP/IPv4 datagram of one connection, the k-th, with its checksums"""
    def csum(b):
        b += b"\0"*(len(b) % 2)
        s = sum(int.from_bytes(b[i:i + 2], "big") for i in range(0, len(b), 2))
        while s >> 16:
            s = (s & 0xFFFF) + (s >> 16)
        return (~s & 0xFFFF).to_bytes(2, "big")
    src, dst = bytes([10, 0, 0, 1]), bytes([10, 0, 0, 2])
    tcp = (5000).to_bytes(2, "big") + (80).to_bytes(2, "big") + (1000*k).to_bytes(4, "big") + (7).to_bytes(4, "big") \
        + b"\x50\x10\x10\x00\0\0\0\0" + data
    tcp = tcp[:16] + csum(src + dst + b"\0\6" + len(tcp).to_bytes(2, "big") + tcp) + tcp[18:]
    ip = b"\x45\0" + (20 + len(tcp)).to_bytes(2, "big") + k.to_bytes(2, "big") + b"\x40\0\x40\6\0\0" + src + dst
    return ip[:10] + csum(ip) + ip[12:] + tcp


def _definition(refresh, **given):
    obj = _config.resolve(_config.read(_config.find("compression", "vj_ppp")))
    obj["tx"]["refresh"] = refresh
    obj["given"] = {**(obj.get("given") or {}), **given}
    return HeaderCompression("t", {"base": "compression", **obj})


def _flow(n):
    return [datagram(k, b"a"*20) for k in range(n)]


def _send(op, packets):
    sent, _, _ = feed(op, [(p, c) for p, c in packets], decode=False)
    return sent


def _full(sent):
    plain = rp.link.load("compression/vj_ppp")
    return [i for i, (_, pub) in enumerate(sent) if pub["ppp"] == plain.tx["sends"][plain.tx["full"]]["ppp"]]


def test_without_it_only_the_first_is_full():
    assert _full(_send(rp.link.load("compression/vj_ppp"), [(p, {}) for p in _flow(40)])) == [0]


@pytest.mark.parametrize("every", [1, 7, 16])
def test_every_so_many_packets(every):
    assert _full(_send(_definition({"packets": every}), [(p, {}) for p in _flow(50)])) == list(range(0, 50, every))


def test_after_so_long():
    ticks = [100*k if k < 20 else 1900 + 1000*(k - 19) for k in range(30)]
    sent = _send(_definition({"clock": "ticks", "after": 450}, ticks=0), [(p, {"ticks": t}) for p, t in zip(_flow(30), ticks)])
    assert _full(sent) == [0, 5, 10, 15, *range(20, 30)]


def test_what_is_sent_is_received():
    packets = _flow(40)
    sent = _send(_definition({"packets": 9}), [(p, {}) for p in packets])
    plain = rp.link.load("compression/vj_ppp")
    got, _, est = feed(plain, [(w, {k: pub[k] for k in plain.values}) for w, pub in sent])
    assert [g for g, _ in got] == packets and est["dropped"] == 0


def test_a_receiver_that_missed_the_start_catches_up():
    packets = _flow(40)
    sent = _send(_definition({"packets": 9}), [(p, {}) for p in packets])
    plain = rp.link.load("compression/vj_ppp")
    got, _, _ = feed(plain, [(w, {k: pub[k] for k in plain.values}) for w, pub in sent[1:]])
    assert [g for g, _ in got] == packets[9:]


@pytest.mark.parametrize("bad, says", [({"after": 5}, "takes"), ({"packets": 0}, "at least 1, not 0"),
                                       ({"clock": "nope", "after": 5}, "under"), ({"often": 3}, "takes")])
def test_said_wrong(bad, says):
    with pytest.raises(ConfigError, match=says):
        _definition(bad)
