"""Which header compression a stream of packets is under: the definitions that turn them into IP packets

    fits = rp.analysis.framing.compression.search(packets)   # packets: bytes, in the order they were sent
    print(fits[0])        # "compression/rohc: 196 of 200 packets give IPv4 packets whose lengths and checksums hold"

Every definition under config/compression (or `names`) decompresses the packets, and is scored by what it gives that
is an IPv4 packet: the version, a total length that is the packet's, a header checksum that holds, and not what went
in. Data under another format, or under none, gives next to none. A stream must be followed from a packet that sets a
context up (ROHC's IR, VJ's uncompressed TCP), so give it from its start where there is one.
"""
from .. import settings


class CompressionFit:
    """name (the definition), rebuilt (packets it gave as IPv4), packets (how many there were)"""
    __slots__ = ("name", "rebuilt", "packets")

    def __init__(self, name, rebuilt, packets):
        self.name, self.rebuilt, self.packets = name, rebuilt, packets

    def __str__(self):
        return f"compression/{self.name}: {self.rebuilt} of {self.packets} packets give IPv4 packets whose lengths and checksums hold"

    __repr__ = __str__


def _ipv4(p):
    if len(p) < 20 or p[0] >> 4 != 4:
        return False
    h = 4*(p[0] & 15)
    if h < 20 or len(p) < h or int.from_bytes(p[2:4], "big") != len(p):
        return False
    s = sum(int.from_bytes(p[i:i + 2], "big") for i in range(0, h, 2))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return s == 0xFFFF


def _through(op, packets):
    """(packet, what `op` gave for it) of each, fed one after another as a link's runner feeds them; b"" where dropped"""
    import numpy as np
    from ...base import Data
    stream, ctx, pos = None, {}, 0
    for i, p in enumerate(packets):
        bits = np.unpackbits(np.frombuffer(p, np.uint8)).astype(bool)
        x = Data(bits, Fs=1, sps=1, stream=stream, ctx=ctx, flush=i == len(packets) - 1)
        stream = x.stream
        x.meta.pos = pos
        pos += len(bits)
        y = x / op
        ctx = {k: v for k, v in y.ctx.items() if not isinstance(k, str)}
        out, given = np.asarray(y.data, bool), b""
        if stream.control is not None:
            published = [pub for _, pub, *_ in stream.control.published]
            if published and published[-1].get("packet_bits"):
                given = np.packbits(out[len(out) - published[-1]["packet_bits"]:]).tobytes()
            stream.control.published, stream.control.anchors, stream.control.messages = [], [], []
        yield p, given


def search(packets, names=None):
    """[CompressionFit] of the definitions that rebuild IPv4 packets from `packets`, best first; [] when none does.
    names: the definitions tried (default: every one the blind tools may name)"""
    import numpy as np
    from ... import link
    from ...base import Data
    packets = [bytes(p) for p in packets]
    out = []
    for name in (names if names is not None else link.ls(blind=True).get("compression", [])):
        good = sum(b != p and _ipv4(b) for p, b in _through(link.load(f"compression/{name}"), packets))
        if good >= max(settings.compression.MIN_PACKETS, settings.compression.SHARE*len(packets)):
            out.append(CompressionFit(name, int(good), len(packets)))
    return sorted(out, key=lambda f: -f.rebuilt)
