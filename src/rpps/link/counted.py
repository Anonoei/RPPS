"""HDLC frames in a burst that says how many bits it has: a coded header with the length, then the bits of the frames
(flags, stuffing and FCS included) over interleaved Reed-Solomon codewords (VDL Mode 2)

A frame definition's "burst":

    "burst": {"header": "block/linear/vdl_header_25_20",           the header's code
              "length": {"first": 3, "bits": 17, "order": "lsb"},  where the header's message holds the length in bits
              "rs": {"data": 249, "poly": "0x187", "fcr": 120, "prim": 1,
                     "parity": [[2, 0], [30, 2], [67, 4], [249, 6]]}}

The length's bits fill octets, least significant bit first, and the octets rows of `data`, the last row what is left. A
row's check symbols are the first of its code's, as many as "parity" gives its length: [at most this many data octets,
check symbols sent], the last pair a full row's. The data octets go out column by column over the rows (a short last row
drops out of the columns past its end), then the check symbols the same way.

Receiving, the bits given start at a burst's header (a word before it has framed them) and are read once they hold the
whole burst; a header or a codeword that does not decode drops the burst.
"""
import numpy as np

from .. import _strings
from ..errors import ConfigError
from .hdlc import hdlc

_s = _strings.of(__name__)


def _columns(lengths):
    """(row, column) of each octet in the order sent: column by column over rows of these lengths"""
    return [(r, c) for c in range(max(lengths, default=0)) for r, n in enumerate(lengths) if c < n]


class counted(hdlc):
    closing = 0

    def __init__(self, log, burst, *args, **kwargs):
        super().__init__(log, *args, **kwargs)
        from .. import code
        try:
            head, rs = code.load(burst["header"]), burst["rs"]
            length = burst["length"]
            self.first, self.width, self.length_order = int(length["first"]), int(length["bits"]), length.get("order", "msb")
            self.data_octets = int(rs["data"])
            self.parity = [(int(a), int(b)) for a, b in rs["parity"]]
            self.field = (int(str(rs.get("poly", "0x11d")), 0), int(rs.get("fcr", 0)), int(rs.get("prim", 1)))
        except KeyError as e:
            raise ConfigError(_s.frame_burst_needs(e=e)) from None
        self.head_encoder, self.head_decoder = head.encoder, head.decoder
        self.head_k, self.head_n = self.head_encoder.num, self.head_encoder.den
        self.roots = self.parity[-1][1]
        self._rows = {}

    def _rs(self, data, sent):
        key = (data, sent)
        if key not in self._rows:
            from ..code.types.rs import rs
            k = self.data_octets
            poly, fcr, prim = self.field
            self._rows[key] = rs(self.log, k, k + self.roots, 8, poly, fcr, prim,
                                 puncture=list(range(k + sent, k + self.roots)), fill=k - data)
        return self._rows[key]

    def _shape(self, n_bits):
        """(data octets, check symbols) of each row"""
        octets = -(-n_bits//8)
        rows = [min(self.data_octets, octets - a) for a in range(0, octets, self.data_octets)]
        return [(d, next(p for most, p in self.parity if d <= most)) for d in rows]

    @staticmethod
    def _symbols(octets):
        return np.unpackbits(np.asarray(octets, np.uint8)).astype(bool)

    def wrap(self, bits):
        """A burst's bits: the header, then `bits` over their codewords"""
        n = len(bits)
        if not 0 < n < 1 << self.width:
            raise ValueError(_s.a_burst_holds_1_to_bits(width=(1 << self.width) - 1, n=n))
        head = np.zeros(self.head_k, bool)
        value = [(n >> i) & 1 for i in range(self.width)]
        head[self.first:self.first + self.width] = value if self.length_order == "lsb" else value[::-1]
        shape = self._shape(n)
        octets = np.packbits(np.asarray(bits, np.uint8), bitorder="little")
        data, check = [], []
        for i, (d, p) in enumerate(shape):
            row = octets[i*self.data_octets:i*self.data_octets + d]
            data.append(row)
            if p:
                word = np.packbits(np.asarray(self._rs(d, p).encode(self._symbols(row)), np.uint8))
                check.append(word[d:])
            else:
                check.append(np.zeros(0, np.uint8))
        sent = [data[r][c] for r, c in _columns([d for d, _ in shape])]
        sent += [check[r][c] for r, c in _columns([p for _, p in shape])]
        body = np.unpackbits(np.asarray(sent, np.uint8), bitorder="little").astype(bool)
        return np.concatenate((np.asarray(self.head_encoder.encode(head), bool), body))

    def unwrap(self, bits):
        """The frames' bits of the burst that starts `bits`: None while it is not whole, empty where it does not decode"""
        if len(bits) < self.head_n:
            return None
        head = np.asarray(self.head_decoder.decode(np.asarray(bits[:self.head_n], bool)), np.int64)
        value = head[self.first:self.first + self.width]
        if self.length_order != "lsb":
            value = value[::-1]
        n = int((value << np.arange(self.width)).sum())
        if not n:
            return np.zeros(0, bool)
        shape = self._shape(n)
        d_total, p_total = sum(d for d, _ in shape), sum(p for _, p in shape)
        end = self.head_n + 8*(d_total + p_total)
        if len(bits) < end:
            return None
        sent = np.packbits(np.asarray(bits[self.head_n:end], np.uint8), bitorder="little")
        data = [np.zeros(d, np.uint8) for d, _ in shape]
        check = [np.zeros(p, np.uint8) for _, p in shape]
        for x, (r, c) in zip(sent[:d_total], _columns([d for d, _ in shape])):
            data[r][c] = x
        for x, (r, c) in zip(sent[d_total:], _columns([p for _, p in shape])):
            check[r][c] = x
        out = []
        for row, par, (d, p) in zip(data, check, shape):
            if p:
                code = self._rs(d, p)
                got, errors = code.decode(self._symbols(np.concatenate((row, par))), status=True)
                if np.any(np.asarray(errors) < 0):
                    return np.zeros(0, bool)
                row = np.packbits(np.asarray(got, np.uint8))[:d]
            out.append(row)
        return np.unpackbits(np.concatenate(out), bitorder="little")[:n].astype(bool)

    def encode(self, frames, idle=None, lead=0, state=None):
        return self.wrap(super().encode(frames, idle=idle, lead=lead))

    def frames_at(self, bits):
        inner = self.unwrap(bits)
        if inner is None or not len(inner):
            return [], 0
        frames, aborts = hdlc.frames_at(self, inner)
        return [(self.head_n + s, p, ok, fcs) for s, p, ok, fcs in frames], aborts

    def consumed(self, bits):
        return 0 if self.unwrap(bits) is None else len(bits) # (what follows a burst is its ramp down)
