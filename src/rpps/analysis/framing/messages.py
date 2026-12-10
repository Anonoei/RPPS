"""A set of frames as messages: the types among them, each type's fields, the check they carry, and a table of what
changes from one to the next

    m = rp.analysis.framing.messages.read(frames)     # frames: bit rows as sent, aligned at their start
    print(m)                                          # types, fields, the CRC or checksum, the frames in hex
    m.types[0].frames, m.types[0].fields, m.crc, m.checksum

Types are told apart by length first, then within a length by a type field: a nibble or byte near the start with a few
values, each seen several times, that says more about the other bits than its own description costs (the drop in their
entropy against a BIC penalty). A remote's button codes or a protocol's acknowledge and data frames come out as types.
Fields are `framing.fields.map`'s, one map a type; the check is searched over all frames, types sharing one as
protocols do: `framing.crc.search` and `framing.checksum.search`, the one with the stronger evidence kept.

In the table a "." is a hex digit the same as in the frame above, so counters and values that change stand out.
"""
import numpy as np

from .. import settings
from . import checksum as _checksum, crc as _crc, fields as _fields
from .crc import _frames

class MessageType:
    """One kind of message: length [bits]; key: (first bit, width, value) of its type field, or None; frames: the
    indices of its frames in what `read` was given; fields: its FieldMap, or None (too few frames)"""
    __slots__ = ("length", "key", "frames", "fields")

    def __init__(self, length, key, frames, fields):
        self.length, self.key, self.frames, self.fields = length, key, frames, fields

    def __str__(self):
        key = "" if self.key is None else f", bits {self.key[0]}..{self.key[0] + self.key[1] - 1} = {self.key[2]:#x}"
        return f"{len(self.frames)} frames of {self.length} bits{key}"

    __repr__ = __str__

class Messages:
    """`read`: types (the most frames first), rows (every frame's bits), crc (framing.crc.CRCFit or None), checksum
    (framing.checksum.ChecksumFit or None)"""
    __slots__ = ("types", "rows", "crc", "checksum")

    def __init__(self, types, rows, crc=None, checksum=None):
        self.types, self.rows, self.crc, self.checksum = types, rows, crc, checksum

    def table(self, t, most=16):
        """The frames of type t in hex, a "." where a digit is as in the frame above"""
        out, last = [], None
        for i in t.frames[:most]:
            h = _hex(self.rows[i])
            shown = h if last is None or len(last) != len(h) else "".join("." if a == b else b for a, b in zip(last, h))
            fit = self.crc or self.checksum
            bad = "" if fit is None or fit.check(self.rows[i]) else "   (check fails)"
            out.append(f"{i:5d}  {shown}{bad}")
            last = h
        if len(t.frames) > most:
            out.append(f"       ... {len(t.frames) - most} more")
        return "\n".join(out)

    def __str__(self):
        fit = self.crc or self.checksum
        out = [f"{len(self.rows)} frames, {len(self.types)} types; check: {fit if fit is not None else 'none found'}"]
        for k, t in enumerate(self.types):
            out.append(f"type {k}: {t}")
            if t.fields is not None:
                out += [f"  {f}" for f in t.fields.fields]
            out.append(self.table(t))
        return "\n".join(out)

    __repr__ = __str__

def _hex(bits):
    """Bits, MSB first, as hex digits (a last part digit padded with zeros)"""
    b = np.concatenate((bits, np.zeros(-len(bits) % 4, bool))).reshape(-1, 4)
    return "".join("0123456789abcdef"[v] for v in b @ (8, 4, 2, 1))

def _entropy(F):
    """The bits it takes to say the columns of F, each on its own"""
    p = F.mean(axis=0)
    q = 1 - p
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nan_to_num(p*np.log2(p)) - np.nan_to_num(q*np.log2(q))
    return float(len(F)*h.sum())

def _type_field(F):
    """(first bit, width, values of each row) of the field that splits the frames F (rows x bits) best, or None"""
    N, L = F.shape
    S = settings.messages
    if N < 2*S.MIN_FRAMES:
        return None
    best = None
    for width in (4, 8):
        for a in range(0, min(S.HEAD, L) - width + 1, 4):
            v = F[:, a:a + width] @ (1 << np.arange(width - 1, -1, -1))
            values, counts = np.unique(v, return_counts=True)
            if not 2 <= len(values) <= S.MOST_VALUES or counts.min() < 3:
                continue
            rest = np.delete(F, np.s_[a:a + width], axis=1)
            varying = int((rest.min(axis=0) != rest.max(axis=0)).sum())
            gain = _entropy(rest) - sum(_entropy(rest[v == x]) for x in values)
            gain -= 0.5*(len(values) - 1)*varying*np.log2(N)
            if gain > 0 and (best is None or gain > best[0]):
                best = (gain, a, width, v)
    return None if best is None else best[1:]

def read(frames, groups=None, checks=True):
    """Messages of the frames (bit arrays as sent; bytes are unpacked MSB first). groups: a label a frame (a terminal),
    for each type's counters and ids; checks: search for a CRC or checksum"""
    rows = _frames(frames)
    types = []
    lengths = np.array([len(r) for r in rows])
    for L in np.unique(lengths):
        idx = np.flatnonzero(lengths == L)
        F = np.array([rows[i] for i in idx], dtype=np.int64).reshape(len(idx), L)
        split = _type_field(F)
        if split is None:
            parts = [(None, idx)]
        else:
            a, width, v = split
            parts = [((a, width, int(x)), idx[v == x]) for x in np.unique(v)]
        for key, members in parts:
            fm = None
            if len(members) >= settings.messages.MIN_FRAMES:
                g = None if groups is None else np.asarray(groups)[members]
                fm = _fields.map([rows[i] for i in members], groups=g)
            types.append(MessageType(int(L), key, [int(i) for i in members], fm))
    types.sort(key=lambda t: (-len(t.frames), t.length, t.key or ()))
    crc = checksum = None
    if checks and len(rows) >= 4:
        crc, checksum = _crc.search(rows), _checksum.search(rows)
        if crc is not None and checksum is not None:
            # A sum's low bits can pass a short CRC: the one more frames pass, then the less likely by chance
            if (checksum.hits, -checksum.log10_chance) > (crc.hits, -crc.log10_chance):
                crc = None
            else:
                checksum = None
    return Messages(types, rows, crc, checksum)
