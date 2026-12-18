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
from . import checksum as _checksum
from . import crc as _crc
from . import fields as _fields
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

    def header(self, check):
        """The frames as a link header definition (config/header/link) that names their leading fields and verifies the
        check found, saved as `check` (a crc definition): a profile's {"link": "header", "length": n} step then gives
        each frame as a message with its fields and crc_ok. None when a header can't say it: no check, frames of several
        lengths, a check that doesn't end the frame, or a checksum no crc definition says"""
        fit = self.crc or self.checksum
        lengths = {len(r) for r in self.rows}
        if fit is None or fit.guess is None or len(lengths) != 1 or getattr(fit, "tail", 0):
            return None
        n = lengths.pop()
        fields, at = [], 0
        for e, f in zip(*_named(_fields.map(self.rows))):
            if f.start != at or f.kind in ("random", "varying") or at + f.width > n - fit.width:
                break
            fields.append(e)
            at += f.width
        start = getattr(fit, "start", 0)
        if start and start != at:
            fields, at = [{"name": "head", "bits": int(start)}], int(start)
        if not fields:
            at = min(8, n - fit.width)
            fields = [{"name": "head", "bits": at}]
        fcs = {"crc": check, "over": "payload"} if start else check
        return {"base": "header", "type": "link", "order": "msb", "framed": True, "length": n, "fields": fields,
                "payload": f"length - {at + fit.width}", "fcs": fcs}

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

def _named(fm):
    """(a FieldMap's fields as a header's entries, the fields)"""
    return (fm.guess.definition["fields"], fm.fields) if fm.fields else ((), ())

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

def common_word(frames):
    """The word frames that start anywhere (bursts as demodulated) all hold near their start: the longest run of bits
    that settings.messages.COMMON of them contain, of settings.messages.WORD or more, as an array of bits, or None. A
    preamble with the sync word after it: where each frame lines up"""
    S = settings.messages
    heads = [bytes(np.asarray(f, np.uint8)[:S.HEADS]) for f in frames]
    if len(heads) < S.MIN_FRAMES:
        return None
    need = int(np.ceil(S.COMMON*len(heads)))
    def shared(k):
        """A k-bit word enough of them hold, or None (the first few say which to ask for: one may be damaged)"""
        asked = set()
        for h in heads[:S.ASKED]:
            for a in range(len(h) - k + 1):
                if (w := h[a:a + k]) not in asked:
                    asked.add(w)
                    if sum(w in x for x in heads) >= need:
                        return w
        return None
    lo, hi, best = S.WORD, max(len(h) for h in heads), None
    while lo <= hi: # (a shared word's parts are shared: the longest by halving)
        k = (lo + hi)//2
        if w := shared(k):
            best, lo = w, k + 1
        else:
            hi = k - 1
    return None if best is None else np.frombuffer(best, np.uint8).copy()

def cut(bits):
    """Fixed-length frames in a bit stream, by the word they start with: a known one (framing.payload.sync_words), else
    whatever is constant at a period (`fixed_word`, held to the lengths framing.bits.frame_length sees, the strongest
    first: at a multiple of one a counter's bits look constant too), of settings.messages.WORD bits or more. -> (period,
    the word as hex text, its length in bits), or None. (`fixed_word` gives the longest constant stretch, which a
    payload's constant text can be)"""
    from . import payload
    from .bits import frame_length
    b = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if f := payload.sync_words(b):
        for name, word, k, _ in payload.known_words():
            if f.name.startswith(f"{name} ") and f.period and f.period > k:
                return int(f.period), f"{word:#0{(k + 3)//4 + 2}x}", int(k)
    for period in [*(n for n, _ in frame_length(b)), None]:
        f = payload.fixed_word(b) if period is None else payload.fixed_word(b, max_period=period)
        if f and settings.messages.WORD <= f.bits < f.period:
            return int(f.period), f.word, int(f.bits)
    return None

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

_NAMED = {"constant": "constant", "counter": "counter", "id": "id", "length": "length", "enum": "flags"} # a field's kind -> what to call it

def suggest(frames, groups=None):
    """The fields of frames of one length, as a person names them: ({"name", "start", "bits", "type"} in order, the
    check found or None). `fields.map` gives the kinds (a constant, counter, id, length or a few values), the rest is
    "data", and the CRC or checksum searched over the frames (the longest length among them, if they differ) is a
    "checksum" field, taking its bits from any field it lay over. The names are `<type>_<first bit>`; what
    `analysis.chain.Chain.label` takes"""
    rows = _frames(frames)
    lengths = np.array([len(r) for r in rows])
    L = int(np.bincount(lengths).argmax())
    rows = [r for r, n in zip(rows, lengths) if n == L]
    if groups is not None:
        groups = np.asarray(groups)[lengths == L]
    fm = _fields.map(rows, groups=groups)
    fit = _crc.search(rows) or _checksum.search(rows)
    owner = np.full(L, -1)
    for k, f in enumerate(fm.fields):
        owner[f.start:f.stop] = k
    if fit is not None:
        end = L - fit.tail
        owner[max(0, end - fit.width):end] = -2
    out, a = [], 0
    while a < L:
        b = a + 1
        while b < L and owner[b] == owner[a]:
            b += 1
        k = int(owner[a])
        kind = "checksum" if k == -2 else "data" if k == -1 else _NAMED.get(fm.fields[k].kind, "data")
        out.append({"name": f"{kind}_{a}", "start": a, "bits": b - a, "type": kind})
        a = b
    return out, None if fit is None else str(fit)

def check_at(frames, start, bits):
    """The CRC or checksum that the `bits` bits from bit `start` of frames carry, searched with the frames cut off after
    them (the field is then their end: the search has one place to look in, not all). -> (the fit, as a CRCFit or
    ChecksumFit, which covers from `fit.start`) or None where none of that width explains the frames"""
    rows = [r[:start + bits] for r in _frames(frames) if len(r) >= start + bits]
    if len(rows) < 4 or bits < 1:
        return None
    crc = _crc.search(rows, widths=[bits])
    if crc is not None and crc.tail == 0:
        return crc
    sums = _checksum.search(rows)
    return sums if sums is not None and sums.width == bits and sums.tail == 0 else None
