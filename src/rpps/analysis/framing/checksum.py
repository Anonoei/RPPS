"""Which checksum frames carry, where it is not a CRC: sums, XOR, nibble sums, Fletcher, Internet, LFSR digests

    fit = rp.analysis.framing.checksum.search(frames)   # frames: bit arrays as sent, aligned at their start
    print(fit)        # "sum8 from bit 8, field the last 8 bits, 40/40 frames pass, chance 1e-91"
    fit.check(frame)  # True when a frame passes
    fit.guess         # a Guess for config/crc, where a definition can say it (else None)

The field is the last `width` bits before a tail of a few bits (a stop pulse). The message is whole bytes (or
nibbles) from a start bit up to the field. Each algorithm, start, bit order and tail is tried, and what separates the
field from the computed value must be the same in every frame: their XOR (xor, digests, Fletcher, Internet) or their
difference or sum (sums: a seed, or the two's complement). The most frames agreeing wins; chance is what that many
random fields would agree on, over everything tried. Frames that repeat say nothing and are dropped first.

CRCs are `rpps.analysis.framing.crc`'s. Limits: frames must be error free; an LFSR digest is 8 bits shifting right
(rtl_433's lfsr_digest8) and needs frames of one length.
"""
import numpy as np

from ...link.checksum import lfsr_keys
from .. import settings
from ..result import Guess
from .crc import _frames, _log10_binom_tail

# (name, field width, message unit [bits], how the field and the value differ: "xor", "minus" or "plus")
_SUMS = (("sum8", 8, 8, ("minus", "plus")), ("xor8", 8, 8, ("xor",)), ("nibblesum4", 4, 4, ("minus", "plus")),
         ("nibblesum8", 8, 4, ("minus", "plus")), ("sum16", 16, 8, ("minus", "plus")), ("fletcher16", 16, 8, ("xor",)),
         ("fletcher16_256", 16, 8, ("xor",)), ("internet16", 16, 8, ("xor",)))

class ChecksumFit:
    """What `search` found. algorithm; width; start (the first covered bit); tail (bits after the field); order ("msb"
    or "lsb": how the message's units and the field are sent); relation ("xor", "minus": field - value, "plus": field +
    value); constant (what the relation gives); poly, key (an LFSR digest's); hits of frames; log10_chance"""
    __slots__ = ("algorithm", "width", "start", "tail", "order", "relation", "constant", "poly", "key", "hits",
                 "frames", "log10_chance")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))

    def check(self, frame):
        """True when the frame (bits as sent) carries this checksum at this place"""
        b = _frames([frame])[0]
        E = len(b) - self.tail
        msg, field = b[self.start:E - self.width], b[E - self.width:E]
        if len(field) < self.width or not len(msg):
            return False
        if self.algorithm == "lfsr":
            keys = lfsr_keys(self.poly, self.key, 8, len(msg))
            value = int(np.bitwise_xor.reduce(keys[msg])) if msg.any() else 0
        else:
            unit = next(u for n, _, u, _ in _SUMS if n == self.algorithm)
            if len(msg) % unit:
                return False
            value = _value(self.algorithm, _units(msg[None], unit, self.order))[0]
        got = _field(field[None], self.order)[0]
        return bool(_relate(got, int(value), self.relation, self.width) == self.constant)

    @property
    def definition(self):
        """The config/crc definition that says it, or None (a sum with a seed has no key there)"""
        base = {"base": "crc", "type": "checksum", "width": self.width}
        if self.order == "lsb":
            base["refin"] = True
        a, c = self.algorithm, self.constant
        if a == "lfsr":
            return {**base, "algorithm": "lfsr", "poly": hex(self.poly), "key": hex(self.key), "xorout": hex(c)}
        if a == "xor8":
            return {**base, "algorithm": "xor", "xorout": hex(c)}
        if a == "sum8" and c == 0:
            return {**base, "algorithm": "sum", "negate": self.relation == "plus"}
        if a in ("fletcher16", "fletcher16_256"):
            return {**base, "algorithm": "fletcher", "xorout": hex(c), **({"modulus": 256} if a.endswith("256") else {})}
        if a == "internet16":
            return {**base, "algorithm": "internet", "xorout": hex(c)}
        return None

    @property
    def guess(self):
        d = self.definition
        return None if d is None else Guess("checksum", d, {"start": self.start, "tail": self.tail, "hits": self.hits,
                                                            "frames": self.frames,
                                                            "log10_chance": round(self.log10_chance, 1)})

    def __str__(self):
        extra = f" poly {self.poly:#x} key {self.key:#x}" if self.algorithm == "lfsr" else ""
        sign = {"xor": "field ^ value", "minus": "field - value", "plus": "field + value"}[self.relation]
        const = f", {sign} = {self.constant:#x}" if self.constant else (", sent negated" if self.relation == "plus" else "")
        return (f"{self.algorithm}{extra} from bit {self.start}{' (units LSB first)' if self.order == 'lsb' else ''}{const}: "
                f"field ends {self.tail} bits before the frame's end; {self.hits}/{self.frames} frames pass, "
                f"chance 1e{self.log10_chance:.0f}")

    __repr__ = __str__

def _units(rows, unit, order):
    """Bit rows (a multiple of `unit` wide) as their units' values: (rows, units) int64"""
    u = rows.reshape(len(rows), -1, unit).astype(np.int64)
    at = np.arange(unit - 1, -1, -1) if order == "msb" else np.arange(unit)
    return (u << at).sum(axis=2)

def _field(rows, order):
    """Each row (a field) as an int: most significant bit first, or with "lsb" its bytes each least significant first"""
    w = rows.shape[1]
    if order == "msb":
        at = np.arange(w - 1, -1, -1)
    elif w <= 8:
        at = np.arange(w)
    else: # bytes least significant bit first, the bytes in order
        at = np.concatenate([np.arange(8) + w - 8*(i + 1) for i in range(w//8)])
    return (rows.astype(np.int64) << at).sum(axis=1)

def _value(algorithm, u):
    """The checksum of each row of units"""
    if algorithm in ("sum8", "nibblesum8"):
        return u.sum(axis=1) & 0xFF
    if algorithm == "nibblesum4":
        return u.sum(axis=1) & 0xF
    if algorithm == "sum16":
        return u.sum(axis=1) & 0xFFFF
    if algorithm == "xor8":
        return np.bitwise_xor.reduce(u, axis=1)
    if algorithm.startswith("fletcher16"):
        m = 256 if algorithm.endswith("256") else 255
        n = u.shape[1]
        s1 = u.sum(axis=1) % m
        s2 = (u*np.arange(n, 0, -1)).sum(axis=1) % m
        return (s2 << 8) | s1
    if u.shape[1] % 2: # internet16
        u = np.concatenate((u, np.zeros((len(u), 1), np.int64)), axis=1)
    s = (u[:, 0::2]*256 + u[:, 1::2]).sum(axis=1)
    while (s >> 16).any():
        s = (s & 0xFFFF) + (s >> 16)
    return ~s & 0xFFFF

def _relate(field, value, relation, width):
    if relation == "xor":
        return field ^ value
    return (field - value if relation == "minus" else field + value) % (1 << width)

class _Search:
    def __init__(self, F):
        self.F = F
        self.best, self.rank, self.tried = None, None, 0

    def consider(self, K, **kw):
        """K: what relates field and value in each frame, for one thing tried"""
        self.tried += 1
        values, counts = np.unique(K, return_counts=True)
        i = int(np.argmax(counts))
        hits = int(counts[i])
        if hits < 3 or 2*hits < len(K):
            return
        lc = _log10_binom_tail(len(K) - 1, hits - 1, kw["width"])
        # The most evidence, then a plain constant, then the latest start (constant bytes ahead move only the constant)
        rank = (-round(lc, 6), values[i] == 0, kw["start"], -kw["tail"], kw["order"] == "msb")
        if self.rank is None or rank > self.rank:
            self.rank = rank
            self.best = ChecksumFit(constant=int(values[i]), hits=hits, frames=len(K), log10_chance=float(lc), **kw)

def _sums(S):
    lengths = sorted({len(f) for f in S.F})
    for tail in range(settings.checksum.TAILS):
        for name, width, unit, relations in _SUMS:
            for start in range(0, max(0, lengths[0] - tail - width - 2*unit + 1)):
                groups = [np.array([f for f in S.F if len(f) == L]) for L in lengths
                          if (L - tail - width - start) % unit == 0]
                if sum(len(g) for g in groups) < 3:
                    continue
                for order in ("msb", "lsb"):
                    value = np.concatenate([_value(name, _units(g[:, start:g.shape[1] - tail - width], unit, order))
                                            for g in groups])
                    field = np.concatenate([_field(g[:, g.shape[1] - tail - width:g.shape[1] - tail], order)
                                            for g in groups])
                    for relation in relations:
                        S.consider(_relate(field, value, relation, width), algorithm=name, width=width,
                                   start=start, tail=tail, order=order, relation=relation)

def _digests(S, most=16, longest=256):
    """8-bit LFSR digests over the frames of the most common length: every generator and key at once"""
    lengths, counts = np.unique([len(f) for f in S.F], return_counts=True)
    L = int(lengths[np.argmax(counts)])
    B = np.array([f for f in S.F if len(f) == L])
    if len(B) < 4:
        return
    gens = np.repeat(np.arange(256, dtype=np.uint8), 256)
    for tail in range(2):
        E = L - tail - 8
        starts = [a for a in range(0, max(0, E - 7), 8)][:4]
        if not starts or E - starts[0] > longest:
            continue
        field = _field(B[:, E:E + 8], "msb").astype(np.uint8)
        key = np.tile(np.arange(256, dtype=np.uint8), 256)
        rows = B[:most, :E]
        acc = np.zeros((len(rows), len(gens)), np.uint8) # the digest from bit 0, with the key starting there
        at = {}
        for a in starts:
            at[a] = (np.zeros_like(acc), key.copy())
        for j in range(starts[0], E):
            for a, (acc, k) in at.items():
                if j >= a:
                    acc[rows[:, j]] ^= k
                    low = k & 1
                    k >>= 1
                    k ^= gens*low
        for a, (acc, _) in at.items():
            K = acc ^ field[:len(rows), None]
            first = np.flatnonzero((K[1] == K[0]) & (K[2] == K[0]))
            S.tried += len(gens) - len(first) # (each pair is a thing tried)
            for i in first:
                gen, k0 = int(i) >> 8, int(i) & 0xFF
                if gen:
                    keys = lfsr_keys(gen, k0, 8, E - a).astype(np.uint8)
                    every = np.bitwise_xor.reduce(B[:, a:E]*keys, axis=1) ^ field
                    S.consider(every, algorithm="lfsr", width=8, start=a, tail=tail, order="msb",
                               relation="xor", poly=gen, key=k0)

def search(frames, false_alarm=1e-3, digests=True):
    """The checksum the frames (bit arrays as sent; bytes are unpacked MSB first) carry, as a ChecksumFit, or None.
    digests: try LFSR digests too where no sum or XOR explains every frame"""
    F = _frames(frames)
    seen, kept = set(), []
    for f in F:
        if f.tobytes() not in seen:
            seen.add(f.tobytes())
            kept.append(f)
    if len(kept) < 4:
        return None
    S = _Search(kept)
    _sums(S)
    if digests and (S.best is None or S.best.hits < S.best.frames):
        _digests(S)
    if S.best is None or S.best.log10_chance > np.log10(false_alarm) - np.log10(max(S.tried, 1)):
        return None
    return S.best
