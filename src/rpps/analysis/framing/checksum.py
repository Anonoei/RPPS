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

A value written as hex digits (NMEA 0183's *47) is tried as well, the digits last or before a line end.

CRCs are `rpps.analysis.framing.crc`'s. Limits: frames must be error free; an LFSR digest is 8 bits shifting right
(rtl_433's lfsr_digest8) and needs frames of one length.
"""
from typing import Any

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
    value); constant (what the relation gives); poly, key (an LFSR digest's); hits of frames; log10_chance; digits
    ("hex" when the field is sent as ASCII hex digits, `width` the value's bits; else None)"""
    __slots__ = ("algorithm", "width", "start", "tail", "order", "relation", "constant", "poly", "key", "hits",
                 "frames", "log10_chance", "digits")
    algorithm: Any; width: Any; start: Any; tail: Any; order: Any; relation: Any; constant: Any; poly: Any; key: Any
    hits: Any; frames: Any; log10_chance: Any; digits: Any

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))

    def check(self, frame):
        """True when the frame (bits as sent) carries this checksum at this place"""
        b = _frames([frame])[0]
        if self.digits:
            b = _as_value(b, self.tail, self.width//4)
            if b is None:
                return False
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
        if self.digits:
            base["digits"] = self.digits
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
        extra += " as hex digits" if self.digits else ""
        return (f"{self.algorithm}{extra} from bit {self.start}{' (units LSB first)' if self.order == 'lsb' else ''}{const}: "
                f"field ends {self.tail} bits before the frame's end; {self.hits}/{self.frames} frames pass, "
                f"chance 1e{self.log10_chance:.0f}")

    __repr__ = __str__

def _as_value(bits, tail, chars):
    """The frame with the `chars` hex digits before its last `tail` bits replaced by the value they write, or None"""
    E = len(bits) - tail
    if E < 8*chars:
        return None
    text = np.packbits(bits[E - 8*chars:E]).tobytes()
    if not all(c in b"0123456789ABCDEFabcdef" for c in text):
        return None
    value = int(text, 16)
    field = (value >> np.arange(4*chars - 1, -1, -1)) & 1
    return np.concatenate((bits[:E - 8*chars], field.astype(bits.dtype), bits[E:]))

def _digits(frames):
    """(the fit of a checksum written as hex digits, hypotheses tried), or None"""
    for tail in (0, 8, 16): # (nothing after it, one line-end character, two)
        for chars in (2, 4):
            turned = [_as_value(f, tail, chars) for f in frames]
            if any(f is None for f in turned):
                continue
            S = _Search([f[:len(f) - tail] for f in turned])
            _sums(S)
            best = S.best
            if best is not None and best.tail == 0 and best.width == 4*chars and best.order == "msb" and best.hits == best.frames:
                object.__setattr__(best, "tail", tail)
                object.__setattr__(best, "digits", "hex")
                _once(best, frames)
                return best, S.tried
    return None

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

# The plain sums: the mask of the total
_SUM_MASK = {"sum8": 0xFF, "nibblesum8": 0xFF, "nibblesum4": 0xF, "sum16": 0xFFFF}

def _value(algorithm, u):
    """The checksum of each row of units"""
    if algorithm in _SUM_MASK:
        return u.sum(axis=1) & _SUM_MASK[algorithm]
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

def _table(frames, tail, width, unit, phase, order):
    """The frames whose field starts `phase` bits past a whole number of units: (their units from bit `phase` to the
    field, left aligned and zero after: (rows, units); how many each holds; their fields)"""
    rows = [f for f in frames if (len(f) - tail - width - phase) % unit == 0]
    n = np.array([(len(f) - tail - width - phase)//unit for f in rows], dtype=np.int64)
    U = np.zeros((len(rows), int(n.max(initial=0))), np.int64)
    for i, f in enumerate(rows):
        U[i, :n[i]] = _units(f[None, phase:phase + n[i]*unit], unit, order)[0]
    if not rows:
        return U, n, n
    fields = np.array([f[len(f) - tail - width:len(f) - tail] for f in rows])
    return U, n, _field(fields, order)

def _after(U, op=np.add):
    """Each row's `op` over its units from every unit to its end"""
    return op.accumulate(U[:, ::-1], axis=1)[:, ::-1]

def _values(algorithm, U, n):
    """`_value` of each row of a `_table` from every unit on: (rows, starts)"""
    if algorithm == "xor8":
        return _after(U, np.bitwise_xor)
    total = _after(U)
    if algorithm in _SUM_MASK:
        return total & _SUM_MASK[algorithm]
    j = np.arange(U.shape[1])
    if algorithm.startswith("fletcher16"):
        m = 256 if algorithm.endswith("256") else 255
        return (((n[:, None]*total - _after(U*j)) % m) << 8) | (total % m)
    even = _after(U*(1 - j % 2)) # internet16: the high bytes are the units an even number after the start
    high = np.where(j % 2 == 0, even, total - even)
    s = 256*high + (total - high)
    return ~np.where(s > 0, (s - 1) % 0xFFFF + 1, 0) & 0xFFFF

def _sums(S):
    shortest = min(len(f) for f in S.F)
    for tail in range(settings.checksum.TAILS):
        tables = {} # (units laid out once for the algorithms that share them)
        for name, width, unit, relations in _SUMS:
            last = shortest - tail - width - 2*unit # the latest start
            found = {} # {(start, order, relation): K}, for the starts at which enough frames agree to be looked at
            for phase in range(min(unit, last + 1)):
                for o, order in enumerate(("msb", "lsb")):
                    key = (width, unit, phase, order)
                    if key not in tables:
                        tables[key] = _table(S.F, tail, width, unit, phase, order)
                    U, n, field = tables[key]
                    rows = len(n)
                    if rows < 3:
                        continue
                    value = _values(name, U, n)[:, :(last - phase)//unit + 1]
                    for r, relation in enumerate(relations):
                        K = _relate(field[:, None], value, relation, width)
                        mid = np.sort(K, axis=0)
                        # (a value half the frames or more share is a middle one of them sorted)
                        hits = np.maximum((K == mid[rows//2]).sum(axis=0), (K == mid[(rows - 1)//2]).sum(axis=0))
                        good = hits >= max(3, (rows + 1)//2)
                        S.tried += int(np.count_nonzero(~good))
                        for k in np.flatnonzero(good):
                            found[(phase + int(k)*unit, o, r)] = K[:, k]
            for start, o, r in sorted(found):
                S.consider(found[start, o, r], algorithm=name, width=width, start=start, tail=tail,
                           order=("msb", "lsb")[o], relation=relations[r])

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

def _once(fit, frames):
    """`fit`'s chance with each different covered stretch counted once: a frame sent again, whatever trails it, is no new
    evidence"""
    seen, passing = set(), set()
    for f in frames:
        end = len(f) - fit.tail
        if end - fit.width <= fit.start:
            continue
        span = (end - fit.start, np.packbits(f[fit.start:end]).tobytes())
        seen.add(span)
        if fit.check(f):
            passing.add(span)
    lc = _log10_binom_tail(len(seen) - 1, len(passing) - 1, fit.width) if len(passing) > 1 else 0.0
    object.__setattr__(fit, "log10_chance", float(lc))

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
    written = _digits(kept) if S.best is None or S.best.hits < S.best.frames else None
    if written is not None:
        S.best, S.tried = written[0], S.tried + written[1]
    else:
        if digests and (S.best is None or S.best.hits < S.best.frames):
            _digests(S)
        if S.best is not None:
            _once(S.best, kept)
    if S.best is None or S.best.log10_chance > np.log10(false_alarm) - np.log10(max(S.tried, 1)):
        return None
    return S.best
