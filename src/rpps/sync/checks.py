"""Checks that find block boundaries on bits: what `Align` matches when no marker value is fixed (rpps.sync.align)

A check says, for every bit offset, how well a block starting there fits. A definition (a dict, a profile's
`"check"`) is one of

    {"word": "0x8B", "bits": 8}                 these bits ("order": "msb"), up to "errors" wrong
    {"weight": 4, "bits": 7}                    a constant-weight character: exactly `weight` ones
    {"same": [35], "bits": 7}                   the unit repeats at these offsets (a copy sent again later)
    {"crc": "crc16_fire", "over": [16, 88],     a CRC (config/crc) over bits [start, end) of the unit matches the field
     "field": 0}                                at bit "field" (default: right after them, at `end`), as the CRC is sent
                                                (a superframe found by the check word of its header: a Fire code). A unit
                                                whose covered bits and field are all zeros fails: a CRC from zero passes
                                                them, and they mark nothing
    {"code": "rds"}                             a check word of a config/fec/words code (rpps.code.words): its parity
                                                holds; a code with a cycle of offset words says which block it is, so
                                                the cycle's phase is found too
    {"block": "concat/gps_l1c_frame"}            a codeword of a block code (config/fec/block): its decoder, given the bits as they are,
                                                converges on a word, with at most "errors" (0) of the bits changed (a frame
                                                found by the code that spans it: GPS L1C's TOI, LDPC subframes and their interleaver)
    {"all": [check, ...]}                       every part: their scores multiplied (a part that fails, 0)
    {"any": [check, ...]}                       the best part
    {"majority": [0, 49, 98], "check": check}   the check of the bit-by-bit majority of the copies at these offsets
                                                (an odd number: a word sent three times over)

`word`, `weight`, `same`, `crc`, `block` and `code` take "at": [offsets] from the block's start (default [0]); the score is the
fraction of them that fit. Offsets are in bits, and may reach past the period: `Align` waits for those bits.

`build(spec)` gives the Check, whose `score(bits, ks)` is [cycle position, offset] -> 0..1.
"""
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import _strings
from ..errors import ConfigError

_s = _strings.of(__name__)

class Check:
    """positions: the length of its cycle (1: any block is alike); reach: bits from a block's start it reads; history:
    bits before the start it reads"""
    positions, reach, history = 1, 0, 0

    def score(self, bits, ks):
        """bits: bool, `history` bits of what came before the first block included at the front; ks: block starts, counted
        after them, each with `reach` bits following. Returns floats [positions, len(ks)]"""
        raise NotImplementedError()

def _take(b, starts, n):
    """[len(starts), n] bits from each start"""
    return b[np.asarray(starts, np.int64)[:, None] + np.arange(n)]

class _Unit(Check):
    """A check of `bits` bits at each of `at`, scored by the fraction of them that fit"""
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    def __init__(self, bits, at, extra=0):
        self.bits, self.at = int(bits), np.asarray([0] if at is None else at, np.int64)
        if self.bits < 1 or not len(self.at) or self.at.min() < 0:
            raise ConfigError(_s.a_check_s_bits_are_positive())
        self.reach = int(self.at.max()) + self.bits + extra

    def score(self, bits, ks):
        starts = self.history + (np.asarray(ks, np.int64)[:, None] + self.at[None, :]).reshape(-1)
        ok = self.fits(bits, starts).reshape(len(ks), len(self.at))
        return ok.mean(axis=1)[None, :]

class WordCheck(_Unit):
    def __init__(self, word, bits, order="msb", errors=0, at=None):
        super().__init__(bits, at)
        from ..sequence.word import word_bits
        self.word = np.asarray(word_bits(word, bits, order), bool)
        self.errors = int(errors)

    def fits(self, b, starts):
        return np.count_nonzero(_take(b, starts, self.bits) != self.word, axis=1) <= self.errors

class WeightCheck(_Unit):
    def __init__(self, weight, bits, at=None):
        super().__init__(bits, at)
        self.weight = int(weight)

    def fits(self, b, starts):
        return np.count_nonzero(_take(b, starts, self.bits), axis=1) == self.weight

class SameCheck(_Unit):
    def __init__(self, same, bits, at=None):
        self.same = [int(s) for s in np.atleast_1d(same)]
        if not self.same or min(self.same) < 1:
            raise ConfigError(_s.same_is_the_offsets_1_or())
        super().__init__(bits, at, max(self.same))

    def fits(self, b, starts):
        u = _take(b, starts, self.bits)
        ok = np.ones(len(starts), bool)
        for s in self.same:
            ok &= (u == _take(b, starts + s, self.bits)).all(axis=1)
        return ok

class CrcCheck(_Unit):
    def __init__(self, crc, over, field=None, at=None):
        from ..link.serial import load
        self.crc = load(f"crc/{crc}").encoder
        first, end = (int(v) for v in over)
        field = end if field is None else int(field)
        if not 0 <= first < end or field < 0:
            raise ConfigError(_s.a_crc_check_s_over_is())
        self.first, self.end, self.field = first, end, field
        super().__init__(max(end, field + self.crc.width), at)

    def fits(self, b, starts):
        c, n = self.crc, len(starts)
        starts = np.asarray(starts, np.int64)
        width, mask, poly = c.width, np.uint64(c.mask), np.uint64(c.poly)
        reg = np.full(n, c.init, np.uint64)
        top, one = np.uint64(width - 1), np.uint64(1)
        any_ = np.zeros(n, bool)
        for k in range(self.first, self.end + c.pad): # (one bit of every unit at a time)
            bit = b[starts + k] if k < self.end else np.zeros(n, bool)
            any_ |= bit
            fb = ((reg >> top) ^ bit.astype(np.uint64)) & one
            reg = ((reg << one) & mask) ^ (poly*fb)
        field = _take(b, starts + self.field, width)
        shifts = np.arange(width) if c.refout else np.arange(width - 1, -1, -1)
        got = (field.astype(np.uint64) << shifts.astype(np.uint64)).sum(axis=1, dtype=np.uint64)
        if c.refout:
            rev = np.zeros(n, np.uint64)
            for i in range(width):
                rev |= ((reg >> np.uint64(i)) & one) << np.uint64(width - 1 - i)
            reg = rev
        return (got == ((reg ^ np.uint64(c.xorout)) & mask)) & (any_ | field.any(axis=1))

class BlockCheck(_Unit):
    def __init__(self, block, errors=0, at=None):
        from ..code.serial import load
        name = block if "/" in str(block) and str(block).startswith("block/") else f"block/{block}"
        self.code = load(name).decoder
        e = load(name).encoder
        self.errors = int(errors)
        super().__init__(e.den*e.unit, at)

    def fits(self, b, starts):
        words = _take(b, starts, self.bits)
        llr = np.where(words, -1.0, 1.0).reshape(-1)
        _, status = self.code.decode(llr, status=True)
        return (status >= 0) & (status <= self.errors)

class CodeCheck(Check):
    def __init__(self, code, at=None):
        from ..code.words import load_words
        self.code = load_words(code) if isinstance(code, str) else code
        c = self.code
        self.at = np.asarray([0] if at is None else at, np.int64)
        if not len(self.at) or self.at.min() < 0 or np.any(self.at % c.n):
            raise ConfigError(_s.a_code_check_s_offsets_at(c_n=c.n))
        self.positions, self.history = c.cycle, c.history
        self.reach = int(self.at.max()) + c.n

    def score(self, bits, ks):
        c = self.code
        ks = np.asarray(ks, np.int64)
        starts = (ks[:, None] + self.at[None, :]).reshape(-1)
        syn = c.syndromes(bits, self.history + starts).reshape(len(ks), len(self.at))
        out = np.zeros((self.positions, len(ks)))
        for p in range(self.positions):
            for j, a in enumerate(self.at):
                out[p] += np.isin(syn[:, j], c.offsets[(p + a//c.n) % c.cycle])
        return out/len(self.at)

class _Parts(Check):
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    def __init__(self, parts):
        if not parts:
            raise ConfigError(_s.a_check_of_parts_needs_at())
        self.parts = parts
        many = {p.positions for p in parts} - {1}
        if len(many) > 1:
            raise ConfigError(_s.the_parts_of_a_check_have(sorted_many=sorted(many)))
        self.positions = many.pop() if many else 1
        self.history = max(p.history for p in parts)
        self.reach = max(p.reach for p in parts)

    def score(self, bits, ks):
        out = [np.broadcast_to(p.score(bits[self.history - p.history:], ks), (self.positions, len(ks))) for p in self.parts]
        return self.combine(np.stack(out))

class AllChecks(_Parts):
    combine = staticmethod(lambda s: s.prod(axis=0))

class AnyCheck(_Parts):
    combine = staticmethod(lambda s: s.max(axis=0))

class MajorityCheck(Check):
    def __init__(self, copies, inner):
        self.copies = np.asarray(copies, np.int64)
        if len(self.copies) % 2 == 0 or self.copies.min() < 0:
            raise ConfigError(_s.majority_is_an_odd_number_of())
        self.inner = inner
        self.positions, self.history = inner.positions, inner.history
        self.reach = inner.reach + int(self.copies.max())

    def score(self, bits, ks):
        n = len(bits) - int(self.copies.max())
        if n <= 0:
            return np.zeros((self.positions, len(ks)))
        votes = np.zeros(n, np.int64)
        for off in self.copies:
            votes += bits[off:off + n]
        return self.inner.score(votes > len(self.copies)//2, ks)

_KEYS = {"word": ("word", "bits", "order", "errors", "at"), "weight": ("weight", "bits", "at"), "same": ("same", "bits", "at"),
         "crc": ("crc", "over", "field", "at"),
         "block": ("block", "errors", "at"),
         "code": ("code", "at"), "all": ("all",), "any": ("any",), "majority": ("majority", "check")}

def build(spec):
    """The Check a definition describes (see module); a Check passes through"""
    if isinstance(spec, Check):
        return spec
    kinds = [k for k in _KEYS if isinstance(spec, dict) and k in spec]
    if "majority" in kinds:
        kinds = ["majority"]
    if len(kinds) != 1:
        raise ConfigError(_s.a_check_names_one_of_not(sorted_keys=sorted(_KEYS), spec=spec))
    kind = kinds[0]
    args = {k: spec[k] for k in _KEYS[kind] if k in spec} # (each key read: a profile reports those nothing took)
    bad = set(dict.keys(spec)) - set(_KEYS[kind]) - {"comment"}
    if bad:
        raise ConfigError(_s.unknown_keys(where=f"check {kind}", bad=sorted(bad), known=list(_KEYS[kind])))
    try:
        if kind == "word":
            return WordCheck(**args)
        if kind == "weight":
            return WeightCheck(**args)
        if kind == "same":
            return SameCheck(**args)
        if kind == "crc":
            return CrcCheck(**args)
        if kind == "block":
            return BlockCheck(**args)
        if kind == "code":
            return CodeCheck(**args)
        if kind == "majority":
            return MajorityCheck(args["majority"], build(args["check"]))
        return (AllChecks if kind == "all" else AnyCheck)([build(s) for s in args[kind]])
    except (TypeError, KeyError, ValueError, FileNotFoundError) as e:
        raise ConfigError(_s.check(kind=kind, e=e)) from None
