import functools

import numpy as np

from ... import _accel
from .. import settings
from .code_type import CodeType, register
from ...math import cyclic
from ...math.gf import GF
from ... import _strings
_s = _strings.of(__name__)

@register("bch")
class bchgf(CodeType):
    """Binary BCH code over GF(2^m), shortened to (n, k), as in DVB-S2 (m=16, or 14 for short frames)

    poly: field polynomial (0x1002D = 1+x^2+x^3+x^5+x^16). t: correctable bit errors. The generator is the product of
    the distinct minimal polynomials of alpha^1, alpha^3, ..., alpha^(2t-1), so n-k = m*t.
    encode/decode take whole codewords as bits. After a decode `errors` is the corrected bit count per word (-1: failed).
    """
    @classmethod
    def from_config(cls, log, obj):
        return cls(log, obj["n"], obj["k"], obj.get("m", 16), int(obj.get("poly", "0x1002D"), 0), obj["t"])

    def __init__(self, log, n, k, m=16, poly=0x1002D, t=12):
        super().__init__(log, None, k, n)
        self.m, self.t, self.poly = m, t, poly
        self.gf = GF(m, poly)
        self.size, self.exp, self.log = self.gf.size, self.gf.exp, self.gf.log
        self.gen = _generator(m, poly, t)
        if len(self.gen) - 1 != n - k:
            raise ValueError(_s.bch_generator_has_degree_but_n(len_gen=len(self.gen) - 1, n_k=n - k))

    def mul(self, a, b):
        return self.gf.mul(a, b)

    def encode(self, bits):
        u = np.asarray(bits, dtype=np.uint8).reshape(-1, self.num)
        P = self.parity
        out = np.empty((len(u), self.den), dtype=np.uint8)
        out[:, :self.num] = u
        step = max(1, settings.bchgf.CHUNK//self.num) # Words a product at a time: bounds the float copy of the message
        for a in range(0, len(u), step):
            out[a:a+step, self.num:] = (u[a:a+step].astype(np.float32) @ P).astype(np.uint8) & 1
        return out.reshape(-1).astype(bool)

    @functools.cached_property
    def parity(self):
        """The parity block (k, n-k) of the systematic code: a message times it is the remainder (built on first use)"""
        return _parity(self.m, self.poly, self.t, self.num)

    def syndromes(self, words):
        """S_j = r(alpha^j), j=1..2t, for words (W, n) of bits"""
        words = np.asarray(words)
        if _accel.native is not None:
            return _accel.native.gf_syndromes(np.ascontiguousarray(words, dtype=np.int64), self.gf.exp, self.gf.log, 2*self.t, 1, 1)
        e = np.arange(self.den - 1, -1, -1) # Power of x of each bit
        S = np.zeros((len(words), 2*self.t), dtype=np.int64)
        for j in range(1, 2*self.t + 1):
            S[:, j-1] = self.gf.evaluate(words, e*j)
        return S

    def _decode(self, bits):
        cw = np.asarray(bits, dtype=np.uint8)
        cw = cw[:len(cw)//self.den*self.den].reshape(-1, self.den).copy()
        if _accel.native is not None: # The codewords on several threads
            out, errors = _accel.native.cyclic_decode(cw.astype(np.int64), np.zeros((0, 0), np.uint8), self.gf.exp, self.gf.log,
                                                      2*self.t, self.t, 1, 1, True, False)
            return out[:, :self.num].reshape(-1).astype(bool), errors.astype(int)
        S = self.syndromes(cw)
        errors = np.zeros(len(cw), dtype=int)
        for w in np.nonzero(S.any(axis=1))[0]:
            pos = self._locate(S[w])
            if pos is None:
                errors[w] = -1
            else:
                cw[w, pos] ^= 1
                errors[w] = len(pos)
        return cw[:, :self.num].reshape(-1).astype(bool), errors

    def _locate(self, S):
        """Error positions of one word from its syndromes, or None if uncorrectable"""
        found = cyclic.correct(self.gf, S, self.den, 2*self.t, self.t, fcr=1, binary=True)
        return None if found is None else found[0]

@functools.lru_cache(maxsize=None)
def _generator(m, poly, t):
    """Binary generator polynomial of the t-error BCH code over GF(2^m), highest degree first (cached: read-only)"""
    gf = GF(m, poly)
    seen, g = set(), np.array([1], dtype=np.int64)
    for i in range(1, 2*t, 2):
        if i in seen:
            continue
        conj, e = [], i
        while e not in conj:
            conj.append(e)
            e = (e*2) % (gf.size - 1)
        seen.update(conj)
        mp = np.array([1], dtype=np.int64) # Product of (x + alpha^e) over the conjugates
        for e in conj:
            mp = gf.polymul(mp, np.array([1, gf.exp[e]]))
        g = gf.polymul(g, mp)
    g = g.astype(np.uint8)
    g.flags.writeable = False
    return g

@functools.lru_cache(maxsize=settings.bchgf.CACHED)
def _parity(m, poly, t, k):
    """Parity block of the systematic encoder: row i is x^(r+k-1-i) mod g(x), float32 (k, r) for a product with the message

    The remainder is linear over GF(2), so it is a matrix product, not a division a message bit at a time. The rows are
    the powers x^(r+m) mod g: the first is g without its leading term; the rows of m < L multiplied by x^L (the L-th
    power of the companion matrix, squared as it goes) are the rows of L <= m < 2L.
    """
    gen = _generator(m, poly, t)
    r = len(gen) - 1
    C = np.zeros((r, r), dtype=np.float32) # s -> x s, the remainder's bits highest degree first: a shift, and g added when the top bit leaves
    C[np.arange(1, r), np.arange(r - 1)] = 1
    C[0] = np.logical_xor(C[0], gen[1:]) # Row vector times C
    rows = gen[1:].astype(np.float32).reshape(1, r)
    while len(rows) < k:
        rows = np.concatenate((rows, np.mod(rows @ C, 2))) # x^L times each of the L rows so far
        C = np.mod(C @ C, 2)
    P = np.ascontiguousarray(rows[:k][::-1]) # Message bit i leads x^(k-1-i)
    P.flags.writeable = False
    return P
