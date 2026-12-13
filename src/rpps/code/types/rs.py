import numpy as np

from ... import _accel
from ...base.device import bits_of, BITS
from .code_type import CodeType, register
from ...math import cyclic
from ...math.gf import GF

@register("rs")
class rs(CodeType):
    """Reed-Solomon code over GF(2^m), shortened to (n, k): symbols are bytes for m=8

    poly: field polynomial (0x11D). fcr/prim: first consecutive root and primitive element power of the generator
    (DVB: fcr=0, prim=1, 16 roots; P25: fcr=1). Bits are grouped MSB first into m-bit symbols.
    `num` and `den` count symbols (`unit` = m bits each).
    puncture: positions of the n-symbol codeword that are not sent (negative counts from the end, so [-4, -3, -2, -1]
    drops the last four parity symbols). They are decoded as erasures; a word has n - len(puncture) symbols on the wire.

    basis: "conventional" (the polynomial basis: a symbol's bits are its coefficients) or "dual": the bits are the symbol in
    the Berlekamp dual basis of {1, beta, ..., beta^(m-1)}, beta = alpha^`beta`: bit j (most significant first) is
    Tr(z beta^j). CCSDS sends RS(255, 223) that way, beta = alpha^117 (131.0-B, Annex F). Symbols given with symbols=True
    are field elements (conventional) either way.
    encode/decode take bits (or symbols with symbols=True) of whole codewords as sent.
    decode(..., erasures=...) also takes symbols known to be unreliable: a (words, sent symbols) bool array, or one
    list of positions per word. e erasures and r errors are corrected while 2r + e <= n - k.
    Soft input (LLRs, positive = 0): a word that fails errors-only decoding is tried again with its least reliable
    symbols erased (2, 4, ... up to n - k), the generalized minimum distance idea.
    zero_fill: symbols of virtual zero fill after the message, in the low-order terms of m(x) and not sent (VDL Mode 2's and
    GBAS's "virtual fill of trailing zeros"): `num` is then the message the caller gives, k - fill symbols, and the
    parity is that of the whole k. Not a shortened code (that is `n` and `k` less, the zeros before the message): the
    two give different check symbols. The decoder takes the fill as known zeros, not erasures.
    After a decode, `errors` is the number of corrected symbols per codeword (-1: uncorrectable).
    """
    soft = True
    own_keys = ("puncture", "zero_fill") # In symbols

    @classmethod
    def from_config(cls, log, obj):
        return cls(log, obj["k"], obj["n"], obj.get("m", 8), _int(obj.get("poly", 0x11D)), obj.get("fcr", 0), obj.get("prim", 1),
                   obj.get("puncture"), obj.get("basis", "conventional"), obj.get("beta"), obj.get("zero_fill", 0))

    def __init__(self, log, num: int, den: int, m=8, poly=0x11D, fcr=0, prim=1, puncture=None, basis="conventional", beta=None, fill=0):
        n = den
        if n > 2**m - 1:
            raise ValueError(f"RS({n}, {num}) is longer than GF(2^{m}) allows ({2**m - 1})")
        punct = sorted({p % n for p in (puncture or ())})
        if not 0 <= fill < num:
            raise ValueError(f"RS({n}, {num}): fill {fill} symbols, the message has {num}")
        super().__init__(log, None, num - fill, n - len(punct) - fill)
        self.n = n # Codeword length before puncturing; `den` is what is sent
        self.k, self.fill = num, fill # The code's message, and the zeros of it that are not sent
        self.puncture = np.array(punct, dtype=np.int64)
        self.sent = np.setdiff1d(np.arange(n), np.concatenate((self.puncture, np.arange(num - fill, num))))
        self.gf = GF(m, poly)
        self.m, self.fcr, self.prim = m, fcr, prim
        self.nroots = n - num
        if len(punct) > self.nroots:
            raise ValueError(f"RS({n}, {num}): {len(punct)} punctured symbols, more than the {self.nroots} parity symbols")
        self.t = self.nroots // 2
        # Generator polynomial, highest degree first
        g = np.array([1], dtype=np.int64)
        for i in range(self.nroots):
            root = self.gf.pow_alpha((fcr + i)*prim)
            g = self.gf.polymul(g, np.array([1, root]))
        self.gen = g
        self.basis = basis
        self._to_dual = self._from_dual = None
        if basis == "dual":
            if beta is None:
                raise ValueError("RS dual basis: needs \"beta\", the power of alpha whose powers it is the dual of")
            self._to_dual = self.dual_table(int(beta))
            self._from_dual = np.argsort(self._to_dual)
            if not np.array_equal(np.sort(self._to_dual), np.arange(2**m)):
                raise ValueError(f"RS dual basis: alpha^{beta}'s powers are not a basis")
        elif basis != "conventional":
            raise ValueError(f"RS basis {basis!r}: conventional or dual")

    @property
    def unit(self):
        return self.m # num and den count symbols of m bits

    def dual_table(self, beta):
        """Each field element (conventional) in the dual basis of {1, b, ..., b^(m-1)}, b = alpha^beta: bit j, most
        significant first, is the trace of z b^j"""
        m, size = self.m, 2**self.m
        z = np.arange(size)
        out = np.zeros(size, dtype=np.int64)
        for j in range(m):
            y = np.where(z == 0, 0, self.gf.exp[(self.gf.log[z] + beta*j) % (size - 1)]) # z b^j
            t = np.zeros(size, dtype=np.int64)
            for _ in range(m): # trace: y + y^2 + y^4 + ...
                t ^= y
                y = np.where(y == 0, 0, self.gf.exp[(2*self.gf.log[y]) % (size - 1)])
            out |= (t & 1) << (m - 1 - j)
        return out

    def to_symbols(self, bits):
        bits = np.asarray(bits).astype(np.uint8)
        bits = bits[:len(bits)//self.m*self.m]
        s = (bits.reshape(-1, self.m) * (1 << np.arange(self.m-1, -1, -1))).sum(axis=1)
        return s if self._from_dual is None else self._from_dual[s]

    def to_bits(self, symbols):
        s = np.asarray(symbols, dtype=np.int64)
        if self._to_dual is not None:
            s = self._to_dual[s]
        return ((s[:, None] >> np.arange(self.m-1, -1, -1)) & 1).astype(bool).reshape(-1)

    def syndromes(self, words, count=None):
        """Syndromes (W, nroots) of full-length codewords (W, n): S_i = r(alpha^((fcr+i)*prim)); only the first `count`"""
        words = np.asarray(words)
        count = self.nroots if count is None else min(int(count), self.nroots)
        if _accel.native is not None:
            return _accel.native.gf_syndromes(np.ascontiguousarray(words, dtype=np.int64), self.gf.exp, self.gf.log,
                                              count, self.fcr, self.prim)
        e = np.arange(words.shape[1] - 1, -1, -1) # Power of x at each position
        S = np.zeros((len(words), count), dtype=np.int64)
        for i in range(count):
            S[:, i] = self.gf.evaluate(words, e*(self.fcr + i)*self.prim)
        return S

    def encode(self, bits, symbols=False):
        msg = np.asarray(bits) if symbols else self.to_symbols(bits)
        msg = msg[:len(msg)//self.num*self.num].reshape(-1, self.num).astype(np.int64)
        msg = np.concatenate((msg, np.zeros((len(msg), self.fill), dtype=np.int64)), axis=1)
        out = np.zeros((len(msg), self.n), dtype=np.int64)
        out[:, :self.k] = msg
        rem = msg.copy()
        rem = np.concatenate((rem, np.zeros((len(msg), self.nroots), dtype=np.int64)), axis=1)
        for i in range(self.k):
            coef = rem[:, i].copy()
            nz = coef != 0
            for j in range(1, len(self.gen)):
                rem[nz, i+j] ^= self.gf.mul(coef[nz], self.gen[j])
        out[:, self.k:] = rem[:, self.k:]
        out = out[:, self.sent].reshape(-1)
        return out if symbols else self.to_bits(out)

    def _received(self, bits, symbols, soft):
        """Symbols (W, den) and, for soft input, each symbol's reliability (the smallest |LLR| of its bits)"""
        x = np.asarray(bits)
        if soft is None:
            soft = x.dtype.kind == "f" and not symbols
        if not soft:
            cw = (x if symbols else self.to_symbols(x)).astype(np.int64)
            return cw[:len(cw)//self.den*self.den].reshape(-1, self.den), None
        llr = x.astype(np.float64)
        per = self.den*self.m
        llr = llr[:len(llr)//per*per]
        cw = self.to_symbols(llr < 0).astype(np.int64).reshape(-1, self.den)
        rel = np.abs(llr).reshape(-1, self.den, self.m).min(axis=2)
        return cw, rel

    def _erasure_lists(self, erasures, W):
        """Per word: sent-symbol positions given as erased"""
        if erasures is None:
            return [()]*W
        if isinstance(erasures, np.ndarray) and erasures.dtype == bool:
            e = erasures.reshape(W, self.den)
            return [np.nonzero(row)[0] for row in e]
        if len(erasures) != W:
            raise ValueError(f"erasures: {len(erasures)} lists for {W} codewords")
        return list(erasures)

    def _decode(self, bits, symbols=False, erasures=None, soft=None):
        rx, rel = self._received(bits, symbols, soft)
        W = len(rx)
        cw = np.zeros((W, self.n), dtype=np.int64)
        cw[:, self.sent] = rx
        given = self._erasure_lists(erasures, W)
        if _accel.native is not None:
            return self._decode_native(cw, given, rel, symbols)
        S = self.syndromes(cw)
        errors = np.zeros(W, dtype=int)
        for w in range(W):
            if not S[w].any():
                continue
            base = set(int(p) for p in self.sent[np.asarray(given[w], dtype=np.int64)]) | set(int(p) for p in self.puncture)
            fixed = self._correct(cw[w], S[w], base)
            if fixed is None and rel is not None:
                order = self.sent[np.argsort(rel[w], kind="stable")] # Least reliable first
                order = [int(p) for p in order if int(p) not in base]
                for extra in range(2, self.nroots - len(base) + 1, 2):
                    erased = base | set(order[:extra])
                    trial = cw[w].copy()
                    fixed = self._correct(trial, S[w], erased)
                    if fixed is not None and self._trusted(cw[w], trial, erased):
                        cw[w] = trial
                        break
                    fixed = None
            errors[w] = -1 if fixed is None else fixed
        out = cw[:, :self.num].reshape(-1)
        return (out if symbols else self.to_bits(out)), errors

    def _decode_native(self, cw, given, rel, symbols):
        """`decode` in C++ (rpps._native.cyclic_decode, the codewords on several threads), the soft retries included"""
        nat, gf = _accel.native, self.gf
        W = len(cw)
        erased = np.zeros((W, self.n), dtype=np.uint8)
        erased[:, self.puncture] = 1
        for w in range(W):
            if len(given[w]):
                erased[w, self.sent[np.asarray(given[w], dtype=np.int64)]] = 1
        args = (gf.exp, gf.log, self.nroots, self.t, self.fcr, self.prim, False, True)
        out, errors = nat.cyclic_decode(cw, erased if erased.any() else np.zeros((0, 0), np.uint8), *args)
        if rel is not None:
            for w in np.nonzero(errors < 0)[0]:
                base = erased[w].astype(bool)
                order = [int(p) for p in self.sent[np.argsort(rel[w], kind="stable")] if not base[p]] # Least reliable first
                for extra in range(2, self.nroots - int(base.sum()) + 1, 2):
                    mask = base.copy()
                    mask[order[:extra]] = True
                    one, err = nat.cyclic_decode(cw[w:w+1], mask[None].astype(np.uint8), *args)
                    if err[0] >= 0 and self._trusted(cw[w], one[0], set(np.nonzero(mask)[0].tolist())):
                        out[w], errors[w] = one[0], err[0]
                        break
        res = out[:, :self.num].reshape(-1)
        return (res if symbols else self.to_bits(res)), errors.astype(int)

    RETRY_MARGIN = 2 # Parity symbols a soft retry must leave unused: erasing enough positions decodes any word to *some*
                     # codeword, so a retry is kept only when the checks it did not spend (each passes a wrong word 1 time
                     # in the field size) vouch for it

    def _trusted(self, received, decoded, erased):
        """A soft retry's word, kept when f erasures and e errors outside them leave RETRY_MARGIN checks: 2e + f + margin <= nroots"""
        changed = np.nonzero(np.asarray(received) != np.asarray(decoded))[0]
        e = sum(1 for p in changed.tolist() if p not in erased)
        return 2*e + len(erased) + self.RETRY_MARGIN <= self.nroots

    def _correct(self, word, S, erasures=()):
        """Fix one full-length word in place. Returns the number of changed symbols, None if it can't be corrected"""
        found = cyclic.correct(self.gf, S, self.n, self.nroots, self.t, self.fcr, self.prim, erasures=erasures)
        if found is None:
            return None
        positions, values = found
        fixed = word.copy()
        fixed[positions] ^= values
        if self.syndromes(fixed[None, :]).any():
            return None
        word[:] = fixed
        return int(np.count_nonzero(values))

    def rows_form(self, i, rows, gpu=None):
        """rpps.base.rows, a GPU's: errors only, in GF(256) (a subclass decodes otherwise: no form)"""
        if gpu is None:
            return None
        if type(self) is not rs or i.kind != BITS or self.m != 8 or len(self.puncture) or self.fill \
                or not (self.den - self.num <= 64 and self.den <= 255):
            return None
        return bits_of(gpu.rs_rows(rows, self.gf.exp, self.gf.log, self.den, self.num, self.fcr, self.prim, incap=i.cap,
                                   from_dual=self._from_dual, to_dual=self._to_dual), i, checks=True)

def _int(v):
    return int(v, 0) if isinstance(v, str) else v
