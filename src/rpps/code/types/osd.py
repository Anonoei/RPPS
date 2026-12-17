"""Ordered statistics decoding (M. Fossorier, S. Lin, "Soft-decision decoding of linear block codes based on ordered
statistics", IEEE Trans. IT 41, 1995): any binary linear code from its generator matrix"""
from math import comb

import numpy as np
from ...math import gf2

from ... import _accel, _batcher, _config
from .code_type import CodeType, register, word_errors, as_llr
from .soft import accepted
from ...math.gf2 import pack_rows, unpack_rows, eliminate_packed, rref
from .. import settings
from ... import _strings
_s = _strings.of(__name__)

MAX_ORDER = 3
SCALE = 1 << 30       # The largest reliability of a word as an integer: sums are exact, the C++ kernel picks the same word

class CrcCheck:
    """A CRC the message carries in its last `width` bits, of the bits before it followed by `pad` zeros (FT8: 77 bits,
    5 zeros, CRC-14)"""
    def __init__(self, crc, pad=0):
        self.crc, self.pad = crc, int(pad)
        self.width = crc.width

    def __call__(self, messages):
        """Which messages (W, k) carry their CRC"""
        m = np.asarray(messages).astype(np.uint8)
        data = np.concatenate((m[:, :-self.width], np.zeros((len(m), self.pad), np.uint8)), axis=1)
        sent = m[:, -self.width:].astype(np.int64) @ (1 << np.arange(self.width - 1, -1, -1, dtype=np.int64))
        return np.array([self.crc.compute_bits(d) == s for d, s in zip(data, sent.tolist())], dtype=bool)

def options(obj):
    """A definition's "osd" key as arguments of `osd`: an order, or {"order", "crc", "pad", "margin"}"""
    if obj is None:
        return {}
    if isinstance(obj, (int, np.integer)):
        return {"order": int(obj)}
    unknown = set(obj) - {"order", "crc", "pad", "margin", "comment"}
    if unknown:
        raise ValueError(_s.unknown_keys(where="osd", bad=sorted(unknown), known=('order', 'crc', 'pad', 'margin')))
    check = None
    if obj.get("crc"):
        check = CrcCheck(_config.load_ref(obj["crc"]).encoder, obj.get("pad", 0))
    return {"order": obj.get("order", 2), "check": check, "margin": obj.get("margin")}

@register("osd")
class osd(CodeType):
    """Ordered statistics decoder of a binary linear block code, nearly maximum likelihood for short codes

    Per word: the most reliable positions that determine the codeword (a basis found by Gaussian elimination in order
    of |LLR|) are hard decided, every pattern of up to `order` flips among them is encoded, and the codeword with the
    least reliability disagreeing with what came in is chosen. Work: 1 + k + C(k, 2) + C(k, 3) candidates at order 3
    (k = 91: 92, 4 187, 125 672 at orders 1, 2, 3); order d_min/4 is near maximum likelihood.
    With a GPU the order 3 search of a large code (`settings.gpu.OSD_MIN_PATTERNS`) runs there: the host's choice, but
    that its weights are rounded to 32 bits a word.

    Built from any linear code (a definition's "decoder": "osd", with "osd": {...} for the options below, or
    `rp.code.load(ref, decoder="osd")`); an LDPC definition's "osd" key runs it where belief propagation fails.

    It always finds a codeword, so a status of success needs a test: "crc" (a CRC definition) with "pad", the message's
    own CRC (`CrcCheck`), and/or "margin", the information density the word must have above the bits it chooses between
    (rpps.code.types.soft: about 2^-margin false accepts, for calibrated LLRs). Neither: every word is accepted.
    decode(x, status=True): per word, hard decisions that differ from the codeword chosen, or -1 where it was rejected
    (the message is then that codeword's all the same).
    """
    soft = True

    @staticmethod
    def decoder_options(obj):
        """The arguments a definition's keys give the decoder ("osd"; an LDPC code's "feed" is its fallback's)"""
        keys = obj.get("osd")
        if isinstance(keys, dict):
            keys = {k: v for k, v in keys.items() if k != "feed"}
        return options(keys)

    @classmethod
    def from_encoder(cls, log, enc, **kw):
        """The decoder of the linear code `enc`: its generator is what it encodes unit messages to"""
        k, n = enc.num*enc.unit, enc.den*enc.unit
        if n > settings.osd.MAX_N:
            raise ValueError(_s.osd_codewords_of_bits_at_most(n=n, settings_osd_max_n=settings.osd.MAX_N))
        G = np.asarray(enc.encode(np.eye(k, dtype=bool).reshape(-1))).astype(np.uint8).reshape(-1, n)
        u = np.random.default_rng(0).integers(0, 2, (4, k)).astype(bool)
        c = np.asarray(enc.encode(u.reshape(-1))).astype(np.uint8).reshape(-1, n)
        if len(G) != k or not np.array_equal(gf2.matmul(u, G), c):
            raise ValueError(_s.osd_is_not_a_linear_code(type_enc_name=type(enc).__name__, k=k))
        return cls(log, G, **kw)

    def __init__(self, log, generator, order=2, check=None, margin=None):
        G = np.asarray(generator, dtype=np.uint8) & 1
        k, n = G.shape
        super().__init__(log, None, k, n)
        self.order = int(order)
        if not 0 <= self.order <= MAX_ORDER:
            raise ValueError(_s.osd_order(order=order, max_order=MAX_ORDER))
        if sum(comb(k, i) for i in range(self.order + 1)) > settings.osd.MAX_PATTERNS:
            raise ValueError(_s.osd_order_of_k_is_more(order=self.order, k=k, settings_osd_max_patterns=settings.osd.MAX_PATTERNS))
        self.generator, self.check, self.margin = G, check, margin
        R, piv = rref(np.concatenate((G, np.eye(k, dtype=np.uint8)), axis=1), n)
        if len(piv) != k:
            raise ValueError(_s.osd_the_generator_has_rank_not(len_piv=len(piv), k=k))
        if check is not None and check.width >= k:
            raise ValueError(_s.osd_a_crc_of_bits_in(check_width=check.width, k=k))
        self._pivots, self._solve = np.asarray(piv), R[:, n:].astype(np.int64) # u = c[pivots] solve

    def encode(self, bits):
        u = np.asarray(bits).astype(np.uint8).reshape(-1)
        u = np.concatenate((u, np.zeros((-len(u)) % self.num, np.uint8))).reshape(-1, self.num)
        return gf2.matmul(u, self.generator).astype(bool).reshape(-1)

    def messages(self, words):
        """The messages (W, k) of codewords (W, n)"""
        return gf2.matmul(np.asarray(words)[:, self._pivots], self._solve).astype(bool)

    def decode_codewords(self, llr, ranking=None):
        """(B, n) LLRs: the codewords chosen (B, n) and which passed the tests (B,). ranking: soft values (B, n) to
        search with in the LLRs' place (a belief propagation's posteriors); the margin is still taken on the LLRs"""
        llr = np.asarray(llr, dtype=np.float64).reshape(-1, self.den)
        by = llr if ranking is None else np.asarray(ranking, dtype=np.float64).reshape(llr.shape)
        out = np.zeros(llr.shape, dtype=bool)
        for a in range(0, len(llr), settings.osd.BATCH):
            out[a:a + settings.osd.BATCH] = self._words(by[a:a + settings.osd.BATCH])
        ok = np.ones(len(llr), dtype=bool)
        K = self.num
        if self.check is not None and len(llr):
            ok &= self.check(self.messages(out))
            K -= self.check.width
        if len(llr):
            ok &= accepted(llr, out, K, self.margin)
        return out, ok

    def _words(self, llr):
        B, n, k = len(llr), self.den, self.num
        rel = np.abs(llr)
        perm = np.argsort(-rel, axis=1, kind="stable") # Most reliable first
        top = rel.max(axis=1, keepdims=True)
        weights = np.rint(rel*(SCALE/np.where(top > 0, top, 1.0))).astype(np.int64)
        weights = np.take_along_axis(weights, perm, axis=1)
        hard = np.take_along_axis(llr < 0, perm, axis=1).astype(np.uint8)
        R = np.zeros((B, k, n), dtype=np.uint8)
        pivots = np.zeros((B, k), dtype=np.int64)
        base = np.zeros((B, n), dtype=np.uint8)
        for b in range(B):
            A = pack_rows(self.generator[:, perm[b]])
            pivots[b] = eliminate_packed(A, n)
            R[b] = unpack_rows(A, n)
            base[b] = np.bitwise_xor.reduce(R[b][hard[b, pivots[b]].astype(bool)], axis=0, initial=0)
        flips = self._search(R, base ^ hard, weights, pivots)
        for j in range(flips.shape[1]):
            used = flips[:, j] >= 0
            base[used] ^= R[used, flips[used, j]]
        out = np.zeros((B, n), dtype=bool)
        np.put_along_axis(out, perm, base.astype(bool), axis=1)
        return out

    def _search(self, R, differ, weights, pivots):
        """The rows (B, 3; -1: none) whose sum, added to the order 0 codeword, leaves the least weight differing from the
        hard decisions; `differ` (B, n): where the order 0 word does. The first of equals in order of weight, then rows"""
        if self.order == 3 and len(R) and comb(self.num, 3) >= settings.gpu.OSD_MIN_PATTERNS:
            batcher = _batcher.current()
            gpu = batcher.gpu if batcher is not None else _accel.gpu()
            if gpu is not None:
                return self._search_gpu(gpu, batcher, R, differ, weights, pivots)
        if _accel.native is not None:
            return _accel.native.osd_search(R, differ, weights, pivots, self.order)
        flips = np.full((len(R), MAX_ORDER), -1, dtype=np.int64)
        for b in range(len(R)):
            flips[b] = self._search_word(R[b], differ[b].astype(np.int64), weights[b])
        return flips

    def _search_gpu(self, gpu, batcher, R, differ, weights, pivots):
        """`_search` at order 3 on a GPU; as one of a batcher's tasks, the words every task has of this size together"""
        if batcher is None:
            return gpu.osd_search(R, differ, weights, pivots)
        return batcher.together(("osd", *R.shape[1:]), gpu.osd_search, (R, differ, weights, pivots),
                                patience=settings.gpu.PATIENCE)

    def _search_word(self, R, d, w):
        """One word of `_search`: the C++ kernel osd_search's reference"""
        k = len(R)
        signed = w*(1 - 2*d) # What flipping a position adds to the cost
        best = int(w @ d)
        found = [-1, -1, -1]
        wide = R.astype(np.int64)
        def take(patterns, rows):
            nonlocal best, found
            cost = int(w @ d) + patterns @ signed
            i = int(np.argmin(cost))
            if cost[i] < best:
                best = int(cost[i])
                found = (rows(i) + [-1, -1])[:MAX_ORDER]
        if self.order >= 1:
            take(wide, lambda i: [i])
        if self.order >= 2:
            for i in range(k - 1):
                take(wide[i] ^ wide[i + 1:], lambda j, i=i: [i, i + 1 + j])
        if self.order >= 3:
            for i in range(k - 2):
                for j in range(i + 1, k - 1):
                    take(wide[i] ^ wide[j] ^ wide[j + 1:], lambda m, i=i, j=j: [i, j, j + 1 + m])
        return found

    def _decode(self, bits, soft=None):
        llr = as_llr(bits, soft, 2.0)
        llr = llr[:len(llr)//self.den*self.den].reshape(-1, self.den)
        cw, ok = self.decode_codewords(llr)
        return self.messages(cw).reshape(-1), word_errors(llr < 0, cw, ok)
