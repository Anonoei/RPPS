"""Algebraic soft decision decoding of Reed-Solomon codes: errors-and-erasures trials chosen by symbol reliabilities"""
from itertools import combinations

import numpy as np

from ... import _accel
from ._code import register
from .rs import rs, _int

CHUNK = 64      # Trials decoded together at first, doubled up to LARGEST; the search stops after a chunk with a word it accepts
LARGEST = 1024
MAX_CHASE = 12  # 2^p patterns
CEILING = 0.98  # The most likely a trial is to erase a symbol: even the worst one is sometimes kept

@register("rs_soft")
class rs_soft(rs):
    """Reed-Solomon, soft decision: a word errors-only decoding fails is tried again many ways, and of the codewords
    found the likeliest is chosen

    The trials, each one errors-and-erasures decode of the hard decisions (rpps.code.types.rs):

    - the generalized minimum distance schedule (D. Forney, 1966): the 2, 4, ... n - k least reliable symbols erased
    - "chase": p (default 0): every pattern of the p least reliable symbols replaced by their second likeliest value
      (D. Chase, 1972)
    - "trials" (default 1000): stochastic erasures (S. Franke, J. Taylor, "Open source soft-decision decoder for the
      JT65 (63,12) Reed-Solomon code", QEX May/June 2016): each symbol erased with probability "factor" (1.3) times the
      probability that it is wrong, at most n - k of them; "seed" makes the draws, the same for every word. Their
      decoder takes that probability from a measured table; this one from the likelihoods given, and judges candidates
      by likelihood rather than their u metric

    A candidate is accepted when its information density is above the message bits by "margin" bits (default 10:
    rpps.code.types.soft; a wrong word passes about 2^-margin of the time), and of the accepted ones the likeliest wins.
    The search stops after the chunk of trials (64, then twice as many each time) that found one, so a decodable word
    costs few trials and a hopeless one all of them. "margin": null accepts any codeword found and runs every trial (only with another check after it).

    Soft input is bit LLRs (as rs), or with symbol_likelihoods=True natural log likelihoods (words*sent, 2^m) of each
    symbol sent (any constant added per symbol), indexed by the value its bits spell, first bit most significant: what
    a noncoherent M-FSK demodulator knows. Hard input decodes as rs. Errors-only decoding is tried first and its word
    kept, so this never fails where hard rs succeeds.
    decode(x, status=True): symbols of the word that differ from the hard decisions, or -1.

    JT65's (63, 12) over noncoherent 64-FSK in white noise, one word in ten failing: Eb/N0 7.0 dB errors-only, 5.8 dB
    the GMD schedule alone ("trials": 0), 5.4, 5.1, 4.85 and 4.45 dB with 100, 1000, 10 000 and 100 000 trials. A word
    that decodes costs a few ms; one that does not, every trial (100 000: under a second).
    """
    @classmethod
    def from_config(cls, log, obj):
        return cls(log, obj["k"], obj["n"], obj.get("m", 8), _int(obj.get("poly", 0x11D)), obj.get("fcr", 0),
                   obj.get("prim", 1), obj.get("puncture"), obj.get("basis", "conventional"), obj.get("beta"),
                   **cls.decoder_options(obj))

    @staticmethod
    def decoder_options(obj):
        """The search's keys of a definition"""
        keys = {"trials": 1000, "chase": 0, "factor": 1.3, "margin": 10.0, "seed": 0}
        return {k: obj.get(k, d) for k, d in keys.items()}

    @classmethod
    def from_encoder(cls, log, enc, **kw):
        if not isinstance(enc, rs):
            raise ValueError(f"rs_soft decodes a Reed-Solomon code, not {type(enc).__name__}")
        beta = None
        if enc.basis == "dual": # The power of alpha the dual basis was made from
            beta = next(b for b in range(1, 2**enc.m - 1) if _same_basis(enc, b))
        puncture = enc.puncture.tolist() or None
        return cls(log, enc.num, enc.n, enc.m, enc.gf.poly if hasattr(enc.gf, "poly") else None, enc.fcr, enc.prim,
                   puncture, enc.basis, beta, **kw)

    def __init__(self, log, num, den, m=8, poly=0x11D, fcr=0, prim=1, puncture=None, basis="conventional", beta=None,
                 trials=1000, chase=0, factor=1.3, margin=10.0, seed=0):
        super().__init__(log, num, den, m, poly, fcr, prim, puncture, basis, beta)
        self.trials, self.chase, self.factor = int(trials), int(chase), float(factor)
        self.margin, self.seed = margin, int(seed)
        if self.trials < 0 or not 0 <= self.chase <= MAX_CHASE or self.factor <= 0:
            raise ValueError(f"rs_soft: trials of 0 or more, chase 0..{MAX_CHASE}, factor above 0")

    def _likelihoods(self, x, symbols):
        """Log posteriors (W, den, 2^m) of each sent symbol's value (as its bits spell it)"""
        m, q = self.m, 2**self.m
        if symbols:
            L = np.asarray(x, dtype=np.float64).reshape(-1, q)
            L = L[:len(L)//self.den*self.den]
            top = L.max(axis=1, keepdims=True)
            L = L - top
            L = L - np.log(np.exp(L).sum(axis=1, keepdims=True))
        else:
            llr = np.asarray(x, dtype=np.float64).reshape(-1)
            llr = llr[:len(llr)//(self.den*m)*self.den*m].reshape(-1, m)
            bits = (np.arange(q)[:, None] >> np.arange(m - 1, -1, -1)) & 1
            L = -(llr @ bits.T) - np.logaddexp(0.0, -llr).sum(axis=1, keepdims=True)
        return L.reshape(-1, self.den, q)

    def _decode(self, bits, symbols=False, erasures=None, soft=None, symbol_likelihoods=False):
        if soft is None:
            soft = symbol_likelihoods or (np.asarray(bits).dtype.kind == "f" and not symbols)
        if not soft:
            return super()._decode(bits, symbols, erasures, soft=False)
        L = self._likelihoods(bits, symbol_likelihoods)
        W = len(L)
        if not W:
            return np.zeros(0, dtype=np.int64 if symbols else bool), np.zeros(0, dtype=int)
        order = np.argsort(-L, axis=2, kind="stable")[:, :, :2] # The likeliest value of each symbol and the second
        element = (lambda v: v) if self._from_dual is None else (lambda v: self._from_dual[v])
        hard = element(order[:, :, 0]) # (W, den) field elements
        out, errors = super()._decode(hard.reshape(-1), True, erasures, soft=False)
        out = np.asarray(out).reshape(W, self.num).copy()
        given = self._erasure_lists(erasures, W)
        for w in np.nonzero(errors < 0)[0]:
            found = self._search(L[w], hard[w], element(order[w, :, 1]), given[w])
            if found is not None:
                out[w] = found[:self.num]
                errors[w] = int(np.count_nonzero(found[self.sent] != hard[w]))
        res = out.reshape(-1)
        return (res if symbols else self.to_bits(res)), errors

    def schedule(self, reliability, wrong, base):
        """The trials of a word: (erasure masks (T, sent), second-value masks (T, sent)). reliability: the log
        probability of each sent symbol's likeliest value; wrong: the probability that it is not it; base: symbols
        erased in every trial"""
        n, roots = self.den, self.nroots - len(self.puncture)
        free = np.nonzero(~base)[0]
        worst = free[np.argsort(reliability[free], kind="stable")] # Least reliable first
        spare = roots - int(base.sum())
        if spare < 0:
            return np.zeros((0, n), bool), np.zeros((0, n), bool)
        gmd = np.zeros((spare//2, n), dtype=bool)
        for i, row in enumerate(gmd):
            row[worst[:2*i + 2]] = True
        p = min(self.chase, len(worst))
        patterns = [c for r in range(1, p + 1) for c in combinations(range(p), r)]
        flips = np.zeros((len(patterns), n), dtype=bool)
        for row, c in zip(flips, patterns):
            row[worst[list(c)]] = True
        rng = np.random.default_rng(self.seed)
        pe = np.minimum(self.factor*wrong, CEILING)
        pe = np.where(base, 0.0, pe)
        u = rng.random((self.trials, n))
        random = u < pe
        over = np.nonzero(random.sum(axis=1) > spare)[0]
        if len(over): # Too many: those whose draw was furthest below their probability stay erased
            key = np.where(random[over], u[over]/np.maximum(pe, 1e-300), np.inf)
            keep = np.argsort(key, axis=1, kind="stable")[:, :spare]
            random[over] = False
            rows = np.zeros((len(over), n), dtype=bool)
            np.put_along_axis(rows, keep, True, axis=1)
            random[over] = rows
        erase = np.concatenate((gmd, np.zeros_like(flips), random)) | base
        second = np.concatenate((np.zeros_like(gmd), flips, np.zeros_like(random)))
        return erase, second

    def _search(self, L, hard, second, given):
        """The likeliest accepted codeword (n elements) the trials of one word find, or None"""
        base = np.zeros(self.den, dtype=bool)
        if len(given):
            base[np.asarray(given, dtype=np.int64)] = True
        best_value = L.max(axis=1)
        erase, flip = self.schedule(best_value, -np.expm1(np.minimum(best_value, 0.0)), base)
        position = np.arange(self.den)
        best, found = -np.inf, None
        need = None if self.margin is None else self.num*self.m + self.margin
        a, size = 0, CHUNK
        while a < len(erase):
            e, f = erase[a:a + size], flip[a:a + size]
            a, size = a + size, min(2*size, LARGEST)
            words = np.zeros((len(e), self.n), dtype=np.int64)
            words[:, self.sent] = np.where(f, second, hard)
            mask = np.zeros((len(e), self.n), dtype=np.uint8)
            mask[:, self.puncture] = 1
            mask[:, self.sent] = e
            decoded, ok = self._trials(words, mask)
            if not ok.any():
                continue
            candidates = decoded[ok]
            values = candidates[:, self.sent]
            if self._to_dual is not None:
                values = self._to_dual[values]
            # Information density in bits: m + log2 P(c_j | y_j) over the sent symbols
            density = self.m*self.den + L[position, values].sum(axis=1)/np.log(2.0)
            i = int(np.argmax(density))
            if density[i] > best and (need is None or density[i] > need):
                best, found = density[i], candidates[i]
            if need is not None and found is not None:
                break
        return found

    def _trials(self, words, erased):
        """Errors-and-erasures decoding of full-length words (T, n): (words (T, n), which decoded)"""
        if _accel.native is not None:
            gf = self.gf
            out, errors = _accel.native.cyclic_decode(words, erased, gf.exp, gf.log, self.nroots, self.t, self.fcr, self.prim,
                                                      False, True)
            return out, errors >= 0
        S = self.syndromes(words)
        out, ok = words.copy(), np.ones(len(words), dtype=bool)
        for w in range(len(words)):
            if S[w].any():
                ok[w] = self._correct(out[w], S[w], set(np.nonzero(erased[w])[0].tolist())) is not None
        return out, ok

def _same_basis(enc, beta):
    return np.array_equal(enc.dual_table(beta), enc._to_dual)
