"""A lifted (quasi-cyclic) LDPC code with its rate matching: one code block, K' bits to E bits

    {"base": "block", "type": "lifted_ldpc",
     "columns": 68, "systematic": 22,    the graph's columns, and the systematic ones
     "sets": [[2, 4, ...], ...],         the lifting sizes of each set (Table 5.3.2-1)
     "graph": [[[column, V(set 0), ..., V(set 7)], ...], ...],   the base graph's rows (Tables 5.3.2-2, 5.3.2-3)
     "k0": [0, 17, 33, 56],    each redundancy version's x of k0 (Table 5.4.2.1-2)
     "kp": 8448,               K': the code block's bits (CRC included); the rest of its K = 22 Z (BG2: 10 Z) are filler
     "z": 0,                   the lifting size (0: the smallest Z of any set with Kb Z >= K', 5.2.2)
     "kb": 22,                 Kb: the columns Z is picked for
     "e": 25344, "rv": 0,      bits sent and the redundancy version (where the circular buffer is read from)
     "qm": 1,                  the modulation order the bit interleaver groups by (5.4.2.2; 1: none)
     "ncb": null,              the circular buffer (limited buffer rate matching; default N), or
     "lbrm": 0, "blocks": 1,   TBS_LBRM and C: Ncb = min(N, floor(TBS_LBRM / (C 2/3))) (5.4.2.1, I_LBRM = 1)
     "iters": 25, "alpha": 0.8}

The parity-check matrix lifts the base graph by Z: an entry V of row i, column j is the Z x Z identity shifted right by
V mod Z (the set of Table 5.3.2-1 that holds Z picks V's column). The codeword is the K bits and the parity, 68 Z bits
(BG2 52 Z), of which the first 2 Z are never sent: N = 66 Z (50 Z) go into the circular buffer. Encoding solves the 4 Z
core parity bits through the core's inverse (once per graph and Z), then every extension row in turn (each ends on an
identity). Decoding: the punctured bits erased, the filler known, layered min-sum (rpps.code.types.ldpc).

`harq(parts)`: the soft bits of several transmissions of one block, each at its redundancy version, [(soft bits, rv), ...],
added in the circular buffer's places and decoded once (hybrid ARQ with soft combining, chase or incremental).

encode(): K' bits a block to E. decode(): E soft bits (positive = 0) a block to K' bits; errors -1 where the checks did
not all hold (the transport block's CRC is its caller's). A transport block of several code blocks is
`rpps.code.types.code_blocks` over this one (config/fec/block/segmented/nr_transport).
"""
import functools

import numpy as np
from ...math import gf2

from .code_type import register, as_llr, word_errors
from .ldpc import ldpc
from .circular import select
from .layout import KNOWN

def set_of(sets, Z):
    """Which of the lifting sets holds Z"""
    for i, s in enumerate(sets):
        if Z in s:
            return i
    raise ValueError(f"lifted_ldpc: lifting size {Z} is in none of the sets")

def lifting(sets, kp, kb):
    """The smallest Z of any set with kb Z >= K'"""
    return min(z for s in sets for z in s if kb*z >= kp)

def _rot(x, s):
    """I(s) x for blocks x (..., Z): the identity shifted right by s, times x: x[(r + s) mod Z]"""
    return np.roll(x, -s, axis=-1)

@functools.lru_cache(maxsize=32)
def _core_inverse(key, Z):
    """The inverse over GF(2) of the 4Z x 4Z core (rows 0-3, the four columns after the systematic ones)"""
    graph, ks, ils = _GRAPHS[key]
    B = np.zeros((4*Z, 4*Z), np.uint8)
    for i in range(4):
        for e in graph[i]:
            j = e[0] - ks
            if 0 <= j < 4:
                v = e[1 + ils(Z)] % Z
                r = np.arange(Z)
                B[i*Z + r, j*Z + (r + v) % Z] ^= 1
    n = 4*Z # Gauss-Jordan on [B | I]
    A = np.concatenate((B, np.eye(n, dtype=np.uint8)), axis=1)
    for c in range(n):
        p = c + int(np.argmax(A[c:, c]))
        if not A[p, c]:
            raise ValueError(f"lifted_ldpc: the core at Z {Z} is singular")
        if p != c:
            A[[c, p]] = A[[p, c]]
        rows = np.nonzero(A[:, c])[0]
        rows = rows[rows != c]
        A[rows] ^= A[c]
    return A[:, n:]

_GRAPHS = {}


@register("lifted_ldpc")
class lifted_ldpc(ldpc):
    """One lifted LDPC code block (see the module)"""

    def __init__(self, log, graph, kp, e, k0, sets, columns, systematic, kb, z=None, rv=0, qm=1, ncb=None, iters=25, alpha=0.8):
        self.kp, self.E, self.rv, self.qm = int(kp), int(e), int(rv), int(qm)
        rows, cols, ks = len(graph), int(columns), int(systematic)
        self.shape = (rows, cols, ks)
        self.Z = int(z) if z else lifting(sets, self.kp, int(kb))
        Z = self.Z
        ils = set_of(sets, Z)
        self.K = ks*Z
        if self.kp > self.K:
            raise ValueError(f"lifted_ldpc: K' {self.kp} is more than K = {self.K} (Z {Z})")
        self.graph = [[(int(r[0]), int(r[1 + ils]) % Z) for r in row] for row in graph]
        key = (ks, hash(str(graph)), str(sets))
        frozen = tuple(tuple(s) for s in sets)
        _GRAPHS.setdefault(key, (graph, ks, lambda z: set_of(frozen, z)))
        self._key = key
        base = [[-1]*cols for _ in range(rows)]
        for i, row in enumerate(self.graph):
            for j, s in row:
                base[i][j] = s
        from .ldpc import qc_checks
        n, checks = qc_checks(base, Z)
        super().__init__(log, n, checks, self.K, "head", iters, alpha)
        self.num, self.den = self.kp, self.E # (K' bits in, E out: what the operators count)
        self.Nd = (cols - 2)*Z # N: what goes into the buffer, from the codeword's bit 2Z on
        self.ncb = self.Nd if ncb is None else min(int(ncb), self.Nd)
        filler = np.zeros(self.Nd, bool)
        filler[self.kp - 2*Z:self.K - 2*Z] = True # (the filler is in the systematic part, past the punctured 2Z)
        self._k0, self._filler = [int(x) for x in k0], filler
        self.index = self.index_of(self.rv) # Codeword bit of each bit sent

    def index_of(self, rv):
        """The codeword bit of each bit sent at redundancy version `rv`"""
        cols, Z = self.shape[1], self.Z
        start = self._k0[int(rv)]*self.ncb//((cols - 2)*Z)*Z # (k0: floor(x Ncb / (cols - 2) Z) Z, x the version's)
        return select(np.where(self._filler, -1, np.arange(self.Nd)), start, self.E, self.ncb, self.qm) + 2*Z

    @classmethod
    def from_config(cls, log, obj):
        ncb = obj.get("ncb")
        blocks = int(obj.get("blocks", 1))
        if obj.get("lbrm"):
            if ncb is not None:
                raise ValueError("lifted_ldpc: give \"ncb\" or \"lbrm\", not both")
            ncb = int(obj["lbrm"])*3//(2*blocks)
        code = cls(log, obj["graph"], obj["kp"], obj["e"], obj["k0"], obj["sets"], obj["columns"], obj["systematic"], obj["kb"],
                   obj.get("z"), obj.get("rv", 0), obj.get("qm", 1), ncb, obj.get("iters", 25), obj.get("alpha", 0.8))
        code.schedule = obj.get("schedule", "layered")
        code.check = cls.check_of(obj)
        return code

    def codeword(self, c):
        """The 68 Z (52 Z) bits of each row of K bits (filler as 0)"""
        c = np.atleast_2d(np.asarray(c, np.uint8))
        W, Z = len(c), self.Z
        rows, cols, ks = self.shape
        x = np.zeros((W, cols, Z), np.uint8)
        x[:, :ks] = c.reshape(W, ks, Z)
        lam = np.zeros((W, 4, Z), np.uint8)
        for i in range(4):
            for j, s in self.graph[i]:
                if j < ks:
                    lam[:, i] ^= _rot(x[:, j], s)
        p = gf2.matmul(lam.reshape(W, 4*Z), _core_inverse(self._key, Z).T)
        x[:, ks:ks + 4] = p.reshape(W, 4, Z)
        for i in range(4, rows):
            acc = np.zeros((W, Z), np.uint8)
            for j, s in self.graph[i]:
                if j < ks + 4:
                    acc ^= _rot(x[:, j], s)
            x[:, ks + i] = acc # (row i ends on the identity at column ks + i)
        return x.reshape(W, cols*Z)

    def encode(self, bits):
        b = np.asarray(bits).astype(np.uint8)
        m = b[:len(b)//self.kp*self.kp].reshape(-1, self.kp)
        if not len(m):
            return np.zeros(0, bool)
        c = np.zeros((len(m), self.K), np.uint8)
        c[:, :self.kp] = m
        return self.codeword(c)[:, self.index].reshape(-1).astype(bool)

    def codeword_llr(self, llr):
        """(W, E) soft bits to (W, 68 Z) of the codeword: the punctured erased, the filler known, repetitions added"""
        llr = np.atleast_2d(np.asarray(llr, float))
        full = np.zeros((len(llr), self.n))
        np.add.at(full, (slice(None), self.index), llr)
        full[:, self.kp:self.K] = KNOWN
        return full

    def harq(self, parts):
        """One block's K' bits from several transmissions [(E soft bits, rv), ...] (positive = 0), the soft bits added where
        each version's bits sit in the codeword; (bits, converged)"""
        full = np.zeros((1, self.n))
        for llr, rv in parts:
            llr = as_llr(np.asarray(llr), None, 2.0)[:self.E]
            if len(llr) != self.E:
                raise ValueError(f"lifted_ldpc: a transmission is {self.E} soft bits, not {len(llr)}")
            np.add.at(full, (0, self.index_of(rv)), llr)
        full[:, self.kp:self.K] = KNOWN
        cw, converged = self.propagate(full)
        return cw[0, :self.kp], bool(converged[0])

    def _decode(self, bits, soft=None):
        llr = as_llr(np.asarray(bits), soft, 2.0)
        llr = llr[:len(llr)//self.E*self.E].reshape(-1, self.E)
        if not len(llr):
            return np.zeros(0, bool), np.zeros(0, int)
        cw, converged = self.propagate(self.codeword_llr(llr))
        sent = cw[:, self.index]
        return cw[:, :self.kp].reshape(-1), word_errors(llr < 0, sent, converged)
