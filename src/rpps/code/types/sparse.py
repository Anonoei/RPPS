"""Systematic encoding from sparse parity checks, without a generator matrix (what large LDPC codes need)"""
import heapq

import numpy as np

from ... import _strings
from ...math.gf2 import eliminate_packed, pack_rows, unpack_rows
from .. import settings

_s = _strings.of(__name__)

def _segments(checks, rows):
    """(every variable of the checks `rows` one after the other, where each check starts)"""
    parts = [checks[r] for r in rows]
    start = np.cumsum([0] + [len(p) for p in parts[:-1]])
    return (np.concatenate(parts) if parts else np.zeros(0, np.int64)), start.astype(np.int64)

class Substitution:
    """The systematic encoder of a code of n bits given by sparse checks, its message at the positions `info`
    (Richardson-Urbanke style approximate triangulation, found greedily from any matrix):

    A check with one unknown parity bit gives that bit; where every open check has two or more, one of its bits is
    guessed. The g guessed bits are then solved from the checks no bit used (a g x g system, inverted once, bit-packed:
    g^2/8 bytes, where a generator matrix takes k n), and the substitution is run again with them. Memory is the checks
    and that inverse; an AR4JA code of 16384 message bits needs a few MB. A ValueError when the checks do not determine
    the parity bits from the message (`info` is not an information set)"""
    def __init__(self, n, checks, info):
        checks = [np.asarray(c, dtype=np.int64) for c in checks]
        self.n = int(n)
        self.info = np.asarray(info, dtype=np.int64)
        unknown = np.ones(self.n, dtype=bool)
        unknown[self.info] = False
        flags = unknown.tolist()
        lists = [c.tolist() for c in checks]
        touching = [[] for _ in range(self.n)]
        count = [0]*len(lists)
        for r, c in enumerate(lists):
            for v in c:
                if flags[v]:
                    touching[v].append(r)
                    count[r] += 1
        heap = [(d, r) for r, d in enumerate(count) if d]
        heapq.heapify(heap)
        used = [False]*len(lists)
        level = [0]*self.n
        steps = [] # (level, bit, the check that gives it)
        guess = []
        left = int(unknown.sum())

        def known(v):
            nonlocal left
            flags[v] = False
            left -= 1
            for r in touching[v]:
                count[r] -= 1
                if count[r] and not used[r]:
                    heapq.heappush(heap, (count[r], r))

        while left and heap:
            d, r = heapq.heappop(heap)
            if used[r] or d != count[r]: # (an old entry)
                continue
            open_ = [v for v in lists[r] if flags[v]]
            if d == 1:
                v = open_[0]
                used[r] = True
                level[v] = 1 + max((level[u] for u in lists[r] if u != v), default=0)
                steps.append((level[v], v, r))
                known(v)
            else:
                v = max(open_, key=lambda u: len(touching[u])) # The bit in the most checks opens the most
                guess.append(v)
                known(v)
                if count[r]:
                    heapq.heappush(heap, (count[r], r))
        guess += [v for v in range(self.n) if flags[v]] # (bits in no check: nothing determines them)
        self.guess = np.array(guess, dtype=np.int64)
        by_level = {}
        for lv, v, r in steps:
            by_level.setdefault(lv, []).append((v, r))
        # A level's bits depend only on earlier levels: each level in one operation
        self.levels = [(np.array([v for v, _ in by_level[lv]], dtype=np.int64), *_segments(checks, [r for _, r in by_level[lv]]))
                       for lv in sorted(by_level)]
        rest = [r for r in range(len(lists)) if not used[r] and len(lists[r])]
        self.rest = _segments(checks, rest) if rest else None
        self.solve = self._invert()
        if self.rest is not None and len(rest) > len(self.guess): # Redundant checks: they must hold for any message
            rng = np.random.default_rng(0)
            c = self.encode(rng.integers(0, 2, (settings.sparse.CHUNK, len(self.info))))
            if self._open(c.T.astype(np.uint8)).any():
                raise ValueError(_s.message_positions_are_not_an_information())

    def _run(self, values):
        """Fill in every level of `values` (n, columns), whose message and guessed rows are set and the rest 0"""
        for bits, var, start in self.levels:
            values[bits] ^= np.bitwise_xor.reduceat(values[var], start, axis=0)
        return values

    def _open(self, values):
        """The parity of each check no bit used"""
        var, start = self.rest
        return np.bitwise_xor.reduceat(values[var], start, axis=0)

    def _invert(self):
        """What the guessed bits are from the open checks' parities: row c (packed bits) is added when check c fails"""
        g = len(self.guess)
        if not g:
            return None
        words = (g + 63)//64
        v = np.zeros((self.n, words), dtype=np.uint64) # Each bit as a function of the g guesses (column j: guess j)
        j = np.arange(g)
        v[self.guess, j//64] = np.left_shift(np.uint64(1), (63 - j % 64).astype(np.uint64))
        if self.rest is None:
            raise ValueError(_s.message_positions_are_not_an_information())
        A = self._open(self._run(v))
        r = len(A)
        M = np.ascontiguousarray(np.concatenate((A, pack_rows(np.eye(r, dtype=np.uint8))), axis=1))
        if len(eliminate_packed(M, g)) < g:
            raise ValueError(_s.message_positions_are_not_an_information())
        left = unpack_rows(M[:g, words:], r) # (g, r): the left inverse of A
        return pack_rows(left.T)

    def encode(self, u):
        """Codewords (W, n) bool of messages (W, k)"""
        u = np.asarray(u, dtype=np.uint8).reshape(-1, len(self.info))
        out = np.zeros((len(u), self.n), dtype=bool)
        for a in range(0, len(u), settings.sparse.CHUNK):
            m = u[a:a + settings.sparse.CHUNK].T
            values = np.zeros((self.n, m.shape[1]), dtype=np.uint8)
            values[self.info] = m
            self._run(values)
            if self.solve is not None:
                fails = self._open(values).astype(bool)
                found = np.stack([np.bitwise_xor.reduce(self.solve[fails[:, w]], axis=0) for w in range(m.shape[1])])
                values[:] = 0
                values[self.info] = m
                values[self.guess] = unpack_rows(found, len(self.guess)).T
                self._run(values)
            out[a:a + settings.sparse.CHUNK] = values.T.astype(bool)
        return out
