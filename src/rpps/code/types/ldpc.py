from types import SimpleNamespace

import numpy as np

from ... import _accel, _batcher, _effort
from ...errors import ConfigError
from .code_type import CodeType, register, word_errors, as_llr
from ...math.gf2 import systematic, to_checks
from .sparse import Substitution
from .osd import osd, options
from .. import settings

def gallager(n, wc=3, wr=6, seed=0):
    """Regular (wc, wr) parity-check matrix by Gallager's construction. n must be a multiple of wr"""
    if n % wr:
        raise ValueError(f"n={n} must be a multiple of wr={wr}")
    rng = np.random.default_rng(seed)
    rows = n // wr
    base = np.zeros((rows, n), dtype=bool)
    for r in range(rows):
        base[r, r*wr:(r+1)*wr] = True
    return np.vstack([base] + [base[:, rng.permutation(n)] for _ in range(wc-1)])


def _extra_row(row):
    """A check of a definition's "extra": the codeword positions it sums, each a position or a [first, past the last] range"""
    out = []
    for item in row:
        out += list(range(int(item[0]), int(item[1]))) if isinstance(item, (list, tuple)) else [int(item)]
    return out

def _circulants(entry, z):
    """The shifts of one block of a quasi-cyclic matrix: none (-1, None, []), one, or a list of them added mod 2 (a shift
    listed an even number of times cancels)"""
    if not isinstance(entry, (list, tuple)):
        return [] if entry is None or int(entry) < 0 else [int(entry) % z]
    out = []
    for s in entry:
        if s is None or int(s) < 0:
            raise ValueError(f"shifts {list(entry)}: a block's list holds shifts of 0 and up ([] or -1 is a zero block)")
        s = int(s) % z
        if s in out:
            out.remove(s)
        else:
            out.append(s)
    return out

def qc_checks(base, z):
    """The checks of a quasi-cyclic code: (n, checks) from a base matrix of shifts (an entry s >= 0 is the z x z identity
    shifted right by s: row r of the block has its 1 at column (r + s) % z; -1 or None is a zero block; a list [s1, s2, ...]
    is the sum mod 2 of those shifted identities, several circulants in one block)"""
    z = int(z)
    B = [[_circulants(v, z) for v in row] for row in base]
    nb = len(B[0])
    checks = []
    r = np.arange(z, dtype=np.int64)[:, None]
    for row in B:
        if len(row) != nb:
            raise ValueError("every row of the base matrix has the same number of blocks")
        at = np.array([(j, s) for j, block in enumerate(row) for s in block], dtype=np.int64).reshape(-1, 2) # (the block, its shift)
        cols = at[:, 0]*z + (r + at[:, 1]) % z # (a row of the block a check: its ones, block after block)
        checks.extend(cols)
    return nb*z, checks

_DEVICE_GRAPHS = {} # key -> a code as the GPU's decoder takes it, kept so that its tables there are made once
_LAYERS = {} # (N, M, edges) -> the code's check layers: one colouring per code per process

_PHI_SMALL, _PHI_TOP, _PHI_RES = 0.25, 16.0, 64.0
_PHI_GRID = np.arange(int(_PHI_TOP*_PHI_RES) + 1)/_PHI_RES
_PHI_TABLE = -np.log(np.tanh(0.5*np.maximum(_PHI_GRID, 1e-9)))

def _phi(x):
    """-log(tanh(x/2)), its own inverse: the sum-product check update in the log domain, as the C++ kernel computes it:
    the series -log(x/2) + x^2/24 below 0.25 (x at least 1e-9), a table every 1/64 interpolated linearly up to 16 (error
    under 5e-4), its last value past it"""
    small = np.maximum(x, 1e-9)
    with np.errstate(invalid="ignore"):
        return np.where(x < _PHI_SMALL, -np.log(0.5*small) + small*small/24.0, np.interp(x, _PHI_GRID, _PHI_TABLE))

@register("ldpc")
class ldpc(CodeType):
    """Linear code defined by sparse parity checks, decoded by belief propagation (normalised min-sum or sum-product)

    n: codeword length
    checks: for each parity check, the codeword positions it covers
    k/systematic: the message length, and where the message sits in the codeword: "head", "tail" or a list of
        positions. When omitted both come from GF(2) elimination, which needs a dense H (small codes only).
        With them, a large code is encoded from its sparse checks (rpps.code.types.sparse): no generator matrix is built
    A code that does not send all its bits (punctured, shortened) says so with the "puncture" / "shorten" keys any block
    code takes (rpps.code.types.layout)
    iters/alpha: maximum iterations / min-sum normalisation
    schedule: "layered" (the default: a layer of checks at a time, each codeword stopping once every check holds) or
        "flooding" (every check from the same totals, `iters` iterations: what `flood` gives the blind tools)
    check: the layered schedule's check update, "minsum" (the default: alpha times the smallest other |q|) or
        "sumproduct" (exact: phi of the sum of the others' phi|q|, phi(x) = -log tanh(x/2); about 0.3 dB on DVB-S2 1/2
        in fewer iterations, each dearer). The effort level picks it (rpps._effort: max decodes sum-product);
        flooding is always min-sum
    osd: ordered statistics decoding (rpps.code.types.osd) of the words belief propagation does not converge on, an
        order (1..3) or {"order", "crc", "pad", "margin", "feed"}; with "crc", also of those whose codeword fails it,
        and a word is good only if the CRC (and the margin) holds. Without either test every word it takes comes out as
        decoded: its status then says nothing. "feed" (default 0): first rank the positions by the sum of belief
        propagation's posteriors after 1, 2, .. "feed" flooding iterations, then (the words rejected) by the channel's
        LLRs: needs a test. Short codes only (n at most 4096).
        FT8's (174, 91) with its CRC, BPSK, one word in ten failing at Eb/N0 (77 bits): 3.0 dB by sum-product alone,
        2.5 dB with order 2, 2.15 dB with order 2 and feed 3 (the definition's), 2.0 dB with order 3 and feed 3
    decode() takes hard bits or LLRs (log(P(0)/P(1)), positive means 0) for whole codewords, returns the message.
    decode(x, status=True) also gives each codeword's status: -1 where it did not satisfy every parity check.
    With rpps._native the codewords are decoded on several threads, each stopping as soon as it converges (the
    numpy decoder iterates the whole batch until every codeword has).
    """
    soft = True

    SCHEDULES = ("layered", "flooding")
    schedule = "layered"
    CHECKS = ("minsum", "sumproduct")
    check = "minsum"
    osd = None # The fallback decoder (an `osd` of this code)
    feed = 0   # Flooding iterations whose posteriors rank the fallback's first try

    @classmethod
    def from_config(cls, log, obj):
        code = cls._from_config(log, obj)
        schedule = obj.get("schedule", "layered")
        if schedule not in cls.SCHEDULES:
            raise ValueError(f"ldpc: schedule {schedule!r}, one of {cls.SCHEDULES}")
        code.schedule = schedule
        code.check = cls.check_of(obj)
        if obj.get("osd") is not None:
            keys = obj["osd"]
            if isinstance(keys, dict):
                keys = dict(keys)
                code.feed = int(keys.pop("feed", 0))
            code.osd = osd.from_encoder(log, code, **options(keys))
            if code.feed and code.osd.check is None and code.osd.margin is None:
                raise ValueError("ldpc: osd \"feed\" tries a word twice, which needs a \"crc\" or a \"margin\" to say when")
        return code

    @classmethod
    def check_of(cls, obj):
        """The check update a definition names (default min-sum)"""
        check = obj.get("check", "minsum")
        if check not in cls.CHECKS:
            raise ValueError(f"ldpc: check {check!r}, one of {cls.CHECKS}")
        return check

    @classmethod
    def _from_config(cls, log, obj):
        """Parity checks as dense rows ("h"), sparse lists ("checks" + "n"), a DVB-S2 style address "table", a quasi-cyclic
        matrix of "shifts" lifted by "z" (IEEE 802.11n/ac, 802.16e, 5G NR style: each entry a right shift of the z x z identity,
        -1 or null a zero block; "zeros": codeword positions fixed to 0, "extra": more checks, each a list of positions
        and [first, past the last] ranges: what a matrix of less rank than rows needs to be a code with a systematic
        encoder), or a "gallager" construction"""
        from .ira import ira_checks
        forms = ("shifts", "table", "checks", "h", "gallager")
        if not any(f in obj for f in forms):
            raise ConfigError(f"ldpc: needs its parity checks, one of {', '.join(map(repr, forms))}")
        if ("table" in obj or "checks" in obj) and "shifts" not in obj and "n" not in obj:
            raise ConfigError("ldpc: needs 'n', the codeword bits of its 'table' or 'checks'")
        if "table" in obj and "shifts" not in obj and "k" not in obj:
            raise ConfigError("ldpc: needs 'k', the message bits of its 'table'")
        if "shifts" in obj:
            n, checks = qc_checks(obj["shifts"], obj["z"])
            checks = [*checks, *([int(p)] for p in obj.get("zeros", ())), *map(_extra_row, obj.get("extra", ()))]
            k = obj.get("k", n - len(checks))
            return cls(log, n, checks, k, obj.get("systematic", "head"), obj.get("iters", 50), obj.get("alpha", 0.8))
        if "table" in obj:
            n, checks = obj["n"], ira_checks(obj["n"], obj["k"], obj["table"], obj.get("group", 360), obj.get("m1"))
            code = cls(log, n, checks, obj.get("k"), obj.get("systematic"), obj.get("iters", 50), obj.get("alpha", 0.8))
            if obj.get("systematic") == "head" and obj.get("m1") is None: # The accumulator encodes it directly; elimination would need a dense G
                code._ira = (obj["table"], obj.get("group", 360))
            return code
        elif "checks" in obj:
            n, checks = obj["n"], obj["checks"]
        else:
            h = np.array(obj["h"], dtype=bool) if "h" in obj else gallager(**obj["gallager"])
            n, checks = h.shape[1], to_checks(h)
        return cls(log, n, checks, obj.get("k"), obj.get("systematic"), obj.get("iters", 50), obj.get("alpha", 0.8))

    def __init__(self, log, n, checks, k=None, systematic_pos=None, iters=50, alpha=0.8):
        self.n = n
        self.checks = [np.asarray(c, dtype=np.int64) for c in checks]
        self._G = None
        if systematic_pos is None and k is None:
            self._G, info = systematic(self.dense())
            k = len(info)
        elif isinstance(systematic_pos, str):
            info = np.arange(k) if systematic_pos == "head" else np.arange(n-k, n)
        elif systematic_pos is None:
            raise ValueError("k needs `systematic` (head, tail or positions), or neither")
        else:
            info = np.asarray(systematic_pos, dtype=np.int64)
            k = len(info)
        self.info = info
        super().__init__(log, None, k, n)
        self.iters = iters
        self.alpha = alpha

        M = len(self.checks)
        self.M, self.N = M, n
        deg = np.array([len(c) for c in self.checks])
        self.deg = deg.astype(np.int64)
        self.var = np.concatenate(self.checks) # Edges, grouped by check
        self.dmax = int(deg.max())
        self.cstart = np.concatenate(([0], np.cumsum(deg)[:-1]))
        self.slot = np.full((M, self.dmax), -1, dtype=np.int64) # Edge index per (check, slot)
        for d in range(self.dmax):
            ok = deg > d
            self.slot[ok, d] = self.cstart[ok] + d
        self.valid = self.slot >= 0

    def dense(self):
        H = np.zeros((len(self.checks), self.n), dtype=bool)
        if self.checks:
            H[np.repeat(np.arange(len(self.checks)), [len(c) for c in self.checks]), np.concatenate(self.checks)] = True
        return H

    @property
    def H(self):
        return self.dense()

    @property
    def G(self):
        if self._G is None:
            self._G, _ = systematic(self.dense())
            if len(self._G) != self.num or not np.array_equal(np.sort(_), np.sort(self.info)):
                raise ValueError("Message positions in the definition do not match the checks")
        return self._G

    _ira = None # (address table, group) of a code built from a DVB-S2 style table: encoded by its accumulator
    _sparse = None # The substitution encoder of a large code, built at its first encode

    def encode(self, bits):
        bits = np.asarray(bits).astype(np.uint8)
        pad = (-len(bits)) % self.num
        if pad:
            bits = np.append(bits, np.zeros(pad, dtype=np.uint8))
        if self._ira is not None:
            from .ira import ira_encode
            return ira_encode(bits, self.n, self.num, *self._ira)
        u = bits.reshape(-1, self.num)
        if self._G is None and (self.N - self.num)*self.N > settings.ldpc.DENSE:
            sparse = self._sparse
            if sparse is None:
                if len(self.info) != self.num:
                    raise ValueError("Message positions in the definition do not match k")
                sparse = self._sparse = Substitution(self.N, self.checks, self.info)
            return sparse.encode(u).reshape(-1)
        if self._G is None and not isinstance(self.info, str):
            G, info = systematic(self.dense())
            # Re-express so the message lands where the definition says it does
            if not np.array_equal(info, self.info):
                G = self._reposition(G, info)
            self._G = G
        return ((u @ self._G.astype(np.uint8)) % 2).reshape(-1).astype(bool)

    def _reposition(self, G, info):
        """Row-reduce G so its identity columns are self.info"""
        G = G.astype(np.uint8)
        sub = G[:, self.info]
        # Solve sub @ X = I over GF(2)
        K = len(self.info)
        A = np.concatenate((sub, np.eye(K, dtype=np.uint8)), axis=1)
        for c in range(K):
            piv = np.nonzero(A[c:, c])[0]
            if len(piv) == 0:
                raise ValueError("Message positions are not an information set of this code")
            piv = piv[0] + c
            A[[c, piv]] = A[[piv, c]]
            rows = np.nonzero(A[:, c])[0]
            rows = rows[rows != c]
            A[rows] ^= A[c]
        return ((A[:, K:] @ G) % 2).astype(bool)

    def syndrome(self, words, checks=None):
        """Parity check failures for words (B, N), without a dense H: (B, M), or (B, checks) for only the first `checks`"""
        w = np.asarray(words, dtype=np.uint8)
        if checks is None or checks >= self.M:
            var, start = self.var, self.cstart
        else:
            start = self.cstart[:checks]
            var = self.var[:int(self.cstart[checks])]
        return (np.add.reduceat(w[:, var], start, axis=1) % 2).astype(np.uint8)

    def decode_codewords(self, llr):
        """Min-sum on (B, N) LLRs: hard decisions (B, N) and which codewords satisfied every check (B,)"""
        return self.propagate(llr)

    def layers(self):
        """The checks in layers that share no variable (greedy colouring, rows in order), computed once per code: the layered
        schedule updates a layer at a time, each layer seeing what the ones before it found"""
        key = (self.N, self.M, hash(self.var.tobytes()), hash(self.deg.tobytes()))
        if key not in _LAYERS:
            if len(_LAYERS) >= settings.ldpc.LAYERS:
                _LAYERS.clear()
            used, rows = [], []
            for r, c in enumerate(self.checks):
                vs = set(c.tolist())
                for u, lst in zip(used, rows):
                    if not (u & vs):
                        u |= vs
                        lst.append(r)
                        break
                else:
                    used.append(vs)
                    rows.append([r])
            _LAYERS[key] = [np.array(l, dtype=np.int64) for l in rows]
        return _LAYERS[key]

    def flood(self, llr, iters=None):
        """Flooding normalized min-sum on (B, N) LLRs for `iters` iterations (default the code's), every check from the same
        totals: the a-posteriori LLRs (B, N), what the checks say about each bit. The C++ kernel ldpc_flood runs the same loop
        (this is its reference)"""
        iters = self.iters if iters is None else int(iters)
        llr = np.asarray(llr, dtype=np.float64)
        idx = np.where(self.valid, self.var[np.maximum(self.slot, 0)], 0)
        if _accel.native is not None:
            return _accel.native.ldpc_flood(np.ascontiguousarray(llr), np.ascontiguousarray(idx), self.deg, iters, float(self.alpha))
        B, dmax, valid, alpha = len(llr), self.dmax, self.valid, self.alpha
        msg = np.zeros((B, self.M, dmax))
        total = llr.copy()
        flat = idx[valid]
        for _ in range(iters):
            q = total[:, idx] - msg # (B, c, dmax): variable to check, without the check's own message
            a = np.where(valid[None], np.abs(q), np.inf)
            neg = (q < 0) & valid[None]
            sgn = np.where(neg.sum(axis=2, keepdims=True) % 2 == 1, -1.0, 1.0)*np.where(neg, -1.0, 1.0)
            i1 = np.argmin(a, axis=2)[..., None]
            m1 = np.take_along_axis(a, i1, axis=2)
            a2 = a.copy()
            np.put_along_axis(a2, i1, np.inf, axis=2)
            m2 = a2.min(axis=2, keepdims=True)
            m2 = np.where(np.isinf(m2), m1, m2)
            msg = np.where(valid[None], alpha*sgn*np.where(np.arange(dmax)[None, None, :] == i1, m2, m1), 0.0)
            total = llr.copy()
            np.add.at(total.T, flat, msg[:, valid].T)
        return total

    def propagate(self, llr):
        """Belief propagation by the code's schedule: (hard decisions (B, N), converged (B,))"""
        if self.schedule == "flooding":
            total = self.flood(llr, _effort.scale("iters", self.iters))
            return total < 0, ~self.syndrome(total < 0).any(axis=1)
        return self.layered(llr)

    def layered(self, llr):
        """Layered belief propagation on (B, N) LLRs, normalized min-sum or sum-product (`check`, as the effort level says):
        (hard decisions (B, N), converged (B,)). Each codeword stops when every check holds. Layered (a layer of checks at
        a time, the variables updated after each) converges in about half the iterations of flooding: at Eb/N0 0.9 dB
        (DVB-S2 1/2 normal frame) 50 layered iterations decode what 100 flooding did. Keeps nothing on the code, so
        threads can share it"""
        layers = self.layers()
        iters = _effort.scale("iters", self.iters)
        sp = _effort.choice("check", self.check) == "sumproduct"
        if ((batcher := _batcher.current()) is not None and batcher.gpu is not None and not sp and len(llr)
                and self.N >= settings.gpu.LDPC_MIN_N):
            return self._together(batcher, llr, layers, iters)
        if _accel.native is not None:
            args = (np.ascontiguousarray(llr, dtype=np.float64), self.var, self.cstart.astype(np.int64), self.deg, np.concatenate(layers), iters)
            return _accel.native.ldpc_sumproduct(*args) if sp else _accel.native.ldpc_minsum(*args, float(self.alpha))
        total = np.array(llr, dtype=np.float64) # (B, N): the a-posteriori values
        r = np.zeros((total.shape[0], len(self.var))) # check to variable messages, per edge
        done = np.zeros(total.shape[0], dtype=bool)
        cols = np.arange(self.dmax)
        for _ in range(iters):
            act = np.nonzero(~done)[0] # (a codeword that has converged stops, as in the C++ decoder)
            if not len(act):
                break
            t, rr = total[act], r[act]
            for rows in layers:
                ok = self.valid[rows]
                e = np.where(ok, self.slot[rows], 0) # (rows, dmax) edges
                q = np.where(ok[None], t[:, self.var[e]] - rr[:, e], np.inf) # variable to check, without this check's own
                a = np.abs(q)
                neg = (q < 0) & ok[None]
                sgn = np.where(neg.sum(axis=2, keepdims=True) % 2 == 1, -1.0, 1.0)*np.where(neg, -1.0, 1.0)
                if sp:
                    p = np.where(ok[None], _phi(a), 0.0)
                    new = sgn*_phi(p.sum(axis=2, keepdims=True) - p)
                else:
                    i1 = np.argmin(a, axis=2)
                    m1 = np.take_along_axis(a, i1[..., None], axis=2)
                    a2 = a.copy()
                    np.put_along_axis(a2, i1[..., None], np.inf, axis=2)
                    m2 = a2.min(axis=2, keepdims=True)
                    new = self.alpha*sgn*np.where(cols[None, None, :] == i1[..., None], m2, m1)
                ev = e[ok]
                rr[:, ev] = new[:, ok]
                t[:, self.var[ev]] = q[:, ok] + new[:, ok]
            total[act], r[act] = t, rr
            done[act] = ~self.syndrome(t < 0).any(axis=1)
        return total < 0, done

    def _together(self, batcher, llr, layers, iters):
        """`layered` as one of a batcher's tasks with a GPU: the words every task has of this code decoded there as one
        batch (float32, so not bit for bit the host's where a word fails)"""
        key = ("ldpc", self.N, self.M, hash(self.var.tobytes()), hash(self.deg.tobytes()), iters, float(self.alpha))
        graph = _DEVICE_GRAPHS.get(key)
        if graph is None:
            if len(_DEVICE_GRAPHS) >= settings.ldpc.LAYERS:
                _DEVICE_GRAPHS.clear()
            # (the whole codewords back, not the message's bits alone)
            graph = _DEVICE_GRAPHS[key] = SimpleNamespace(var=self.var, cstart=self.cstart, deg=self.deg, M=self.M,
                                                          alpha=self.alpha, info=np.arange(self.N), layers=lambda: layers)

        return batcher.together(key, lambda x: batcher.gpu.ldpc(graph, x, iters), (np.asarray(llr, np.float32),),
                                patience=settings.gpu.PATIENCE)

    def decode_words(self, bits, soft=None):
        """The whole codewords chosen, not only their messages: (LLRs (B, N) as decoded, hard decisions (B, N),
        converged (B,))"""
        llr = as_llr(bits, soft, 2.0)
        llr = llr[:len(llr)//self.N*self.N].reshape(-1, self.N)
        cw, converged = self.propagate(llr)
        if self.osd is not None and len(llr):
            cw, converged = self._fallback(llr, cw, converged)
        return llr, cw, converged

    def _fallback(self, llr, cw, converged):
        """Ordered statistics decoding of the words belief propagation left unsolved (or solved against the CRC): those it
        accepts replace belief propagation's"""
        if self.osd.check is not None:
            converged = converged & self.osd.check(cw[:, self.info])
        left = np.nonzero(~converged)[0]
        if not len(left):
            return cw, converged
        cw, converged = np.array(cw, dtype=bool), converged.copy()
        rankings = [None]
        if self.feed:
            rankings.insert(0, sum(self.flood(llr[left], i) for i in range(1, self.feed + 1)))
        at = np.arange(len(left))
        for ranking in rankings:
            words, ok = self.osd.decode_codewords(llr[left[at]], None if ranking is None else ranking[at])
            cw[left[at][ok]] = words[ok]
            converged[left[at][ok]] = True
            at = at[~ok]
            if not len(at):
                break
        return cw, converged

    def _decode(self, bits, soft=None):
        llr, cw, converged = self.decode_words(bits, soft)
        return cw[:, self.info].reshape(-1), word_errors(llr < 0, cw, converged)
