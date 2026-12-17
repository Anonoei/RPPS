import numpy as np

from ... import _effort
from .code_type import CodeType, register
from ... import _strings
_s = _strings.of(__name__)

@register("product")
class product(CodeType):
    """Product code (block product turbo code, BPTC): message in a k2 x k1 matrix, every row encoded with the row
    code (n1, k1), then every column (parity columns too) with the column code (n2, k2); sent row by row

        rows, cols: the two block codes, as references to block definitions ("hamming/dmr_15_11") or definitions
        axes: instead of rows and cols, two or more codes, the one along contiguous bits first: three make a
            three-dimensional code, whose message is a k3 x k2 x k1 array
        reserved: zero bits at the start of the message area (DMR: R(2..0)); the message is k1 k2 - reserved bits
        lead: zero bits sent before the matrix (DMR: R(3)), so n = lead + n1 n2
        shorten: bits at the start of the array that are zero and not sent (a shortened product code): message bits, and
            the checks of rows that hold nothing else. The message is that many bits shorter, less the checks among them
        offset: a fixed word XOR'd onto every codeword (a coset of the product code: parity bits sent inverted, fill), as
            a hex string of n bits, the lead first then the matrix row by row; decoding takes it off first
        iters: decoding rounds of all columns then all rows (hard decisions, each code's own syndrome decoder)
        chase: decode soft instead, as a turbo product code (Pyndiah, "Near-optimum decoding of product codes: block turbo
            codes", IEEE Trans. Commun. 1998): each row and column by Chase-II over its `chase` least reliable bits (2^chase
            test patterns through the component's algebraic decoder, the candidate nearest the input chosen). The channel
            LLRs are normalized to mean |R| = 1; the extrinsic information W of a bit is the metric difference to the best
            candidate that disagrees with the decision on it, minus the input, or beta times the decision when no candidate
            disagrees; W is normalized to mean 1 and the next half iteration decodes R + alpha W (ALPHA and BETA per half
            iteration). A row whose test patterns all fail keeps its hard decision. `iters` rounds, stopping early on
            a word whose rows and columns are all codewords
    After a decode `errors` is the bits corrected per word, -1 where a row or column still fails its check.
    """
    # Per half iteration, the last repeated. ALPHA is Pyndiah's ramp held at 0.5 (as AFF3CT): rising on to his 1.0 makes
    # words that fail diverge past 4 iterations (tools/bench_fec.py). The first half iteration has no extrinsic yet.
    ALPHA = (0.0, 0.2, 0.3, 0.5) # Weight of the extrinsic in the next decoder input
    BETA = (0.2, 0.4, 0.6, 0.8, 1.0) # Extrinsic of a bit with no competing candidate (mean |W| is 1)
    BATCH = 32 # Words decoded together
    own_keys = ("shorten",) # Bits of the array, not the first message bits of a systematic word
    @classmethod
    def from_config(cls, log, obj):
        axes = obj.get("axes")
        if (axes is None) == ("rows" not in obj) or ("rows" in obj) != ("cols" in obj):
            raise ValueError(_s.product_rows_and_cols_or_axes())
        rows, cols = (None, None) if axes else (_code_obj(obj["rows"]), _code_obj(obj["cols"]))
        return cls(log, rows, cols, obj.get("reserved", 0), obj.get("lead", 0),
                   obj.get("iters", 4), obj.get("offset"), obj.get("chase"), obj.get("axes"), obj.get("shorten", 0))

    def __init__(self, log, rows=None, cols=None, reserved=0, lead=0, iters=4, offset=None, chase=None, axes=None, shorten=0):
        self.chase = None if chase is None else int(chase)
        self.soft = self.chase is not None
        self.axes = [rows, cols] if axes is None else [_code_obj(a) for a in axes] # Coding objects, contiguous axis first
        if len(self.axes) < 2:
            raise ValueError(_s.product_axes_need_two_or_more(len_axes=len(self.axes)))
        self.ks = tuple(c.encoder.num for c in reversed(self.axes)) # Shape of the message array, slowest axis first
        self.ns = tuple(c.encoder.den for c in reversed(self.axes)) # ... and of the coded one
        self.reserved, self.lead, self.iters, self.shorten = int(reserved), int(lead), int(iters), int(shorten)
        size = int(np.prod(self.ns))
        if not 0 <= self.shorten < size:
            raise ValueError(_s.product_can_t_shorten_an_array(size=size, shorten=self.shorten))
        info = np.zeros(self.ns, bool)
        info[tuple(slice(0, k) for k in self.ks)] = True
        info = info.reshape(-1)
        held = np.ones(int(np.prod(self.ks)), bool) # The message array's bits that carry the message
        held[:int(info[:self.shorten].sum())] = False
        rest = np.flatnonzero(held)[:self.reserved]
        held[rest] = False
        self.held = held
        super().__init__(log, None, int(held.sum()), self.lead + size - self.shorten)
        if self.shorten:
            probe = self._array(np.random.default_rng(0).integers(0, 2, (8, self.num)).astype(np.uint8))
            if probe.reshape(8, -1)[:, :self.shorten].any():
                raise ValueError(_s.product_the_first_bits_of_the(shorten=self.shorten))
        self.offset = None if offset is None else _bits_of_hex(offset, self.den)

    @staticmethod
    def _along(a, axis, fn):
        """fn over the lines of `a` (words, *shape) along `axis`, given and returned as rows"""
        m = np.moveaxis(a, axis, -1)
        out = fn(m.reshape(-1, m.shape[-1]))
        return np.moveaxis(out.reshape(*m.shape[:-1], -1), -1, axis)

    def _array(self, messages):
        """The coded arrays (words, *ns) of messages (words, num)"""
        a = np.zeros((len(messages), len(self.held)), np.uint8)
        a[:, self.held] = messages
        a = a.reshape(len(messages), *self.ks)
        for i, coder in enumerate(self.axes):
            enc = lambda rows, c=coder: c.encoder.encode(rows.reshape(-1)).reshape(len(rows), -1).astype(np.uint8)
            a = self._along(a, a.ndim - 1 - i, enc)
        return a

    def _message(self, M):
        """The message bits of one coded array"""
        return M[tuple(slice(0, k) for k in self.ks)].reshape(-1)[self.held]

    def encode(self, bits):
        b = np.asarray(bits).astype(np.uint8)
        m = b[:len(b)//self.num*self.num].reshape(-1, self.num)
        if not len(m):
            return np.zeros(0, bool)
        full = self._array(m).reshape(len(m), -1)[:, self.shorten:]
        words = np.concatenate((np.zeros((len(m), self.lead), np.uint8), full), axis=1)
        if self.offset is not None:
            words = words ^ self.offset
        return words.reshape(-1).astype(bool)

    def _fix(self, coder, words, n, k):
        """Decode each word (rows of `words`, n bits) with the code's hard decoder; returns words corrected and statuses"""
        dec = coder.decoder
        msg, st = dec.decode(words.reshape(-1), status=True)
        msg = msg.reshape(len(words), k).astype(np.uint8)
        fixed = coder.encoder.encode(msg.reshape(-1)).reshape(len(words), n).astype(np.uint8)
        ok = st >= 0
        words = words.copy()
        words[ok] = fixed[ok] # A failed word is left as received
        return words, st

    def _chase(self, coder, R, n, k):
        """Chase-II on the rows of R (rows, n), normalized LLRs: decisions D (rows, n), their signs sD (+1 for a 0), the
        metric of each decision mD (rows,) and of the best competitor per bit mC (rows, n; inf where none). A row whose
        test patterns all fail the algebraic decoder keeps its hard decision, with no competitor on any bit"""
        p = min(_effort.shift("chase", self.chase), n)
        rows = len(R)
        y = (R < 0).astype(np.uint8)
        weak = np.argsort(np.abs(R), axis=1)[:, :p] # (rows, p)
        pats = ((np.arange(1 << p)[:, None] >> np.arange(p)) & 1).astype(np.uint8) # (T, p)
        T = len(pats)
        cand = np.repeat(y[:, None, :], T, axis=1) # (rows, T, n)
        flip = np.zeros((rows, T, n), np.uint8)
        np.put_along_axis(flip, np.broadcast_to(weak[:, None, :], (rows, T, p)), np.broadcast_to(pats[None], (rows, T, p)), axis=2)
        cand ^= flip
        msg, st = coder.decoder.decode(cand.reshape(-1), status=True)
        msg = msg.reshape(rows*T, k).astype(np.uint8)
        ok = (np.asarray(st) >= 0).reshape(rows, T)
        cw = coder.encoder.encode(msg.reshape(-1)).reshape(rows, T, n).astype(np.uint8)
        metric = (np.abs(R)[:, None, :]*(cw != y[:, None, :])).sum(axis=2) # correlation discrepancy to the input
        metric = np.where(ok, metric, np.inf)
        best = np.argmin(metric, axis=1)
        idx = np.arange(rows)
        D = cw[idx, best] # (rows, n) decisions
        mD = metric[idx, best]
        failed = ~ok.any(axis=1)
        D[failed] = y[failed]
        sD = 1.0 - 2.0*D
        differs = cw != D[:, None, :] # (rows, T, n): candidate disagrees with the decision on the bit
        mC = np.where(differs, metric[:, :, None], np.inf).min(axis=1) # best competitor per bit
        mC[failed] = np.inf
        return D, sD, mD, mC

    def _soft(self, L):
        """Turbo decoding of words' LLRs (words, *ns): the decided arrays (words, *ns)"""
        L = np.asarray(L, dtype=np.float64)
        nw = len(L)
        every = tuple(range(1, L.ndim))
        col = (-1,) + (1,)*len(self.ns)
        sent = np.arange(int(np.prod(self.ns))) >= self.shorten
        flat = np.abs(L.reshape(nw, -1)[:, sent])
        R = L/np.maximum(flat.mean(axis=1).reshape(col), 1e-30) # Channel input normalized: mean |R| = 1 over the bits sent
        Wx = np.zeros_like(R)
        M = (L < 0).astype(np.uint8)
        act = np.arange(nw) # Words still decoding
        half = 0
        D = None
        for _ in range(_effort.scale("iters", self.iters)):
            for axis in range(1, L.ndim): # The slowest axis first: columns, then rows
                coder = self.axes[L.ndim - 1 - axis]
                n, k = coder.encoder.den, coder.encoder.num
                a = self.ALPHA[min(half, len(self.ALPHA) - 1)]
                b = self.BETA[min(half, len(self.BETA) - 1)]
                inp = R[act] + a*Wx[act]
                lines = np.moveaxis(inp, axis, -1)
                D, sD, mD, mC = self._chase(coder, lines.reshape(-1, n), n, k)
                D, sD, mC = (np.moveaxis(v.reshape(lines.shape), -1, axis) for v in (D, sD, mC))
                mD = np.moveaxis(mD.reshape(*lines.shape[:-1], 1), -1, axis)
                # Extrinsic (Pyndiah): from the best competitor, soft output minus input; without one, beta times the decision
                w = np.where(np.isfinite(mC), (mC - mD)*sD - inp, b*sD)
                if self.shorten: # A bit not sent is known: no extrinsic, and out of the mean
                    w.reshape(len(act), -1)[:, :self.shorten] = 0
                    mean = np.abs(w.reshape(len(act), -1)[:, self.shorten:]).mean(axis=1).reshape(col)
                else:
                    mean = np.abs(w).mean(axis=every, keepdims=True)
                Wx[act] = w/np.maximum(mean, 1e-30) # Normalized: mean |W| = 1
                half += 1
            M[act] = D
            done = np.array([self._clean(m) for m in D], bool)
            act = act[~done]
            if len(act) == 0:
                break
        return M

    def _decode(self, bits, soft=None):
        x = np.asarray(bits)
        if self.chase is not None and x.dtype.kind == "f" and soft is not False:
            return self._decode_soft(x)
        if soft or (soft is None and x.dtype.kind == "f"):
            x = x < 0
        x = x.astype(np.uint8)
        out, errs = [], []
        for w in x[:len(x)//self.den*self.den].reshape(-1, self.den):
            if self.offset is not None:
                w = w ^ self.offset
            M = np.concatenate((np.zeros(self.shorten, np.uint8), w[self.lead:])).reshape(self.ns)
            first = M.copy()
            for _ in range(_effort.scale("iters", self.iters)):
                settled = True
                for axis in range(len(self.ns)): # The slowest axis first
                    coder, seen = self.axes[len(self.ns) - 1 - axis], []
                    def fix(rows, coder=coder, seen=seen):
                        fixed, st = self._fix(coder, rows.copy(), coder.encoder.den, coder.encoder.num)
                        seen.append(st)
                        return fixed
                    M = self._along(M[None], axis + 1, fix)[0]
                    st = np.asarray(seen[0])
                    settled &= bool((st == 0).all())
                if settled:
                    break
            good = self._clean(M)
            errs.append(int(np.count_nonzero(M != first)) if good else -1)
            out.append(self._message(M))
        return (np.concatenate(out).astype(bool) if out else np.zeros(0, bool)), np.array(errs, dtype=int)

    def _decode_soft(self, x):
        x = np.asarray(x, dtype=np.float64)
        nw = len(x)//self.den
        w = x[:nw*self.den].reshape(nw, self.den)
        if self.offset is not None:
            w = np.where(self.offset == 1, -w, w)
        L = w[:, self.lead:]
        if self.shorten: # The bits not sent are zeros, known better than any received
            known = 4*np.abs(L).max(axis=1, initial=1.0, keepdims=True)
            L = np.concatenate((np.repeat(known, self.shorten, axis=1), L), axis=1)
        L = L.reshape(nw, *self.ns)
        out, errs = [], []
        for s0 in range(0, nw, self.BATCH):
            for Lw, M in zip(L[s0:s0 + self.BATCH], self._soft(L[s0:s0 + self.BATCH])):
                ok = self._clean(M) and not M.reshape(-1)[:self.shorten].any()
                errs.append(int(np.count_nonzero(M != (Lw < 0))) if ok else -1)
                out.append(self._message(M))
        return (np.concatenate(out).astype(bool) if out else np.zeros(0, bool)), np.array(errs, dtype=int)

    def _clean(self, M):
        """Every line along every axis is a codeword"""
        info = M[tuple(slice(0, k) for k in self.ks)]
        a = info[None]
        for i, coder in enumerate(self.axes):
            enc = lambda rows, c=coder: c.encoder.encode(rows.reshape(-1)).reshape(len(rows), -1).astype(np.uint8)
            a = self._along(a, a.ndim - 1 - i, enc)
        return np.array_equal(a[0], M)

def _bits_of_hex(text, n):
    """n bits from a hex string, most significant first (the string may hold a few padding bits at its end)"""
    raw = np.unpackbits(np.frombuffer(bytes.fromhex(text), dtype=np.uint8))
    if len(raw) < n:
        raise ValueError(_s.offset_bits_for_a_word_of(len_raw=len(raw), n=n))
    return raw[:n].astype(np.uint8)

def _code_obj(ref):
    """A block code from a reference ("hamming/dmr_15_11") or a definition, decoded by syndrome table"""
    from .. import serial
    if isinstance(ref, str):
        return serial.load(f"block/{ref}", decoder="syndrome")
    return serial.init("product_part", {"base": "block", **ref}, "syndrome")
