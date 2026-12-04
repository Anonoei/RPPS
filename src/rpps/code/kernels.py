"""Batch kernels of the code operators: `BlockDecode` of a block code or interleaver, `XorMask` of an additive scrambler

Checked row for row against the operator run frame by frame (tests/unit/parallel/test_batch_kernels.py). `LdpcDecode` and
`BchDecode` hand their work to a GPU backend (rpps._gpu) when a run is given one
"""
import numpy as np

from ..base.data import Digital, Mod
from ..base.kernel import Form, Kernel
from ..base.types import dtype, Rep
from ..errors import RPPSError
from . import settings
from .types.layout import KNOWN


class BlockDecode(Kernel):
    """A decoder or deinterleaver of whole blocks, over a batch: the frames' blocks go through the coder in one call (a block code's
    decoder already runs its codewords on several threads, so a batch is more of them at once, not more calls). Each block is
    independent of the others, so a row comes out as it would alone. A frame is whole blocks; items past the last block are
    dropped and reported, as the operator does at the end of a flushed stream.

    coder: what the operator decodes with (`decode(bits or LLRs) -> bits or LLRs`, any number of blocks); block: items a
    block takes in; soft: it takes LLRs when it is given them"""
    def __init__(self, coder, block, soft, category, rep, name="block"):
        self.coder, self.block, self.soft, self.category, self.rep = coder, int(block), bool(soft), category, rep
        self.name = f"decode:{name}"

    def shape(self, n_in):
        return None # a code says how many items a block gives, not every coder how its input and output relate

    def _whole(self, b, block):
        """The items of a row in whole blocks; the rest is noted on every good row"""
        L = b.x.shape[1]
        used = L//block*block
        if used < L:
            for i in range(len(b)):
                if not b.bad[i]:
                    b.notes.setdefault(i, []).append({"what": "cut short", "items": int(L - used),
                                                      "at": int(b.pos[i] + b.n_in)})
        return used

    def _bits(self, b, y):
        """`b` holding the decoded bits `y`"""
        b.x = y
        b.form = Form(Digital, self.category, dtype.BITS, self.rep, *b.form[4:])
        return b

    def _in(self, b, X):
        f = b.form
        if f.dt == dtype.LLR:
            return X if (self.soft and issubclass(f.cls, Mod)) else X < 0
        return X.astype(bool)

    def run(self, b, gpu=None):
        N = len(b)
        used = self._whole(b, self.block)
        if used == 0:
            return self._bits(b, np.zeros((N, 0), dtype=bool))
        x = self._in(b, b.x[:, :used])
        try:
            y, errs = self.coder.decode(x.reshape(-1), status=True)
            y = np.asarray(y).reshape(N, -1)
        except RPPSError: # one frame's block was bad: find which, the others go on
            rows = []
            for i in range(N):
                try:
                    rows.append(np.asarray(self.coder.decode(x[i])).reshape(-1))
                except RPPSError as e:
                    b.fail(i, f"{type(e).__name__}: {e}")
                    rows.append(None)
            ok = next((r for r in rows if r is not None), None)
            if ok is None:
                b.x = np.zeros((N, 0), dtype=bool)
                return b
            y = np.zeros((N, len(ok)), dtype=ok.dtype)
            for i, r in enumerate(rows):
                if r is not None:
                    y[i] = r
            errs = None # (decoded row by row: no verdict per codeword)
        soft = y.dtype.kind == "f"
        b.x = y
        b.form = Form(Mod if soft else Digital, self.category, dtype.LLR if soft else dtype.BITS, self.rep, *b.form[4:])
        if errs is not None and len(errs) and len(errs) % N == 0: # This decoder's verdict per row (the FAILED mask, per frame)
            b.code_failed = (np.asarray(errs).reshape(N, -1) < 0).any(axis=1)
        return b

class XorMask(Kernel):
    """Bits XOR a fixed mask repeated from the start of each frame (a scrambler restarted every `len(mask)` bits). LLRs
    stay LLRs, their signs flipped (as the additive scrambler descrambles them)"""
    def __init__(self, mask, category, rep, name="xor"):
        self.mask, self.category, self.rep = np.asarray(mask, dtype=bool), category, rep
        self.name = f"xor:{name}"

    def shape(self, n_in):
        return n_in

    def consts(self):
        return {"mask": self.mask}

    def run(self, b, gpu=None):
        L = b.x.shape[1]
        m = self.const(L, lambda: self.mask[np.arange(L) % len(self.mask)])[None, :]
        if b.form.dt == dtype.LLR and self.rep == Rep.DATA: # Descrambling (encoding decides first, as the operator does)
            b.x = (b.x*(1.0 - 2.0*m)).astype(b.x.dtype)
            b.form = Form(Mod, self.category, dtype.LLR, self.rep, *b.form[4:])
        else:
            b.x = (b.x < 0 if b.form.dt == dtype.LLR else b.x.astype(bool)) ^ m
            b.form = Form(Digital, self.category, dtype.BITS, self.rep, *b.form[4:])
        return b

class LdpcDecode(BlockDecode):
    """`BlockDecode` of a layered min-sum LDPC code that decodes on a GPU backend when the run has one: the batch's
    codewords together (`gpu.ldpc`, float32). The code may send only part of its bits (rpps.code.types.layout: punctured,
    shortened, placed, masked): they are gathered into codewords first. Without a backend, for a code shorter than
    `settings.gpu.LDPC_MIN_N` (the host is faster) and for sum-product (`check` at the effort level) it is `BlockDecode`,
    the host decoder: the reference"""
    takes_device = True

    def __init__(self, coder, block, soft, category, rep, name="block"):
        super().__init__(coder, block, soft, category, rep, name)
        self.name = f"decode:{name}@device"
        wrapped = hasattr(coder, "index")
        self.graph = coder.dec if wrapped else coder # The LDPC code itself
        self.arrangement = coder if wrapped else None

    def consts(self):
        c = self.graph
        out = {"var": c.var, "cstart": c.cstart, "deg": c.deg, "rows": np.concatenate(c.layers()), "info": c.info}
        a = self.arrangement
        if a is not None:
            out.update(index=a.index, known=a.known, message=a.message, shortened=a.shortened)
            if a.mask is not None:
                out["mask"] = a.mask
        return out

    def run(self, b, gpu=None):
        from .. import _effort
        c, a = self.graph, self.arrangement
        if gpu is None or c.N < settings.gpu.LDPC_MIN_N or _effort.choice("check", c.check) == "sumproduct":
            return super().run(self.host(b))
        R, L = b.x.shape
        n = c.N
        sent = n if a is None else a.den
        used = self._whole(b, sent)
        if used == 0:
            return self._bits(b, np.zeros((R, 0), dtype=bool))
        soft = b.form.dt == dtype.LLR and self.soft and issubclass(b.form.cls, Mod)
        if not isinstance(b.x, np.ndarray):
            if a is None and soft and used == L and used % n == 0: # whole codewords as they lie: decoded where they are
                y, conv = gpu.ldpc(c, b.x.reshape(-1, n), _effort.scale("iters", c.iters))
                self._bits(b, y.reshape(R, -1))
                b.code_failed = (~conv).reshape(R, -1).any(axis=1)
                return b
            self.host(b)
        x = b.x[:, :used]
        if soft:
            llr = x.astype(np.float32)
        else: # hard bits as +-2, as as_llr
            bits = (x < 0) if b.form.dt == dtype.LLR else x.astype(bool)
            llr = np.float32(2.0)*(np.float32(1.0) - np.float32(2.0)*bits.astype(np.float32))
        llr = llr.reshape(-1, sent)
        if a is not None: # The word as sent, gathered into the codeword: what is not sent erased, or known to be 0
            llr = llr[:, :len(a.index)] # (without the padding)
            if a.mask is not None:
                llr = np.where(np.asarray(a.mask), -llr, llr)
            whole = np.zeros((llr.shape[0], n), dtype=np.float32)
            whole[:, a.index] = llr
            whole[:, a.known] = np.float32(KNOWN)
            llr = whole
        y, conv = gpu.ldpc(c, llr, _effort.scale("iters", c.iters))
        if a is not None and len(a.shortened):
            conv &= ~y[:, a.shortened].any(axis=1) # (a known 0 decided 1: a failure)
            y = y[:, a.message]
        self._bits(b, y.reshape(R, -1))
        b.code_failed = (~conv).reshape(R, -1).any(axis=1)
        return b

class Identity(Kernel):
    """A code or interleaver that a frame's parameters switch off (`control(name=None)`): the items pass as they are, now
    the code's category, as the operator gives them"""
    takes_device = True

    def __init__(self, category, name="none"):
        self.category = category
        self.name = f"pass:{name}"

    def run(self, b, gpu=None):
        if not b.keep:
            self.host(b)
        b.form = Form(b.form.cls, self.category, b.form.dt, b.form.rep, *b.form[4:])
        return b

class Permute(BlockDecode):
    """`BlockDecode` of a block interleaver that is a permutation: every block of a row gathered by one index. `perm`:
    what the deinterleaver gives for the input positions 0 .. block-1"""
    def __init__(self, perm, coder, block, soft, category, rep, name="block"):
        super().__init__(coder, block, soft, category, rep, name)
        self.perm = np.asarray(perm, dtype=np.int64)
        self.name = f"permute:{name}"

    def shape(self, n_in):
        return None if n_in is None else n_in//self.block*self.block

    def consts(self):
        return {"perm": self.perm}

    takes_device = True

    def run(self, b, gpu=None):
        used = self._whole(b, self.block)
        idx = self.const(("perm", used), lambda: (np.arange(0, used, self.block)[:, None] + self.perm[None, :]).reshape(-1))
        if not isinstance(b.x, np.ndarray):
            if (gpu is not None and b.form.dt == dtype.LLR and self.soft and issubclass(b.form.cls, Mod)
                    and used == b.x.shape[1] and len(b)*used <= gpu.max_groups*256):
                b.x = gpu.permute(b.x, idx)
                b.form = Form(Mod, self.category, dtype.LLR, self.rep, *b.form[4:])
                return b if b.keep else self.host(b)
            self.host(b)
        x = self._in(b, b.x[:, :used])
        b.x = x[:, idx]
        soft = b.x.dtype.kind == "f"
        b.form = Form(Mod if soft else Digital, self.category, dtype.LLR if soft else dtype.BITS, self.rep, *b.form[4:])
        return b

def permutation_of(coder, block):
    """The index a block deinterleaver gathers with (decoding positions 0 .. block-1), or None when it is not a pure
    permutation (it changes values, or loses some)"""
    try:
        y = np.asarray(coder.decode(np.arange(block, dtype=np.float64)))
    except Exception: # (a decoder that takes only bits)
        return None
    if y.shape != (block,) or not np.array_equal(np.sort(y), np.arange(block)):
        return None
    return y.astype(np.int64)

class BchDecode(BlockDecode):
    """`BlockDecode` of a binary BCH code (`bchgf`) that finds the syndromes on a GPU backend when the run has one: every
    codeword's together; only the words that have errors (few, after an LDPC code) are located (Berlekamp-Massey and
    Chien, as the host decoder) and corrected. Without a backend it is `BlockDecode`"""
    def __init__(self, coder, block, soft, category, rep, name="block"):
        super().__init__(coder, block, soft, category, rep, name)
        self.name = f"decode:{name}@device"

    def run(self, b, gpu=None):
        if gpu is None:
            return super().run(b)
        c = self.coder
        R, L = b.x.shape
        n = c.den
        used = self._whole(b, n)
        if used == 0:
            return self._bits(b, np.zeros((R, 0), dtype=bool))
        x = b.x[:, :used]
        x = (x < 0) if b.form.dt == dtype.LLR else x.astype(bool)
        words = np.array(x.reshape(-1, n)) # (W, n), our own: corrected in place
        S = gpu.bch_syndromes(words, self.const("exp", lambda: np.asarray(c.exp[:c.size - 1])), 2*c.t)
        errs = np.zeros(len(words), dtype=int)
        for w in np.nonzero(S.any(axis=1))[0]: # (errors are located one word at a time: few, and a short serial search)
            pos = c._locate(S[w])
            if pos is None:
                errs[w] = -1
            else:
                errs[w] = len(pos)
                words[w, np.asarray(pos, dtype=np.int64)] ^= True
        self._bits(b, words[:, :c.num].reshape(R, -1))
        if len(errs) % R == 0:
            b.code_failed = (errs.reshape(R, -1) < 0).any(axis=1)
        return b
