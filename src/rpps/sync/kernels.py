"""Batch kernels of the sync operators: `PilotLine` of `PilotPhase`

Checked row for row against the operator run frame by frame (tests/unit/parallel/test_batch_kernels.py); they use only what
numpy and cupy share, so `xp` can be either (rpps.parallel)
"""
import numpy as np

from ..base.data import Analog
from ..base.kernel import Form, Kernel
from ..base.types import Category, Rep, dtype


class PilotLine(Kernel):
    """The carrier phase of each frame from its blocks of known symbols, taken off: a least-squares line through the phase of every
    block (and through `lead`, a position where it is known to be 0), per row. Symbols past the frame pass unchanged, a frame cut
    short as it is. `blocks`: ((start, values), ...) of a frame (rpps.symbol.layout), `total`: its length with them; `left`: a
    frequency (cycles a symbol) taken off from `lead` first (PilotPhase's)"""
    def __init__(self, blocks, total, lead, name="pilot_line", left=0.0):
        self.starts = np.asarray([s for s, _ in blocks], np.int64)
        self.lengths = tuple(len(v) for _, v in blocks)
        self.blocks = tuple((int(s), np.asarray(v, np.complex128)) for s, v in blocks)
        self.total, self.lead = int(total), lead
        self.left = float(left)
        self.name = f"line:{name}"
        pos = [s + len(v)/2 for s, v in self.blocks]
        self.pos = np.array(([float(lead)] if lead is not None else []) + pos)

    def shape(self, n_in):
        return n_in

    def consts(self):
        return {"starts": self.starts, "pos": self.pos}

    def _measure(self, xp, Y):
        """(N, blocks): each block's phase. Blocks of one length are measured together"""
        out = xp.zeros((Y.shape[0], len(self.blocks)))
        for n in sorted(set(self.lengths)):
            which = [i for i, m in enumerate(self.lengths) if m == n]
            idx = self.const(xp, f"idx{n}", lambda: self.starts[which][:, None] + np.arange(n)[None, :])
            ref = self.const(xp, f"ref{n}", lambda: np.conj(np.stack([self.blocks[i][1] for i in which])))
            col = self.const(xp, f"col{n}", lambda: np.asarray(which, np.int64))
            out[:, col] = xp.angle((Y[:, idx]*ref[None, :, :]).mean(axis=2))          # Y[:, idx]: (N, blocks, n)
        return out

    def run(self, xp, b):
        N, L = b.x.shape
        b.form = Form(Analog, Category.SYNC, dtype.SYMBOLS, Rep.SYMBOLS, *b.form[4:]) # (what a stage gives)
        if L < self.total or not len(self.pos):
            b.x = b.x.astype(np.complex64) # (a frame cut short is left as it came; with nothing to measure the symbols pass)
            return b
        Y = b.x[:, :self.total].astype(np.complex128)
        w = 2*np.pi*self.left
        if w and len(self.starts):
            Y = Y*xp.exp(-1j*w*(xp.arange(self.total) - (self.lead or 0.0)))[None, :]
        ph = xp.zeros((N, len(self.pos)))
        k = 1 if self.lead is not None else 0
        if len(self.starts):
            ph[:, k:] = self._measure(xp, Y)
        ph = xp.unwrap(ph, axis=1)
        if len(self.pos) > 1:
            d = self.pos - self.pos.mean()
            slope = (ph*self.const(xp, "d", lambda: d)[None, :]).sum(axis=1)/float((d*d).sum())
            icpt = ph.mean(axis=1) - slope*float(self.pos.mean())
        else:
            slope, icpt = xp.zeros(N), ph[:, 0]
        turn = icpt[:, None] + slope[:, None]*xp.arange(self.total)[None, :]
        out = b.x.astype(np.complex128)
        out[:, :self.total] = Y*xp.exp(-1j*turn)
        b.x = out.astype(np.complex64)
        return b
