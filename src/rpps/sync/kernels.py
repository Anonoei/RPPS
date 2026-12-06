"""Batch kernels of the sync operators: `PilotLine` of `PilotPhase`

Checked row for row against the operator run frame by frame (tests/unit/parallel/test_batch_kernels.py); host work only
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
    takes_device = True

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

    def _measure(self, Y):
        """(N, blocks): each block's phase. Blocks of one length are measured together"""
        out = np.zeros((Y.shape[0], len(self.blocks)))
        for n in sorted(set(self.lengths)):
            which = [i for i, m in enumerate(self.lengths) if m == n]
            idx = self.const(f"idx{n}", lambda: self.starts[which][:, None] + np.arange(n)[None, :])
            ref = self.const(f"ref{n}", lambda: np.conj(np.stack([self.blocks[i][1] for i in which])))
            col = self.const(f"col{n}", lambda: np.asarray(which, np.int64))
            out[:, col] = np.angle((Y[:, idx]*ref[None, :, :]).mean(axis=2))          # Y[:, idx]: (N, blocks, n)
        return out

    def run(self, b, gpu=None):
        N, L = b.x.shape
        left = np.asarray(b.value(self.step, "left", self.left), np.float64)
        b.form = Form(Analog, Category.SYNC, dtype.SYMBOLS, Rep.SYMBOLS, *b.form[4:]) # (what a stage gives)
        if self.on_device(b, gpu) and L >= self.total and len(self.pos) > 1 and len(set(self.lengths)) == 1:
            ref = self.const("device_ref", lambda: np.conj(np.stack([v for _, v in self.blocks])).astype(np.complex64))
            b.x = gpu.pilot_line(b.x, self.starts, ref, self.pos, self.total, self.lead, left)
            return b if b.keep else self.host(b)
        self.host(b)
        if L < self.total or not len(self.pos):
            b.x = b.x.astype(np.complex64) # (a frame cut short is left as it came; with nothing to measure the symbols pass)
            return b
        Y = b.x[:, :self.total].astype(np.complex128)
        if left.any() and len(self.starts):
            Y = Y*np.exp(-2j*np.pi*left[:, None]*(np.arange(self.total) - (self.lead or 0.0))[None, :])
        ph = np.zeros((N, len(self.pos)))
        k = 1 if self.lead is not None else 0
        if len(self.starts):
            ph[:, k:] = self._measure(Y)
        ph = np.unwrap(ph, axis=1)
        if len(self.pos) > 1:
            d = self.pos - self.pos.mean()
            slope = (ph*self.const("d", lambda: d)[None, :]).sum(axis=1)/float((d*d).sum())
            icpt = ph.mean(axis=1) - slope*float(self.pos.mean())
        else:
            slope, icpt = np.zeros(N), ph[:, 0]
        # (the phase in double, wrapped; the phasors and the product in single, several times as fast)
        turn = icpt[:, None] + slope[:, None]*self.const("n", lambda: np.arange(self.total, dtype=np.float64))[None, :]
        turn -= 2*np.pi*np.rint(turn/(2*np.pi))
        turn = turn.astype(np.float32)
        r = np.empty(turn.shape, np.complex64)
        r.real, r.imag = np.cos(turn), -np.sin(turn)
        out = b.x.astype(np.complex64)
        out[:, :self.total] = Y.astype(np.complex64)*r
        b.x = out
        return b
