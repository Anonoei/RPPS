"""Batch kernels of the symbol operators: `Demap` of a constellation, `Rotate` of a phase scrambler, `Gather` of a pilot or
header remover

Checked row for row against the operator run frame by frame (tests/unit/parallel/test_batch_kernels.py); `Demap` hands
its work to a GPU backend (rpps._gpu) when a run is given one
"""
import numpy as np

from ..base.data import Mod
from ..base.kernel import Form, Kernel
from ..base.types import Category, Rep, dtype
from ..math.demap import llr_rows, mask_matrix, em_stride
from . import settings


class Demap(Kernel):
    """Symbols to per-bit LLRs, as `Constellation.llr`: the noise level of each row (frame) estimated from its own symbols by EM
    over the points, then log(P(0)/P(1)) per bit (exact, or max-log). One row in gives `bits_per_symbol` LLRs per symbol"""
    CHUNK = 1 << 22 # (symbols x points) per step: bounds the memory of the distance table

    takes_device = True

    def __init__(self, points, labels, maxlog=False, name="demap", iters=8, floor=1e-6):
        self.floor = floor
        self.points, self.labels, self.maxlog, self.iters = np.asarray(points, np.complex128), np.asarray(labels, bool), bool(maxlog), iters
        self.bps = self.labels.shape[1]
        self._masks = mask_matrix(self.labels)
        self.name = f"demap:{name}"

    def shape(self, n_in):
        return None if n_in is None else n_in*self.bps

    def consts(self):
        return {"points": self.points, "labels": self.labels}

    def run(self, b, gpu=None):
        N, L = b.x.shape
        if gpu is not None and L and (not isinstance(b.x, np.ndarray) or L >= settings.gpu.DEMAP_MIN_ROW
                                      or N*L >= settings.gpu.DEMAP_MIN_SYMBOLS):
            out = gpu.demap(b.x, self.points, self.labels, self.maxlog, self.iters, self.floor, em_stride(L), keep=b.keep)
        else:
            self.host(b)
            out = np.zeros((N, L*self.bps), dtype=np.float32)
            if L:
                step = max(1, self.CHUNK//(L*len(self.points)))
                for a in range(0, N, step):
                    out[a:a + step] = llr_rows(np, b.x[a:a + step], self.points, self.labels, self._masks,
                                               maxlog=self.maxlog, iters=self.iters, floor=self.floor)
        b.x = out
        b.form = Form(Mod, Category.SYMBOL, dtype.LLR, Rep.CHANNEL, *b.form[4:])
        return b

_SYMBOLS = (Category.SYMBOL, dtype.SYMBOLS, Rep.SYMBOLS)

def _per_length(fn):
    """A function of the frame length, remembered (a plan sees few lengths; a constant is made once per length)"""
    cache = {}
    def get(L):
        v = cache.get(L)
        if v is None:
            v = cache[L] = fn(L)
        return v
    return get

class Rotate(Kernel):
    """Symbols turned by a fixed phasor each position: the batch of a phase scrambler, or any known rotation. `phasors(L)`: the
    unit phasors of a frame of L symbols, made once per length"""
    takes_device = True

    def __init__(self, phasors, name="rotate"):
        self.phasors = _per_length(phasors)
        self.name = f"rotate:{name}"

    def shape(self, n_in):
        return n_in

    def run(self, b, gpu=None):
        L = b.x.shape[1]
        # (single precision throughout: the product of complex64 and complex128 costs several times as much)
        p = self.const(L, lambda: np.asarray(self.phasors(L), np.complex64))
        b.form = Form(Mod, *_SYMBOLS, *b.form[4:])
        if self.on_device(b, gpu):
            b.x = gpu.rotate(b.x, p)
            return b if b.keep else self.host(b)
        b.x = np.asarray(self.host(b).x, np.complex64)*p[None, :]
        return b

class Gather(Kernel):
    """Symbols kept by a fixed selection of positions (pilots and headers removed): `keep(L)` is the boolean mask of a frame of L"""
    takes_device = True

    def __init__(self, keep, name="gather"):
        self.keep = _per_length(keep)
        self.name = f"gather:{name}"

    def shape(self, n_in):
        return None if n_in is None else int(self.keep(n_in).sum())

    def run(self, b, gpu=None):
        L = b.x.shape[1]
        idx = self.const(L, lambda: np.nonzero(self.keep(L))[0])
        b.form = Form(Mod, *_SYMBOLS, *b.form[4:])
        if len(idx) and self.on_device(b, gpu):
            b.x = gpu.permute(b.x, idx)
            return b if b.keep else self.host(b)
        b.x = self.host(b).x[:, idx].astype(np.complex64)
        return b
