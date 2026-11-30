"""Part of every block of channel bits: a stream's data without the padding that fills its frames out

    data = deinterleaved / rp.code.Take(every=1645056, count=1632960)             # receive: the first `count` of each
    coded = data * rp.code.Take(every=1645056, count=1632960, fill="additive/dvbs2_bb")   # transmit: put back, padded

The items before and after the ones taken are known structure (padding), so taking them out is a transform like any
other: receiving drops them, transmitting puts them back, holding a scrambler's sequence from its start (zeros,
scrambled: `fill`) or zeros. Soft values pass through. Positions count from the first item, or from a frame start a
control marks (`frame`).
"""
import numpy as np

from ..base import Mod, Digital, dtype
from ..base.data import Data
from ..base.rpps import Pipe, FLUSH, failed_of
from ..base.types import Category, Rep
from ..errors import ConfigError
from ..base.control import anchor

class Take(Pipe):
    CATEGORY = Category.CODE
    CONTROLS = {"frame": "live"}
    _restart = False

    def __init__(self, every, count, first=0, fill=None, **fill_args):
        self.every, self.count, self.first = int(every), int(count), int(first)
        if self.first < 0 or self.count < 1 or self.first + self.count > self.every:
            raise ConfigError(f"code Take: items {self.first} to {self.first + self.count - 1} of every {self.every}")
        gap = self.every - self.count
        self.fill = np.zeros(gap, bool)
        if fill is not None and gap:
            from . import scram
            op = scram.load(fill, **fill_args)
            self.fill = np.asarray((Data(np.zeros(gap, bool), flush=True) * op).data).astype(bool)

    def __str__(self):
        return f"Take:{self.first}+{self.count}/{self.every}"

    def control(self, frame=None):
        if frame is not None:
            self._restart = True

    def takes(self, encode):
        return {Rep.DATA, Rep.CHANNEL}

    def pos_rate(self, decode):
        return self.count/self.every if decode else self.every/self.count

    def _at(self, ctx, key, data):
        """Where in a block the stream is, and the context key it is kept under"""
        if self._restart:
            self._restart = False
            ctx.pop(key, None)
            anchor(data.meta, self, data.meta.pos, 0)
        return ctx.get(key, 0)

    def decode(self, data):
        ctx = dict(data.ctx)
        soft = isinstance(data, Mod) and data.is_soft
        x = np.asarray(data.data) if soft else np.asarray(data.bits()).astype(bool)
        key = (self, "rx")
        at = self._at(ctx, key, data)
        place = (at + np.arange(len(x))) % self.every
        keep = (place >= self.first) & (place < self.first + self.count)
        ctx[key] = (at + len(x)) % self.every
        if soft:
            out = data.derive(x[keep], self.CATEGORY, dtype.LLR, Mod, ctx, rep=data.REP)
        else:
            out = data.derive(x[keep], self.CATEGORY, dtype.BITS, Digital, ctx, rep=data.REP)
        failed = failed_of(data)
        if failed is not None and len(failed) == len(x):
            out.failed = failed[keep]
        if data.weights is not None:
            out.weights = data.weights[keep]
        return out

    def encode(self, data):
        ctx = dict(data.ctx)
        x = np.asarray(data.bits()).astype(bool)
        key = (self, "tx")
        done = self._at(ctx, key, data) # items taken of the block now being filled
        k = done + np.arange(len(x))
        out_at = (k//self.count)*self.every + self.first + k % self.count # where each goes, from this block's start
        start = 0 if not done else self.first + done                     # what has gone out of it
        end = int(out_at[-1]) + 1 if len(x) else start
        whole = self.first + self.count
        if len(x) and (k[-1] + 1) % self.count == 0: # (a block's last item: what follows it goes with it)
            end += self.every - whole
        if ctx.get(FLUSH) and end % self.every:
            end += self.every - end % self.every
        y = np.zeros(end - start, bool)
        place = (start + np.arange(len(y))) % self.every
        gap = (place < self.first) | (place >= whole)
        y[gap] = self.fill[np.where(place[gap] < self.first, place[gap], place[gap] - self.count)]
        y[out_at - start] = x
        ctx[key] = 0 if ctx.get(FLUSH) else (done + len(x)) % self.count
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.CHANNEL)
