"""Part of every block of channel bits: a stream's data without the padding that fills its frames out

    data = deinterleaved / rp.code.Take(every=1645056, count=1632960)             # receive: the first `count` of each
    coded = data * rp.code.Take(every=1645056, count=1632960, fill="additive/dvbs2_bb")   # transmit: put back, padded

The items before and after the ones taken are known structure (padding), so taking them out is a transform like any
other: receiving drops them, transmitting puts them back, holding a scrambler's sequence from its start (zeros,
scrambled: `fill`) or zeros. Soft values pass through. Positions count from the first item, or from a frame start a
control marks (`frame`).

start: transmitting, what the items not taken hold in a block a frame starts in (the rest of its blocks hold `fill`):
a flag that says a message begins there (cdma2000's Sync Channel: each 32-bit frame's first bit, 1 where a message
capsule starts, `"start": [1]`). Receiving, a block whose leading items (those before the ones taken) are `start`'s
publishes {"start": 1} from its first item taken, so a profile's controls start a frame there (a header's).

flag: {"at": i, "is": 1}, a bit of the block that says whether the block carries anything: a slot of a side channel with
a "data present" bit, a justification bit. Receiving, only blocks whose item `at` (outside the ones taken) is `is` give
their items, each block once all of it has come; a block the stream ends in gives nothing. Transmitting, every block
says it does.
"""
import numpy as np

from ..base import Mod, Digital, dtype
from ..base.data import Data
from ..base.rpps import Pipe, FLUSH, failed_of
from ..base.types import Category, Rep
from ..errors import ConfigError
from ..base.control import anchor, publish

class Take(Pipe):
    CATEGORY = Category.CODE
    CONTROLS = {"frame": "live"}
    _starts = 0 # Frame starts the controls gave; a stream's ctx keeps those it began (a runner's reset puts it back to 0)

    def __init__(self, every, count, first=0, fill=None, start=None, flag=None, **fill_args):
        self.every, self.count, self.first = int(every), int(count), int(first)
        self.flag = None
        if flag is not None:
            if set(flag) - {"at", "is"} or "at" not in flag or flag.get("is", 1) not in (0, 1):
                raise ConfigError(f"code Take: a flag is {{\"at\": an item of the block, \"is\": 0 or 1}}, not {dict(flag)}")
            self.flag = (int(flag["at"]), bool(flag.get("is", 1)))
            if not 0 <= self.flag[0] < self.every or self.first <= self.flag[0] < self.first + self.count:
                raise ConfigError(f"code Take: the flag is one of the items of a block that are not taken, not {self.flag[0]}")
            if start is not None:
                raise ConfigError("code Take: `flag` and `start` don't go together")
        if self.first < 0 or self.count < 1 or self.first + self.count > self.every:
            raise ConfigError(f"code Take: items {self.first} to {self.first + self.count - 1} of every {self.every}")
        gap = self.every - self.count
        self.fill = np.zeros(gap, bool)
        if fill is not None and gap:
            from . import scram
            op = scram.load(fill, **fill_args)
            self.fill = np.asarray((Data(np.zeros(gap, bool), flush=True) * op).data).astype(bool)
        self.start = None if start is None else np.asarray(start, bool).reshape(-1)
        if self.start is not None and (len(self.start) != gap or not self.first):
            raise ConfigError(f"code Take: `start` is the {gap} items a block does not take, not {len(self.start)}, "
                              f"some before those taken (they say it receiving)")

    def __str__(self):
        return f"Take:{self.first}+{self.count}/{self.every}"

    def control(self, frame=None):
        if frame is not None:
            self._starts += 1

    def takes(self, encode):
        return {Rep.DATA, Rep.CHANNEL}

    def pos_rate(self, decode):
        return self.count/self.every if decode else self.every/self.count

    def _at(self, ctx, key, data):
        """Where in a block the stream is (the context key it is kept under), and whether a frame starts here: the
        stream has not begun the controls' last"""
        begun = (self, "begun")
        if ctx.get(begun, 0) == self._starts:
            return ctx.get(key, 0), False
        ctx[begun] = self._starts
        ctx.pop(key, None)
        anchor(data.meta, self, data.meta.pos, 0)
        return 0, True

    def decode(self, data):
        ctx = dict(data.ctx)
        soft = isinstance(data, Mod) and data.is_soft
        x = np.asarray(data.data) if soft else np.asarray(data.bits()).astype(bool)
        if self.flag is not None:
            return self._flagged(data, ctx, x, soft)
        key = (self, "rx")
        at, _ = self._at(ctx, key, data)
        place = (at + np.arange(len(x))) % self.every
        keep = (place >= self.first) & (place < self.first + self.count)
        ctx[key] = (at + len(x)) % self.every
        if self.start is not None:
            self._found(ctx, x < 0 if soft else x, at, keep, data)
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

    def _flagged(self, data, ctx, x, soft):
        key = (self, "held")
        failed = failed_of(data)
        cols = [x, np.zeros(len(x), bool) if failed is None or len(failed) != len(x) else np.asarray(failed, bool),
                np.ones(len(x), np.float32) if data.weights is None else np.asarray(data.weights)]
        if key in ctx:
            cols = [np.concatenate((h, c)) for h, c in zip(ctx[key], cols)]
        n = len(cols[0])//self.every*self.every
        ctx[key] = [c[n:].copy() for c in cols]
        if ctx.get(FLUSH):
            del ctx[key]
        blocks = [c[:n].reshape(-1, self.every) for c in cols]
        at, want = self.flag
        said = blocks[0][:, at] < 0 if soft else blocks[0][:, at]
        x, bad, weights = (b[said == want, self.first:self.first + self.count].reshape(-1) for b in blocks)
        out = data.derive(x, self.CATEGORY, dtype.LLR if soft else dtype.BITS, Mod if soft else Digital, ctx, rep=data.REP)
        if bad.any():
            out.failed = bad
        if data.weights is not None:
            out.weights = weights
        return out

    def _found(self, ctx, hard, at, keep, data):
        """Publish a frame start after each block's leading items that are `start`'s (held from call to call)"""
        key, lead = (self, "lead"), self.start[:self.first]
        held = ctx.pop(key, np.zeros(0, bool)) if 0 < at < self.first else np.zeros(0, bool)
        i = 0 if at < self.first else self.every - at # (the next leading items)
        while i < len(hard):
            got = hard[i:i + self.first - len(held)]
            held, i = np.concatenate((held, got)), i + len(got)
            if len(held) < self.first:
                ctx[key] = held
                break
            if np.array_equal(held, lead):
                publish(data.meta, self, {"start": 1}, at=data.meta.pos + i, out=int(np.count_nonzero(keep[:i])))
            held, i = np.zeros(0, bool), i + self.every - self.first

    def encode(self, data):
        ctx = dict(data.ctx)
        x = np.asarray(data.bits()).astype(bool)
        key, mark = (self, "tx"), (self, "mark")
        done, started = self._at(ctx, key, data) # items taken of the block now being filled
        if started and self.start is not None:
            ctx[mark] = True # (the block a frame starts in: its items not taken are `start`'s)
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
        if ctx.get(mark): # (the first block here is the one the frame started in)
            first = gap & (start + np.arange(len(y)) < self.every)
            y[first] = self.start[np.where(place[first] < self.first, place[first], place[first] - self.count)]
            if end >= self.every:
                ctx.pop(mark) # (it is out)
        if self.flag is not None:
            y[place == self.flag[0]] = self.flag[1]
        y[out_at - start] = x
        ctx[key] = 0 if ctx.get(FLUSH) else (done + len(x)) % self.count
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.CHANNEL)
