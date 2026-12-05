"""Many frames of a chain at once: the steps a receiver can run over all of them together, whatever each frame's settings

A branch read frame by frame costs Python for every step of every frame. Most of those steps only select, reorder and
negate items (a resource map's carriers, an interleaver, a scrambler on soft bits), give the same result wherever a
frame is cut (a space-time combiner), or work row by row (a demapper, whose noise level is each frame's own). An
operator says which it is by its class's `BATCH`:

    "moves"      each item out is one item in, negated or not (and each channel estimate and weight one of those in)
    "anywhere"   whole frames joined give what each gives, one after the other (a block code: frames of whole codewords)
    "rows"       `decode_frames(data, lengths)` takes the frames joined with their lengths and gives each what it gets
                 alone (and their lengths after)

A "moves" operator whose result depends on where in the stream a frame falls has `batch_at(frames_before, n)`: that place
(what the lookups are kept by) and the stream's state there.

`Frames` runs the leading steps of a chain that say one over the frames of a block joined: consecutive moves as one
lookup, found by running the operators on numbered items once for each set of them and checked on random items, and the
others once for all. The settings of the frames may differ (`chains`, one for each); the operators themselves, as
built by the profile, are what is run, so nothing here knows a signal."""
from collections import OrderedDict

import numpy as np

from ..base.meta import Stream
from ..base.rpps import FLUSH
from ..errors import ConfigError
from . import settings
from .steps._core import STAGE

MOVES, ANYWHERE, ROWS = "moves", "anywhere", "rows"


def kind(op):
    """MOVES, ANYWHERE, ROWS or None (run frame by frame)"""
    return getattr(op, "BATCH", None)

def alone(like, x, csi=None, weights=None):
    """x as a block of its own on a stream of its own, of the form of `like`"""
    meta = like.meta.fork()
    stream = Stream(like.meta.stream.src_Fs)
    meta.state, meta.op = like.meta.state.copy(), like.meta.state.copy()
    meta.stream, meta.gen, meta.flush, meta.pos = stream, stream.gen, True, 0
    out = type(like)(x, like.CAT, like.DT, {FLUSH: True}, meta, like.REP)
    out.csi, out.weights = csi, weights
    return out

def apply(data, how, op):
    return data + op if how == STAGE else data / op


class _Table:
    """What a run of MOVES operators does to a frame: items (and estimates, weights) out as places in the frame in"""
    def __init__(self, steps, like, n, csi, weights, state=None):
        """csi: the estimate's shape after the items, or None; weights: whether the frame has them"""
        per = 1 if csi is None else int(np.prod(csi))
        if n*per >= 2**np.finfo(np.float32).nmant: # (the numbers have to be exact in float32)
            raise ConfigError(f"batch: a frame of {n} items is too long to number")
        dtype = np.asarray(like.data).dtype
        stamp = np.arange(1, n + 1, dtype=np.float32).astype(dtype)
        numbers = None if csi is None else np.arange(1, n*per + 1, dtype=np.float32).astype(np.complex64).reshape(n, *csi)
        self.state = state or {}
        out = self._run(steps, like, stamp, numbers, np.arange(1, n + 1, dtype=np.float32) if weights else None, self.state)
        value = np.asarray(out.data).real
        self.src = np.rint(np.abs(value)).astype(np.int64) - 1
        self.sign = np.sign(value).astype(np.float32)
        if np.all(self.sign == 1):
            self.sign = None
        self.csi = None if out.csi is None else np.rint(out.csi.real).astype(np.int64) - 1
        self.weights = None if out.weights is None else np.rint(np.asarray(out.weights)).astype(np.int64) - 1
        self.n, self.per = n, per
        if not len(self.src): # (a frame nothing is read of may come out without them)
            if csi is not None and (self.csi is None or self.csi.ndim != len(csi) + 1):
                self.csi = np.zeros((0, *csi), np.int64)
            self.weights = np.zeros(0, np.int64) if weights else None
        self._check(steps, like, csi, weights)

    @staticmethod
    def _run(steps, like, x, csi, weights, state):
        d = alone(like, x, csi, weights)
        d.ctx.update(state)
        for how, op in steps:
            d = apply(d, how, op)
        return d

    def _check(self, steps, like, csi, weights):
        """The table against the operators, on items that are not their own numbers"""
        rng = np.random.default_rng(0)
        dtype = np.asarray(like.data).dtype
        def noise(*shape, dtype=np.complex64):
            v = rng.standard_normal(shape).astype(np.float32)
            return v + 1j*rng.standard_normal(shape).astype(np.float32) if np.issubdtype(dtype, np.complexfloating) else v
        x = noise(self.n, dtype=dtype).astype(dtype)
        c = None if csi is None else noise(self.n, *csi).astype(np.complex64)
        w = np.abs(noise(self.n, dtype=np.float32)) if weights else None
        out = self._run(steps, like, x, c, w, self.state)
        got = self(x, c, w)
        if not len(self.src) and not len(out.data):
            return
        for want, have in zip((out.data, out.csi, out.weights), got):
            if (want is None) != (have is None) or want is not None and not (
                    np.shape(want) == np.shape(have) and np.allclose(want, have, rtol=1e-6, atol=0)):
                raise ConfigError(f"batch: {' '.join(str(op) for _, op in steps)} does more than move items "
                                  f"(its class says BATCH = {MOVES!r})")

    def __call__(self, x, csi, weights):
        y = x[self.src]
        if self.sign is not None:
            y = y*self.sign
        return (y, None if self.csi is None else csi.reshape(-1)[self.csi],
                None if self.weights is None else weights[self.weights])


class Frames:
    """The leading steps of a chain over many frames of a block at once (see the module). One object serves a receiver:
    the lookups it finds are kept for the operators they were found with"""
    def __init__(self):
        self._tables = OrderedDict() # (operators, frame length, form) -> _Table
        self._joined = OrderedDict() # (tables, frame length) -> the lookups of frames one after another

    @staticmethod
    def leading(chain):
        """How many of a chain's steps run on frames together"""
        k = 0
        while k < len(chain) and kind(chain[k][1]) is not None:
            k += 1
        return k

    @staticmethod
    def _kept(cache, key, make):
        got = cache.get(key)
        if got is None:
            got = cache[key] = make()
            while len(cache) > settings.batch.KEPT:
                cache.popitem(last=False)
        else:
            cache.move_to_end(key)
        return got

    def __call__(self, chains, data, rows=None, numbers=None):
        """numbers: each frame's place in the stream, counted in frames (None: each as the first).
        rows: the channel estimate held compact, a frame's estimates fewer than its items: (n,) the estimate each item of
        a frame takes, data.csi then (frames*(rows.max() + 1), ...).
        chains: for each frame its [(how, operator)] (alike but for their settings); data: the frames one after another,
        all of one length. Gives what the leading steps give, the frames still one after another, each frame's length
        there, and how many steps that was"""
        count = len(chains)
        if not count or len(data) % count:
            raise ValueError(f"batch: {len(data)} items are not {count} frames of one length")
        steps = min(self.leading(c) for c in chains)
        lengths = np.full(count, len(data)//count, dtype=np.int64)
        d, k = data, 0
        while k < steps:
            what = kind(chains[0][k][1])
            j = k + 1
            if what == MOVES:
                while j < steps and all(kind(c[j][1]) == MOVES for c in chains):
                    j += 1
                d, lengths = self._move([c[k:j] for c in chains], d, lengths, rows, numbers)
                rows = None
            elif what == ROWS:
                d, lengths = self._rows([c[k] for c in chains], d, lengths, numbers)
            else:
                d, lengths = self._anywhere([c[k] for c in chains], d, lengths)
            k = j
        return d, lengths, steps

    def _move(self, runs, d, lengths, rows=None, numbers=None):
        x = np.asarray(d.data)
        starts = np.concatenate(([0], np.cumsum(lengths)))
        csi = None if d.csi is None else d.csi.shape[1:]
        if rows is not None and csi is None:
            rows = None
        weights = d.weights is not None
        tables, keys = [], []
        shared = None if rows is None else rows.tobytes() # (once: its hash is kept with it)
        for f, run in enumerate(runs):
            n = int(lengths[f])
            places, state = [], {}
            for _, op in run:
                if numbers is not None and hasattr(op, "batch_at"):
                    place, held = op.batch_at(int(numbers[f]), n) # (a step that places frames takes them whole)
                    places.append(place)
                    state.update(held)
            key = (tuple((how, op) for how, op in run), n, x.dtype.str, csi, weights, tuple(places))
            like = d
            tables.append(self._kept(self._tables, key, lambda: _Table(run, like, n, csi, weights, state)))
            keys.append((id(tables[-1]), int(starts[f])))

        def join():
            per = tables[0].per
            src = np.concatenate([t.src + a for t, a in zip(tables, starts)])
            sign = None
            if any(t.sign is not None for t in tables):
                sign = np.concatenate([np.ones(len(t.src), np.float32) if t.sign is None else t.sign for t in tables])
            c = None if tables[0].csi is None else np.concatenate([t.csi + a*per for t, a in zip(tables, starts)])
            if c is not None and rows is not None: # (an item's estimate: its frame's row for it)
                per_item = per # (an estimate's own size)
                held = int(rows.max()) + 1
                c = np.concatenate([rows[t.csi//per_item]*per_item + t.csi % per_item + f*held*per_item
                                    for f, t in enumerate(tables)])
            w = None if tables[0].weights is None else np.concatenate([t.weights + a for t, a in zip(tables, starts)])
            return tables, src, sign, c, w # (the tables held, so their ids stay theirs)

        _, src, sign, c, w = self._kept(self._joined, (shared, tuple(keys)), join)
        y = x[src]
        if sign is not None:
            y = y*sign
        out = type(d)(y, d.CAT, d.DT, dict(d.ctx), d.meta, d.REP)
        out.csi = None if c is None else d.csi.reshape(-1)[c]
        out.weights = None if w is None else np.asarray(d.weights)[w]
        out.failed = None if d.failed is None else np.asarray(d.failed)[src]
        return out, np.array([len(t.src) for t in tables], dtype=np.int64)

    def _rows(self, each, d, lengths, numbers=None):
        if any(step != each[0] for step in each):
            raise ConfigError(f"batch: the frames' {each[0][1]} differ; it takes them all together")
        op = each[0][1]
        if getattr(op, "placed_rows", False):
            return op.decode_frames(d, lengths, numbers)
        return op.decode_frames(d, lengths)

    def _anywhere(self, each, d, lengths):
        """Frames of one operator together, in the order they stand"""
        starts = np.concatenate(([0], np.cumsum(lengths)))
        parts, f = [], 0
        while f < len(each):
            g = f + 1
            while g < len(each) and each[g] == each[f]:
                g += 1
            a, b = int(starts[f]), int(starts[g])
            block = each[f][1]._block(False) if hasattr(each[f][1], "_block") else None
            if block and any(n % block for n in lengths[f:g]):
                raise ConfigError(f"batch: {each[f][1]}: frames that are not whole codewords of {block}")
            piece = alone(d, d.data[a:b], None if d.csi is None else d.csi[a:b],
                          None if d.weights is None else d.weights[a:b])
            out = apply(piece, *each[f])
            per, rest = divmod(len(out), max(b - a, 1))
            if rest and b > a:
                per = None
            parts.append((out, [int(n)*len(out)//max(b - a, 1) for n in lengths[f:g]], per, rest))
            f = g
        out = parts[0][0]
        if len(parts) > 1:
            join = lambda name: None if getattr(out, name) is None else np.concatenate([getattr(p[0], name) for p in parts])
            res = type(out)(np.concatenate([p[0].data for p in parts]), out.CAT, out.DT, dict(out.ctx), out.meta, out.REP)
            res.csi, res.weights = join("csi"), join("weights")
            if any(p[0].failed is not None for p in parts):
                res.failed = np.concatenate([np.zeros(len(p[0]), bool) if p[0].failed is None else p[0].failed for p in parts])
            out = res
        return out, np.array([n for p in parts for n in p[1]], dtype=np.int64)
