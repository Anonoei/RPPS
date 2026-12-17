"""Many streams at once on the host: an operator's form over rows

    chain = rp.base.rows.Chain([mf, rp.sync.phase.MPower()], Fs=4e6, sps=4, rows=64)
    out = chain(Rows(x))             # x (64, n): a row a stream; out.row(r): what stream r gave
    out = chain(Rows(x), flush=True) # the last block

A form is a `rpps.base.device.DeviceForm`, the same as an operator's on a GPU: `push(rows, flush) -> rows`, `out` what it
gives (`DeviceIn`), `stage.restart(r)` a row as at the start of a stream. Every `Stage` has one (`Stage.rows_form`): by
default its own `step`, a row at a time, which is also what a batched form is tested against. An operator overrides it
with work on all rows together.

With a GPU (`Chain(..., gpu=rpps._accel.gpu())`) the operators from the first that have a device form run there, the
rows staying on the device from one to the next: they go up once, and come down only where an operator without one (or
the end) needs them. The device's stages differ from the host's in rounding.

With a burst detector among the operators, the bursts it finds in all the streams are the rows of what follows it:

    chain = rp.base.rows.Chain([rp.sync.Burst(win=100), rp.sync.Preamble(word), ...], Fs=4e6, rows=8, gpu=gpu)
    out = chain(Rows(x), flush=True) # a row a burst that ended: out.source, its stream; out.start, where in it

Those bursts run `batch` at a time, each whole: on the host together up to the first operator with a device form, then
padded to one length, up to the device once, and cut back to their own lengths at the end."""
from dataclasses import dataclass

import numpy as np

from .. import _strings
from .data import Data
from .device import BITS, SAMPLES, SOFT, SYMBOLS, DeviceForm, DeviceIn
from .rpps import FLUSH

_s = _strings.of(__name__)

@dataclass
class Rows:
    """x (rows, cap): one stream a row; n int (rows): how many of each row are given (None: all)"""
    x: np.ndarray
    n: np.ndarray = None
    source: np.ndarray = None # (rows of bursts: the stream each was found in,
    start: np.ndarray = None  # and its first sample's position in it)

    def __post_init__(self):
        if self.n is None:
            self.n = np.full(len(self.x), self.x.shape[1], np.int64)

    @classmethod
    def of(cls, items, dtype=np.complex64):
        """Of one array a row, of any lengths"""
        n = np.array([len(a) for a in items], np.int64)
        x = np.zeros((len(items), int(n.max(initial=0))), np.result_type(*items) if items else dtype)
        for r, a in enumerate(items):
            x[r, :len(a)] = a
        return cls(x, n)

    def __len__(self):
        return len(self.x)

    @property
    def full(self):
        """Whether every row has all of x's columns: the streams are in step"""
        return bool(np.all(self.n == self.x.shape[1]))

    def row(self, r):
        return self.x[r, :self.n[r]]

def gpu_form(how, op, i, gpu, rows):
    """The GPU's form (`rows_form`) of operator `op`, applied by `how`, on `i`, or None: a stage's form is of `data + op`,
    any other operator's of `data / op`"""
    from .rpps import Stage
    make = getattr(op, "rows_form", None)
    return make(i, rows, gpu) if make is not None and how == ("+" if isinstance(op, Stage) else "/") else None

def _applied(d, op):
    """`d + op` of a stage, `d / op` of any other operator (decoding it)"""
    from .rpps import Stage
    return d + op if isinstance(op, Stage) else d / op

def gives(op, i):
    """The DeviceIn after `op` on an input `i`: from an empty block"""
    y = _applied(Data(np.zeros(0, np.complex64), Fs=i.Fs, sps=i.sps or None), op)
    cap = max(1, int(np.ceil(i.cap*y.meta.Fs/i.Fs)) + 1)
    return DeviceIn(SYMBOLS if y.meta.sps == 1 and i.sps != 1 else i.kind, cap, y.meta.Fs, y.meta.sps)

class Looped:
    """`op`, a row at a time, each row a stream of its own"""
    def __init__(self, op, i, rows):
        self.op, self.i = op, i
        self.streams, self.ctx = [None]*rows, [{} for _ in range(rows)]

    def restart(self, r):
        self.streams[r], self.ctx[r] = None, {}

    def push(self, x, flush):
        out = []
        for r in range(len(self.streams)):
            y = np.zeros(0, np.complex64) if x is None else x.row(r)
            d = Data(y, Fs=self.i.Fs, sps=self.i.sps or None, stream=self.streams[r], flush=flush)
            self.streams[r] = d.stream
            d.ctx.update(self.ctx[r]) # (what a pipe carries from block to block; a stage's state is the stream's)
            out_ = _applied(d, self.op)
            self.ctx[r] = {k: v for k, v in out_.ctx.items() if k != FLUSH} # (flush is each block's own)
            out.append(np.asarray(out_))
        return Rows.of(out)

def looped(op, i, rows):
    """The default form of a stage: `Looped`"""
    stage = Looped(op, i, rows)
    return DeviceForm(stage.push, gives(op, i), stage=stage)

class Chain:
    """`data + op` for each of `ops`, on `rows` streams of one rate"""
    def __init__(self, ops, Fs, rows, sps=None, cap=65536, batched=True, gpu=None, batch=64):
        """batched False: every operator's row at a time (the reference). cap: the most samples a row in one pass on the
        device (a longer block is cut). batch: the most bursts together (with a burst detector among `ops`)"""
        ops = list(ops)
        self.rows, self.cap, self._batched = rows, cap, batched
        i = DeviceIn(SAMPLES, cap, float(Fs), sps)
        cut = next((k for k, op in enumerate(ops) if hasattr(op, "split")), None)
        self.burst, self.body = None, None
        rest = None
        if cut is not None:
            self.burst, rest, ops = ops[cut], ops[cut + 1:], ops[:cut]
            self._streams = [None]*rows
        self._build(ops, i, rows, gpu, 0)
        if self.burst is not None:
            self.body = Chain.__new__(Chain)
            self.body.rows, self.body.cap, self.body._batched = batch, cap, batched
            self.body.burst = self.body.body = None
            first = next((k for k, op in enumerate(rest) if gpu is not None and self._on(op, self.out, gpu, batch)), 0)
            self.body._build(rest, self.out, batch, gpu, first)
            self.out = self.body.out

    @staticmethod
    def _on(op, i, gpu, rows):
        from .rpps import Stage
        return gpu_form("+" if isinstance(op, Stage) else "/", op, i, gpu, rows)

    def _build(self, ops, i, rows, gpu, first):
        """`ops` on `i`: the host's forms to `first`, the device's from it for as long as there are, the host's after"""
        self._ops, self._i, self._first = ops, i, first
        self.before, self.device, self.forms = [], [], []
        for op in ops[:first]:
            f = self._host(op, i, rows)
            self.before.append(f)
            i = f.out
        self._up = i # (what goes up)
        for op in ops[first:] if gpu is not None else ():
            f = self._on(op, i, gpu, rows)
            if f is None:
                break
            self.device.append(f)
            i = f.out
        for op in ops[first + len(self.device):]:
            f = self._host(op, i, rows)
            self.forms.append(f)
            i = f.out
        self.out = i
        self._fresh = [None if f.stage is None or not hasattr(f.stage, "counters") else f.stage.counters() for f in self.device]

    def _host(self, op, i, rows):
        return op.rows_form(i, rows) if self._batched else looped(op, i, rows)

    def reset(self):
        """Every row as at the start of a stream: for the next batch of rows"""
        i = self._i
        for k, op in enumerate(self._ops[:self._first]):
            self.before[k] = self._host(op, i, self.rows)
            i = self.before[k].out
        for f, counters in zip(self.device, self._fresh):
            if f.stage is not None:
                f.stage.restart_all(counters or ())
        i = self.device[-1].out if self.device else self._up
        for k, op in enumerate(self._ops[self._first + len(self.device):]):
            self.forms[k] = self._host(op, i, self.rows)
            i = self.forms[k].out

    def restart(self, r):
        """Row (stream) r as at the start of a stream"""
        if self.burst is not None:
            self._streams[r] = None
        for f in (*self.before, *self.device, *self.forms):
            if f.stage is not None:
                f.stage.restart(r)

    def __call__(self, x, flush=False):
        if len(x) != self.rows:
            raise ValueError(_s.rows_not(rows=self.rows, len_x=len(x)))
        x = self._run(x, flush, False)
        return x if self.burst is None else self._bursts(x, flush)

    def _run(self, x, flush, whole):
        """x through the forms. whole: each row a whole stream of its own length"""
        for f in self.before:
            x = f.push(x, flush)
        if self.device:
            x = self._on_device(x, flush, whole)
        for f in self.forms:
            x = f.push(x, flush)
        return x

    def _bursts(self, x, flush):
        """The bursts that end in x, each through what follows the detector"""
        found = []
        for r in range(self.rows):
            d = Data(x.row(r), Fs=self.body._i.Fs, sps=self.body._i.sps or None, stream=self._streams[r], flush=flush)
            self._streams[r] = d.stream
            found += [(r, b.meta.pos, np.asarray(b.data)) for b in self.burst.split(d)]
        body, out = self.body, [None]*len(found)
        order = sorted(range(len(found)), key=lambda k: len(found[k][2])) # (of like lengths together: less padding)
        for a in range(0, len(order), body.rows):
            take = order[a:a + body.rows]
            items = [found[k][2] for k in take]
            items += [items[0][:0]]*(body.rows - len(items))
            body.reset()
            got = body._run(Rows.of(items), True, True)
            for j, k in enumerate(take):
                out[k] = got.row(j)
        real = body.out.real
        res = Rows.of(out, np.float32 if real else np.complex64)
        res.source = np.array([f[0] for f in found], np.int64)
        res.start = np.array([f[1] for f in found], np.int64)
        return res

    def _on_device(self, x, flush, whole):
        """The device's forms over x, a block of `cap` at a time: their Rows on the host. whole: rows of different
        lengths go up padded with zeros, and each comes down cut to what its own samples make"""
        if not whole and not x.full:
            raise ValueError(_s.rows_on_the_device_go_in())
        width = x.x.shape[1]
        got = [[] for _ in range(self.rows)]
        starts = range(0, max(width, 1), self.cap) if width else range(0)
        for k, a in enumerate(starts):
            last = flush and k == len(starts) - 1
            self._pass(x.x[:, a:a + self.cap].astype(np.complex64, copy=False), last, got)
        if flush and not width:
            self._pass(None, True, got)
        kind = self.device[-1].out
        empty = np.zeros(0, {SOFT: np.float32, BITS: np.uint32}.get(kind.kind, np.complex64))
        rows = [np.concatenate(g) if g else empty for g in got]
        if whole:
            ratio = kind.Fs/self._up.Fs
            rows = [y[:int(np.ceil(n*ratio))] for y, n in zip(rows, x.n)]
        if kind.real:
            rows = [y.real for y in rows]
        return Rows.of(rows, empty.real.dtype if kind.real else empty.dtype)

    def _pass(self, y, flush, got):
        """A block (or the end) through the device, each row's items appended to `got`"""
        for f in self.device:
            y = f.push(y, flush)
        while y is not None:
            for r, items in enumerate(y if isinstance(y, np.ndarray) else y.numpy()):
                got[r].append(np.array(items))
            # (a form may hold output back for another push)
            if not (flush and any(f.backlog is not None and f.backlog() for f in self.device)):
                return
            y = None
            for f in self.device:
                y = f.push(y, True)
