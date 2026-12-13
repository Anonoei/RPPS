"""Many streams at once on the host: an operator's form over rows

    chain = rp.base.rows.Chain([mf, rp.sync.phase.MPower()], Fs=4e6, sps=4, rows=64)
    out = chain(Rows(x))             # x (64, n): a row a stream; out.row(r): what stream r gave
    out = chain(Rows(x), flush=True) # the last block

A form is a `rpps.base.device.DeviceForm`, the same as an operator's on a GPU: `push(rows, flush) -> rows`, `out` what it
gives (`DeviceIn`), `stage.restart(r)` a row as at the start of a stream. Every `Stage` has one (`Stage.rows_form`): by
default its own `step`, a row at a time, which is also what a batched form is tested against. An operator overrides it
with work on all rows together."""
from dataclasses import dataclass

import numpy as np

from .data import Data
from .device import DeviceForm, DeviceIn, SAMPLES, SYMBOLS

@dataclass
class Rows:
    """x (rows, cap): one stream a row; n int (rows): how many of each row are given (None: all)"""
    x: np.ndarray
    n: np.ndarray = None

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

def gives(op, i):
    """The DeviceIn after `data + op` of an input `i`: from an empty block"""
    y = Data(np.zeros(0, np.complex64), Fs=i.Fs, sps=i.sps or None) + op
    cap = max(1, int(np.ceil(i.cap*y.meta.Fs/i.Fs)) + 1)
    return DeviceIn(SYMBOLS if y.meta.sps == 1 and i.sps != 1 else i.kind, cap, y.meta.Fs, y.meta.sps)

class Looped:
    """`op.step`, a row at a time, each row a stream of its own"""
    def __init__(self, op, i, rows):
        self.op, self.i = op, i
        self.streams = [None]*rows

    def restart(self, r):
        self.streams[r] = None

    def push(self, x, flush):
        out = []
        for r in range(len(self.streams)):
            y = np.zeros(0, np.complex64) if x is None else x.row(r)
            d = Data(y, Fs=self.i.Fs, sps=self.i.sps or None, stream=self.streams[r], flush=flush)
            self.streams[r] = d.stream
            out.append(np.asarray(d + self.op))
        return Rows.of(out)

def looped(op, i, rows):
    """The default form of a stage: `Looped`"""
    stage = Looped(op, i, rows)
    return DeviceForm(stage.push, gives(op, i), stage=stage)

class Chain:
    """`data + op` for each of `ops`, on `rows` streams of one rate"""
    def __init__(self, ops, Fs, rows, sps=None, cap=65536, batched=True):
        """batched False: every operator's row at a time (the reference)"""
        i = DeviceIn(SAMPLES, cap, float(Fs), sps)
        self.forms = []
        for op in ops:
            f = op.rows_form(i, rows) if batched else looped(op, i, rows)
            self.forms.append(f)
            i = f.out
        self.rows, self.out = rows, i

    def restart(self, r):
        for f in self.forms:
            if f.stage is not None:
                f.stage.restart(r)

    def __call__(self, x, flush=False):
        if len(x) != self.rows:
            raise ValueError(f"{self.rows} rows, not {len(x)}")
        for f in self.forms:
            x = f.push(x, flush)
        return x
