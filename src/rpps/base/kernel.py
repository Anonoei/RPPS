"""Kernels: the batch face of an operator, beside the operator it belongs to (rpps.parallel)

A region frame is whole, so what an operator does to it is a function of the frame and of the parameters controls gave it: no
state across calls. A `Kernel` is that function over a batch of frames, one frame per row of an `[N, L]` array:

    batch = kernel.run(batch, gpu)

A batch lives on the host (numpy). `gpu` is a backend (rpps._gpu) or None: a kernel with work the backend has an operation
for (LDPC's layers, the demapper's sums over points) hands it over and gets numpy back; the others, and every kernel with
`gpu` None, run on the host, which is the reference. A kernel is immutable once built and holds its constants (a
keystream, a permutation, a code's graph), made once for its parameters, so they can be exported (`describe`).
`self.const(key, make)` keeps what `make()` gives. Rows that cannot be processed are marked in `batch.bad` (with a
reason) and carry zeros on: the shape of a batch never changes with the data.

An operator gives one with `op.kernel(params, how)` (params: its controlled parameters; how: `/` decode, `*` encode, `+` stage;
returns None for what it has no kernel for). A step whose operators do not is run by `LoopKernel`: the existing
per-frame operator, through `Data`. That path is also the oracle every kernel is compared with.
"""
from collections import namedtuple
from dataclasses import dataclass, field

import numpy as np

# What a block of data is: the class and tags of rpps.Data (CAT, DT, REP) and the rates and delay it carries. A tuple, so it
# is picklable and hashable
Form = namedtuple("Form", "cls cat dt rep Fs sps cf delay")

@dataclass
class Batch:
    """N frames that share a key, as one array. x: [N, L]; form: what the rows are; pos: each row's absolute input position;
    n_in: the frame length they started as; bad: rows that failed, why: {row: reason}; notes: {row: [report, ...]}"""
    x: np.ndarray
    form: Form
    pos: list
    n_in: int
    bad: np.ndarray = None
    why: dict = field(default_factory=dict)
    code_failed: np.ndarray = None # rows the last decoder with a verdict could not decode: dropped when the plan ends
    notes: dict = field(default_factory=dict)
    messages: dict = field(default_factory=dict) # {row: [(step id, kind or None, fields, bits, ok, (frame, parts) or None)]}
    own: list = None # per row, what differs frame by frame without making a plan of its own: {step id: {parameter: value}}
    keep: bool = False # the kernel about to run may leave x on the device (rpps._gpu's DeviceArray): the next takes it

    def __post_init__(self):
        if self.bad is None:
            self.bad = np.zeros(len(self.x), dtype=bool)

    def __len__(self):
        return len(self.x)

    def value(self, step, param, default):
        """`param` of `step` for every row (an operator's PER_ROW parameters), `default` where a row has none"""
        own = self.own or [{}]*len(self)
        return [o.get(step, {}).get(param, default) for o in own]

    def say(self, row, step, kind, fields, bits=None, ok=None, frame=None):
        """A frame the row's step decoded: what rpps.base.control.emit is to an operator run on a stream"""
        self.messages.setdefault(row, []).append((step, kind, dict(fields), None if bits is None else np.array(bits), ok, frame))

    def fail(self, row, why):
        if not self.bad[row]:
            self.bad[row], self.why[row] = True, str(why)

class Kernel:
    """A batch function. Subclasses set `name` and give `run`; `shape` says the output length for an input length (None: not
    known before running; given None, None), `consts` the arrays it was built with"""
    name = "kernel"
    takes_device = False # run takes a batch whose x is on the device (and reads it back itself when it can't use it there)
    step = None # (the id of the profile step it runs: rpps.parallel's plan says)

    def const(self, key, make):
        """`make()`, made once per key"""
        cache = self.__dict__.setdefault("_consts", {})
        v = cache.get(key)
        if v is None:
            v = cache[key] = make()
        return v

    def shape(self, n_in):
        return n_in

    def consts(self):
        return {}

    def run(self, b, gpu=None):
        raise NotImplementedError

    def on_device(self, b, gpu):
        """Whether to leave this kernel's rows on the device: they are there, or the next takes them and the batch is
        large enough to start there"""
        if gpu is None or b.x.ndim != 2 or not b.x.shape[1] or not gpu.fits(b.x.shape[0]*b.x.shape[1]):
            return False
        return not isinstance(b.x, np.ndarray) or (b.keep and b.x.size >= gpu.region_min)

    def host(self, b):
        """`b` with its rows on the host"""
        if not isinstance(b.x, np.ndarray):
            b.x = b.x.numpy()
        return b

    def describe(self, n_in):
        """A JSON-able description: what a backend (a device kernel library, an HLS generator) needs to build it"""
        return {"kernel": self.name, "in": n_in, "out": self.shape(n_in),
                "consts": {k: {"shape": list(np.shape(v)), "dtype": str(np.asarray(v).dtype)} for k, v in self.consts().items()}}

    def __repr__(self):
        return f"<{type(self).__name__} {self.name}>"
