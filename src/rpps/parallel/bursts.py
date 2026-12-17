"""Bursts in parallel (rpps.parallel): each burst of a profile with a burst step on a worker of its own

A burst is a stream of its own (the steps after the burst step start over on every one), so bursts are independent work:
`profile.rx(parallel=rp.parallel.Parallel("process", workers=4))` on a profile with a burst step cuts the stream in the
caller, sends each burst to a worker (a thread or a process: the executors of the frame-parallel region), which runs it
through the steps after the burst step and gives back its output and messages. Results come back in order, so what a
call gives is what the serial runner's does.

What a worker keeps to itself: the runner of the last burst (`last`, its controls and reports). A burst step that is told
where each preamble was (`feedback`: a plan's, which locks its clock from them) is waited for burst by burst, as the
detection after it needs that. Bursts this short are a millisecond of work; a process pool pays from bursts that take
several (a turbo or LDPC code in each, a long chain), and a thread pool where the steps are numpy and native work.
"""
from dataclasses import dataclass, field

import numpy as np

from .frame import Result


@dataclass
class BurstResult(Result):
    """What a burst gave: its output (None when no chain could be loaded for it), its messages, its preamble position"""
    out: object = None
    msgs: list = field(default_factory=list)
    start: float = None
    refused: int = 0
    warned: bool = False

class BurstWorker:
    """The steps after a profile's burst step, built in the worker from the profile's definition (what crosses to another
    process: name, definition, sync keys, params, and how the receiver was asked for)"""
    def __init__(self, name, obj, sync, params, how):
        self.name, self.obj, self.sync, self.params, self.how = name, obj, sync, params, dict(how)
        self.runner = self._build()

    def _build(self):
        from ..profile.profile import Profile
        return Profile(self.name, self.obj, sync=self.sync, params=self.params).rx(**self.how)

    def __reduce__(self):
        return (BurstWorker, (self.name, self.obj, self.sync, self.params, self.how))

    def per_thread(self):
        return BurstWorker(self.name, self.obj, self.sync, self.params, self.how)

    def __call__(self, frames):
        out = []
        key = getattr(self.runner.burst, "FIELDS", "burst")
        for f in frames:
            before = self.runner.refused
            r = self.runner.run_burst(f.own["burst"], key)
            if r is None:
                out.append(BurstResult(f.seq, f.data[:0], refused=self.runner.refused - before, tags=f.tags, pos=f.pos))
                continue
            y, msgs, start, run = r
            self.runner.last = None # (not kept: another thread's burst is not this one's)
            out.append(BurstResult(f.seq, f.data[:0], tags=f.tags, pos=f.pos, out=pack(y), msgs=msgs, start=start))
        return out

def pack(out):
    """A burst's output (a Data, or a dict or list of them) as what crosses a process: the items, what they are, where they
    start and the context that pickles; the stream and meta stay behind (`unpack` makes them from the burst's)"""
    import pickle
    if isinstance(out, dict):
        return ("dict", {k: pack(v) for k, v in out.items()})
    if isinstance(out, (list, tuple)):
        return ("list", [pack(v) for v in out])
    if out is None or not hasattr(out, "derive"):
        return ("raw", out)
    ctx = {}
    for k, v in dict(out.ctx).items():
        if not isinstance(k, str): # (an operator's state: this burst's runner is not carried on)
            continue
        try:
            pickle.dumps(v)
        except Exception:
            continue
        ctx[k] = v
    return ("data", np.asarray(out.data), out.CAT, out.DT, out.REP, int(out.meta.pos), ctx)

def unpack(packed, burst):
    """What `pack` made, as Data of the burst's stream"""
    kind = packed[0]
    if kind == "dict":
        return {k: unpack(v, burst) for k, v in packed[1].items()}
    if kind == "list":
        return [unpack(v, burst) for v in packed[1]]
    if kind == "raw":
        return packed[1]
    _, arr, cat, dt, rep, pos, ctx = packed
    meta = burst.meta.fork()
    meta.pos = pos
    return burst.derive(arr, cat, dt, ctx=ctx, meta=meta, rep=rep)

def frame_of(seq, b):
    """A burst as a frame of work: its samples, and itself (its stream, context and position) for the worker"""
    from .frame import Frame
    return Frame(seq, np.asarray(b.data), pos=int(b.meta.pos), own={"burst": b})
