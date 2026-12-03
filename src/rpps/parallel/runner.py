"""The parallel runner: a serial front, then a region that runs frame by frame (rpps.parallel)

    rx = profile.rx(parallel=rp.parallel.Parallel("thread", workers=8))
    out = rx(block)                  # as any runner; the output is the same, a frame later

The front (the steps before the profile's `parallel` marker) is an ordinary `Runner`: timing, carrier, frame sync, the
header, and the control path, which resolves the parameters of each frame. A call cut into blocks runs the front's first
stages, those no header drives (DVB-S2: matched filter, timing, inversion, carrier), on a thread of their own, a block
ahead of the rest. What reaches the region is cut at the frame
starts those changes mark; each frame goes out as a `Frame` with its parameters, a `Scheduler` batches them to an
`Executor`, and the results come back in order.

`PlanWorker` (rpps.parallel.worker) runs the region on a batch of frames through a `BatchPlan` of kernels, from a fresh
state per frame. A frame's output is as long as the region makes it; one that cannot be decoded is dropped and reported.

Output positions count from 0 and add up frame by frame (the serial runner starts at the first frame's position scaled by
its ratio; not done here yet), and a dropped frame gives no items and no gap. Latency is a frame, declared in
`stream.est["parallel"]`.
"""
import contextvars
import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from .. import _optimized
from ..base import control as _control
from ..base.rpps import FLUSH
from ..errors import StreamError
from ..profile.runner import Runner
from ..profile.steps import STAGE
from ..sync.quality import Monitor
from . import settings
from .frame import Frame, DROPPED
from .scheduler import Scheduler
from .worker import PlanWorker

@dataclass
class Parallel:
    """How a parallel region runs: executor ("inline", "thread", or an Executor), its keyword arguments, and batching:
    frames that arrive in one call (up to max_batch, of one key) run as one batch. device: the kernels use the GPU of
    `rpps._accel.device()` (the host without one), with the inline or thread executor: a GPU does not cross a fork.
    block: the samples the front takes at a time from a longer call (None: `settings.runner.BLOCK`, or `DEVICE_BLOCK`
    with a device; 0: all of it); the
    inline executor runs nothing beside the front, so takes all unless a block is given"""
    executor: object = "inline"
    max_batch: int = 16
    kw: dict = None
    device: bool = False
    block: int = None

    def __init__(self, executor="inline", max_batch=16, device=False, block=None, **kw):
        self.executor, self.max_batch, self.kw, self.device = executor, max_batch, kw, bool(device)
        self.block = block
        if device and (executor == "process" or type(executor).__name__ == "ProcessExecutor"):
            raise ValueError("a GPU runs in this process: use the inline or thread executor")

class ParallelRunner(Runner):
    """A Runner whose slots from `region_slot` on run frame by frame on an executor. Same contract as Runner"""
    def __init__(self, slots, name, entries, direction, make_steps, region_first, parallel, profile=None):
        super().__init__(slots, name, entries, direction, profile)
        _optimized.apply() # (what `python -m rpps optimize` measured on this machine)
        if direction != "rx":
            raise ValueError("a parallel region is a receive-side thing")
        self.stop = next(i for i, s in enumerate(self.slots) if s.step.id == region_first)
        self.sched = Scheduler(parallel.executor, PlanWorker(make_steps, direction, parallel.device), parallel.max_batch, False,
                               **(parallel.kw or {}))
        self.block, self.device = parallel.block, parallel.device
        self.ahead, self._thread = self._ahead(), None

    def _start(self):
        super()._start()
        self._pend, self._pend_pos, self._cur = [], None, {}
        self._fseq, self._out_next, self._tags, self._tags_out = 0, None, None, None
        self.frames = 0
        self._spent = {} # {kernel: seconds} the region's workers spent

    def reset(self):
        """As Runner.reset; frames in flight in the region are waited for and dropped"""
        self.sched.reset()
        return super().reset()

    def close(self):
        if self._thread is not None:
            self._thread.shutdown()
            self._thread = None
        self.sched.close()

    def _ahead(self):
        """How many of the front's first slots can run on their own thread, ahead of the others: stages that no header
        drives and that publish none of the controls, so nothing after them reaches back. 0: none, the front is one"""
        if self.span is not None: # (a re-run takes checkpoints of what every step estimated)
            return 0
        held = [self.stop, *self._units]
        held += [self._header_slot(e) for e in self.entries.values()]
        held += [i for e in self.entries.values() for sid in e.drive for i in self._step_slots.get(sid, [])]
        # (a message carries the quality measured last: the monitor stays with the steps that emit them)
        held += [i for i, s in enumerate(self.slots) if s.how != STAGE or isinstance(s.op, Monitor)]
        return min(held)

    def _call(self, data, fields=None):
        block = self.block
        if block is None:
            block = settings.runner.DEVICE_BLOCK if self.device else settings.runner.BLOCK
            block = block if self.sched.executor.capacity > 1 else 0
        if not block or len(data) < 2*block:
            return super()._call(data, fields)
        # (the last piece takes the rest: none shorter than a block)
        cuts = list(range(0, len(data) - block + 1, block)) + [len(data)]
        pieces = [self._slice(data, a, b, data.ctx, data.flush and b == len(data)) for a, b in zip(cuts[:-1], cuts[1:])]
        k = self.ahead
        if k and all(ch.hop >= k and min((*ch.fwd, *ch.back), default=k) >= k for ch in self.changes):
            return self._join(self._overlapped(pieces))
        return self._join([super(ParallelRunner, self)._call(piece, fields) for piece in pieces])

    def _overlapped(self, pieces):
        """Runner._call of each piece, the first `ahead` slots on their own thread: they work on the next piece while
        the others work on this one"""
        self._stream = pieces[0].meta.stream
        _control.of(self._stream)
        if self._thread is None:
            self._thread = ThreadPoolExecutor(1, thread_name_prefix="rpps-front")
        # (the front's thread reports to whoever watches here: rpps.events)
        first = lambda piece: self._thread.submit(contextvars.copy_context().run, self._first, piece)
        outs, running = [], first(pieces[0])
        try:
            for n, piece in enumerate(pieces):
                x = running.result()
                if n + 1 < len(pieces):
                    running = first(pieces[n + 1])
                outs.append(self._rest(piece, x))
        finally:
            running.exception() # (never left running past the call)
        return outs

    def _first(self, data):
        for slot in self.slots[:self.ahead]:
            start = data.meta.pos
            end = start + len(data)
            if slot.in_end is None:
                slot.in_end = start
            data = self._run_op(slot, data)
            slot.in_end = max(slot.in_end, end)
        return data

    def _rest(self, piece, data):
        self._calls += 1
        self._input = (piece.meta.Fs or 1.0, piece.meta.cf)
        if self.ctx is not None: # (what the pipes held back: the first slots are stages, which hold nothing there)
            data.ctx = {**self.ctx, FLUSH: piece.ctx.get(FLUSH, False)}
        for i in range(self.ahead, self.stop):
            data = self._run_slot(i, data)
        self.ctx = dict(data.ctx)
        return self._finish(data)

    def _frame_messages(self, region, r):
        """The messages of a frame of the region, as a serial runner gives them: what its steps decoded, placed where the
        frame starts. A frame dropped before they could say anything is its link step's, with crc_ok False; a region with
        no link step gives a "frame" message a frame"""
        for step, kind, fields, bits, ok, frame in r.messages:
            op = self.slots[self._step_slots[step][-1]].op
            self._message(region, kind or step, fields, bits, ok, r.pos, getattr(op, "check_name", None), frame)
        if r.messages:
            return
        link = next((s.step.id for s in reversed(self.slots[self.stop:]) if s.step.category == "link"), None)
        ok = r.status != DROPPED
        if link is None:
            self._message(region, "frame", {"seq": r.seq}, r.data if ok and np.asarray(r.data).dtype.kind in "biuf" else None,
                          ok, r.pos)
        elif not ok:
            self._message(region, link, {}, None, False, r.pos)

    def _update(self, ch):
        for i, ps in ch.params.items():
            if i >= self.stop:
                self._cur.setdefault(self.slots[i].step.id, {}).update(ps)

    def _finish(self, D):
        if D.weights is not None:
            raise StreamError("a parallel region does not carry per-symbol weights (Data.weights): run it without parallel")
        b, start = self.stop, D.meta.pos
        end = start + len(D)
        self._tags = (type(D), D.CAT, D.DT, D.REP, D.meta.state.Fs, D.meta.state.sps, D.meta.state.cf, D.meta.delay)
        mine = sorted(((int(round(ch.pos)), ch.seq, ch) for ch in self.changes
                       if ch.hop == b and any(i >= b for i in ch.fwd) and int(round(ch.pos)) <= end), key=lambda t: t[:2])
        results, cur = [], start
        arr = np.asarray(D.data)
        for p, _, ch in mine:
            p = min(max(p, start), end)
            self._take(arr, start, cur, p)
            results += self._close()
            self._update(ch)
            cur = max(cur, p)
            ch.fwd = {i for i in ch.fwd if i < b}
            if not ch.fwd and not ch.back:
                self.changes.remove(ch)
        self._take(arr, start, cur, end)
        results += self.sched.kick() # the frames of this call run now, as batches
        if D.flush:
            results += self._close()
            results += self.sched.flush()
        return self._emit(D, results)

    def _take(self, arr, start, a, b):
        if b > a:
            if self._pend_pos is None:
                self._pend_pos = a
            self._pend.append(arr[a - start:b - start])

    def _close(self):
        """The frame being gathered is complete: send it off. Returns the results that came back, in order"""
        if not self._pend:
            return []
        data = np.concatenate(self._pend)
        f = Frame(self._fseq, data, copy.deepcopy(self._cur), pos=self._pend_pos, tags=self._tags)
        self._pend, self._pend_pos = [], None
        self._fseq += 1
        self.frames += 1
        return self.sched.push(f)

    def _emit(self, D, results):
        meta = D.meta.fork()
        region = self.slots[self.stop]
        st = self._stream
        key, spent = f"parallel:{region.step.id}", self._spent
        for r in results: # The region's time, its workers' (in this process or another), is its load over their number
            t = sum(r.spent.values())
            if t:
                st.busy[key] = st.busy.get(key, 0.0) + t
                st.thread_of[key] = "parallel"
                for k, v in r.spent.items():
                    spent[k] = spent.get(k, 0.0) + v
        st.lanes["parallel"] = getattr(self.sched.executor, "workers", 1)
        for r in results:
            for rep in r.reports:
                self._report(rep.pop("what"), **rep)
            self._frame_messages(region, r)
        got = [r for r in results if r.status != DROPPED]
        if got:
            self._tags_out = got[-1].tags
        cls, cat, dt, rep = self._tags_out or (type(D), D.CAT, D.DT, D.REP)
        arrs = [r.data for r in got if len(r.data)]
        arr = np.concatenate(arrs) if arrs else np.asarray(D.data)[:0]
        meta.pos = self._out_next or 0
        self._out_next = (self._out_next or 0) + len(arr)
        ctx = dict(D.ctx)
        ctx[FLUSH] = D.flush
        self._stream.est["parallel"] = {"frames": self.frames, "in_flight": self.sched.pending, "latency": "one frame",
                                        "spent": dict(spent)}
        return cls(arr, cat, dt, ctx, meta, rep)
