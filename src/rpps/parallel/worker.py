"""The worker of a parallel region: batches of frames through a plan (rpps.parallel)

    worker(frames) -> [Result]       frames share a key; one plan per key, compiled on first use and kept

The region's operators are built once per worker (building takes a moment) and shared by its plans: a `LoopKernel` applies its
parameters to every frame as a frame start, so frames of different keys can follow one another. A worker is used by one
thread at a time (`per_thread` makes another).

gpu: kernels with work for a GPU use the one of `rpps._accel.gpu()`, opened by the worker (the host without one).
"""
import numpy as np

from .. import _accel
from ..base.kernel import Form, Batch
from .frame import Result
from .plan import compile
from .. import _strings
_s = _strings.of(__name__)

class RegionSteps:
    """The built steps of a profile's parallel region, as a picklable recipe (a worker in another process builds its own)"""
    def __init__(self, name, obj, sync, params, first):
        self.name, self.obj, self.sync, self.params, self.first = name, obj, sync, params, first

    def __call__(self):
        from ..profile.profile import Profile
        return Profile(self.name, self.obj, sync=self.sync, params=self.params)._build()[self.first:]

class PlanWorker:
    def __init__(self, make_steps, direction="rx", gpu=False):
        self.make_steps, self.direction, self.use_gpu = make_steps, direction, bool(gpu)
        self.gpu = _accel.gpu() if gpu else None # (None without a GPU: the host)
        self.steps = list(make_steps())
        self.plans = {}

    def __reduce__(self):
        # What crosses to another process is the recipe: the operators and plans are built there
        return (PlanWorker, (self.make_steps, self.direction))

    def per_thread(self):
        return PlanWorker(self.make_steps, self.direction, self.use_gpu)

    def plan(self, frame):
        key = frame.key
        plan = self.plans.get(key)
        if plan is None:
            plan = self.plans[key] = compile(self.steps, frame.params, self.direction, key)
        return plan

    def __call__(self, frames):
        if not frames:
            return []
        keys = {f.key for f in frames}
        if len(keys) != 1:
            raise ValueError(_s.a_batch_holds_frames_of_one(len_keys=len(keys)))
        plan = self.plan(frames[0])
        form = Form(*frames[0].tags)
        b = Batch(np.stack([f.data for f in frames]), form, [f.pos for f in frames], len(frames[0].data),
                  own=[f.own for f in frames])
        before = dict(plan.spent)
        b = plan.run(b, self.gpu)
        share = {k: (t - before.get(k, 0.0))/len(frames) for k, t in plan.spent.items() if t > before.get(k, 0.0)}
        out = []
        for i, f in enumerate(frames):
            if b.bad[i] or (b.code_failed is not None and b.code_failed[i]):
                r = Result.dropped(f, b.why.get(i, "failed" if b.bad[i] else "decoding failed"))
            else:
                y = np.asarray(b.x[i])
                r = Result(f.seq, y, f.pos_out, len(y), reports=list(b.notes.get(i, [])), tags=tuple(b.form[:4]), pos=f.pos)
            r.spent, r.messages = dict(share), b.messages.get(i, [])
            out.append(r)
        return out
