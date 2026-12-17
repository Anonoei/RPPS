"""A branched profile's receiver run a batch of frames at a time: `p.rx(batch=20)`

The plain receiver (rpps.profile.branch) cuts the stream where each control applies and runs every step on every piece.
This one reads the same profile, with the same operators and control rules, over whole frames together: the trunk's
tracker gives frames and their fields, OFDM and the channel estimate run on all of them, and each branch runs, in the
profile's order, over every frame of the batch, each frame under the parameters the controls give it. What many frames
can share runs once (rpps.profile.batch, `try`'s `read_frames`), so Python's work is a few calls a frame.

With OFDM in the trunk, a batch's front end runs in a thread of its own while the branches read the batch before: both
spend their time in array maths, so a second core takes the front end off the receiver's.

A message is the plain receiver's: its kind, fields, payload, check and sample. What differs: messages come a batch at a
time (up to `batch` frames of delay, twice that with OFDM in the trunk; a stream's first batches are smaller, doubling to it), nothing is output, and only what is used here is
taken:

- a trunk of a tracker with `frames`, an `ofdm` with `frames` and an `estimate` of pilot windows, one frame long,
- branches that read whole frames; `select` by the tracker's fields; controls from the tracker, from earlier branches
  (from the next frame; from a `try`, or with `"at": "frame"`, from their own) and within a branch from a step that
  says by how much it is given alone (`FrameOrder`),

and a profile that asks for more is refused (ConfigError) when the receiver is made. A trunk of the tracker alone gives
the branches its frames' samples (each branch its own OFDM); `take` may give a branch a range of each frame by the
tracker's fields, and `select` read an earlier branch's."""
import copy
from collections import OrderedDict
import contextvars
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import _config
from ..base import control
from ..base.data import Data
from ..wave.ofdm import OFDMRx
from ..errors import ConfigError
from . import settings
from .batch import Frames, MOVES, alone, apply, kind
from .control import rate_of
from .message import Message
from .search import Try
from .steps._core import STAGE

_POS = 1 << 20 # Positions a frame has of its own among those messages and publications are placed at


def _within(steps, pos):
    """Where item `pos` of the output of a frame's [(how, operator)] is in their input, counted from the frame's start: back
    through each one's rate, an OFDM demodulator symbol by symbol (its prefixes differ), as the runner's maps carry it"""
    p = float(pos)
    for how, op in reversed(steps):
        if isinstance(op, OFDMRx):
            n = op.n_fft
            s = int(p//n)
            p = sum(op.cp_of(l) + n for l in range(s)) + (p - s*n)*(op.cp_of(s) + n)/n
        else:
            p /= rate_of(op, how) or 1.0
    return p


class _Branch:
    """One branch: its steps built for any parameters, and what drives them"""
    def __init__(self, name, chain):
        self.name, self.chain = name, chain
        # (copies: a live control changes the runner's own in place)
        self.built = [(slot.how, slot.op if isinstance(slot.op, Try) else copy.copy(slot.op), dict(slot.params))
                      for slot in chain.slots]
        self.ids = [slot.step.id for slot in chain.slots]
        self.fixed = frozenset(i for i, (_, op, _) in zip(self.ids, self.built) if not isinstance(op, Try)) # steps built for their parameters
        self.ops = OrderedDict() # (step, its parameters) -> operator
        self.chains = OrderedDict() # the parameters of all -> [(how, operator)]
        self.inside = {k: e for k, e in chain.entries.items() if k in self.ids and set(e.drive) & set(self.ids)}
        self.params = {} # step id -> {parameter: value}: what controls have given so far
        self.pending = [] # [(frame number, {step id: {parameter: value}})] to take from those frames on

    def op(self, i, params):
        """Step i with `params` (over those it was built with)"""
        how, op, built = self.built[i]
        if isinstance(op, Try) or not params:
            return how, op
        key = (i, repr(sorted(params.items(), key=str)))
        got = self.ops.get(key)
        if got is None:
            slot = self.chain.slots[i]
            self.chain.apply_params(slot, {**built, **params}, 1 << 60)
            got = self.ops[key] = copy.copy(slot.op)
            while len(self.ops) > settings.batch.KEPT:
                self.ops.popitem(last=False)
        else:
            self.ops.move_to_end(key)
        return how, got


class CompiledRx:
    """See the module. rx(data) takes samples, blocks of any length, `flush` the last; `take_messages()` what has been
    decoded; `reset()` for a new stream"""
    def __init__(self, profile, batch, kinds=None, **rx):
        self.profile, self.batch, self.kinds, self._rx = profile, int(batch), kinds, rx
        if self.batch < 1:
            raise ConfigError(f"profile {profile.name}: a batch of 1 frame or more")
        self._ahead = None # a batch whose front end is under way: (its future, fields, positions)
        self._pool = None
        self.reset()

    def reset(self):
        if self._ahead is not None: # (the thread works on the operators about to be replaced)
            self._ahead[0].result()
            self._ahead = None
        run = self.profile.rx(**self._rx)
        name = self.profile.name
        trunk = getattr(run, "trunk", None)
        ops = [] if trunk is None else [s.op for s in trunk.slots if not s.step.id.startswith("@")] # (the exit)
        front = len(ops) == 3 and hasattr(ops[1], "frames") and hasattr(ops[2], "estimate") and not ops[2].interpolate
        if not (ops and hasattr(ops[0], "frames") and (len(ops) == 1 or front)):
            raise ConfigError(f"profile {name}: rx(batch=) takes a tracker, OFDM and a channel estimate ahead of the branches")
        self.cell_id = trunk.slots[0].step.id
        plain = all(set(r) <= {"step", "when", "fresh", "comment"} for rules in getattr(run, "select", {}).values()
                    for r in rules)
        ranged = all(set(t) <= {"step", "ranges", "comment"} and t.get("step") == self.cell_id and len(t["ranges"]) == 1
                     and set(t["ranges"][0]) == {"range"} for t in (run.take or {}).values())
        if (run.frame is None) != (len(ops) == 1 and run.framed) or not (plain and ranged):
            raise ConfigError(f"profile {name}: rx(batch=) takes frames of the tracker's, `take` of one range of each by "
                              f"the {self.cell_id!r} step's fields and `select` by fields")
        self.run, self.trunk, self.name = run, trunk, name
        self.cell, self.ofdm, self.est = ops if front else (ops[0], None, None)
        self.branches = [_Branch(n, run.chains[n]) for n in run.order]
        for b in self.branches: # (what a step says for later ones of its branch is worked out once for each length, `_chain`)
            for sid in b.inside:
                if not getattr(b.built[b.ids.index(sid)][1], "SAYS_BY_LENGTH", False):
                    raise ConfigError(f"profile {name}: rx(batch=): in branch {b.name!r} step {sid!r} drives later steps by "
                                      f"what it reads (only a step like `FrameOrder`, by how much it is given, can)")
        self.entries = {**trunk.entries, **run.bus.entries}
        self.frames = Frames()
        self.held = [] # blocks of tracked frames not yet read: (samples, fields, positions)
        self.count = 0
        self.size = min(10, self.batch) # frames the next batch takes: few at first, so a stream's first messages are not late
        self.number = 0 # frames read
        self.placed = 0 # frames tracked, those lost included
        self.messages = []
        self._next = None # the input position the next block starts at, if none are lost
        self._est_params = {}
        self._said = OrderedDict() # (steps, the bits they read) -> what they published and their messages
        self._published = {} # step id -> {frame number: fields}, of the batch being read (for `select`)
        self._held = {} # (branch, rule) -> the fields a `select` rule not "fresh" has seen

    def take_messages(self):
        out, self.messages = self.messages, []
        return sorted((m for m in out if self.kinds is None or m.kind in self.kinds), key=lambda m: m.sample)

    def __call__(self, data):
        meta = data.meta
        if self._next is not None and len(data) and meta.timed and meta.pos > self._next:
            self._start_over(meta.stream)
        if len(data):
            self._next = meta.pos + len(data)
        meta.flush = data.flush
        state = meta.state_of(self.cell)
        samples, fields, at, missed = self.cell.frames(np.asarray(data.data), state, meta)
        if len(samples):
            place = self.placed + np.arange(len(samples)) + np.cumsum(missed) # (frames lost count, as the zeros for them do)
            self.placed = int(place[-1]) + 1
            self.held.append((samples, {**fields, "_place": place}, at))
            self.count += len(samples)
        self._like = data
        while self.count >= self.size or data.flush and self.count:
            self._batch(*self._take(min(self.size, self.count)))
            self.size = min(2*self.size, self.batch)
        if data.flush:
            self._drain()

    def _start_over(self, stream):
        """Samples were lost before this block: the frames held are read, then everything acquires again, as the plain
        receiver does (rpps.profile.branch, BranchRunner.start_over)"""
        if self.count:
            self._batch(*self._take(self.count))
        self._drain()
        read = self.messages
        stream.states.pop(self.cell, None)
        stream.control = None
        self.reset()
        self.messages = read

    def _take(self, n):
        samples = np.concatenate([h[0] for h in self.held])
        fields = {k: np.concatenate([h[1][k] for h in self.held]) for k in self.held[0][1]}
        at = np.concatenate([h[2] for h in self.held])
        rest = (samples[n:], {k: v[n:] for k, v in fields.items()}, at[n:])
        self.held = [rest] if len(rest[0]) else []
        self.count = len(rest[0])
        return samples[:n], {k: v[:n] for k, v in fields.items()}, at[:n]

    # ---- the front end

    def _front(self, samples, said):
        """Carrier values (F, items) and the estimates held compact: ((F*(K + 1), R, P), the row each item takes)"""
        per = len(samples[0])
        nsym = self.run.frame//self.ofdm.n_fft
        grid = self.ofdm.frames(samples.reshape(len(samples), per), nsym)
        entry = self.entries.get(self.cell_id)
        params = [({} if entry is None else entry.values(f, "rx")[0]) for f in said]
        est_id = self.trunk.slots[2].step.id
        index = self.cell.spec.fields["index"]
        H = None
        groups = OrderedDict()
        for f, p in enumerate(params):
            groups.setdefault(repr(p.get(est_id)), []).append(f)
        for rows in groups.values():
            p = params[rows[0]].get(est_id)
            if p and p != self._est_params:
                slot = self.trunk.slots[2]
                self.trunk.apply_params(slot, p, 1 << 60)
                self.est, self._est_params = slot.op, dict(p)
            first = nsym*np.array([said[f][index] for f in rows])
            part = self.est.estimate(grid[rows][..., None], first)
            if H is None:
                H = np.zeros((len(samples), part.shape[1] + 1, *part.shape[2:]), np.complex64)
            H[rows, :-1] = part
        bins = np.asarray(self.est.map.bins)
        row = np.full(self.ofdm.n_fft, len(bins), np.int64) # (a carrier nothing is estimated on: the zero row)
        row[bins] = np.arange(len(bins))
        return grid.reshape(len(samples), -1), H, np.tile(row, nsym)

    # ---- a batch

    def _batch(self, samples, fields, at):
        place = fields.pop("_place")
        said = [{k: int(v[f]) for k, v in fields.items()} for f in range(len(samples))]
        if self.ofdm is None: # (no front end: the branches read the samples)
            return self._read(samples, None, None, said, place, at)
        if self._pool is None:
            self._pool = ThreadPoolExecutor(1, thread_name_prefix="rpps-front")
        ahead, self._ahead = self._ahead, (self._pool.submit(contextvars.copy_context().run, self._front, samples, said), said, place, at)
        if ahead is not None:
            self._read(*ahead[0].result(), *ahead[1:])

    def _drain(self):
        """The batch whose front end is under way, read"""
        if self._ahead is not None:
            ahead, self._ahead = self._ahead, None
            self._read(*ahead[0].result(), *ahead[1:])

    def _read(self, grid, H, rows, said, place, at):
        """The branches over a batch the front end has been run on"""
        count = len(grid)
        cell = self.entries.get(self.cell_id)
        trunk = [({} if cell is None else cell.values(f, "rx")[0]) for f in said]
        found = {} # (branch, sample, kind) -> message: once each, as the plain receiver hands them out
        self._published = {}
        for b in self.branches:
            self._branch(b, trunk, said, grid, H, rows, at, place, found)
        self.number += count
        self.messages += sorted(found.values(), key=lambda m: m.sample)

    def _parameters(self, b, trunk, said, count):
        """[(frame, {step id: parameters})] for the frames of the batch this branch reads"""
        select = self.run.select.get(b.name, ())
        b.pending.sort(key=lambda p: p[0])
        out = []
        for f in range(count):
            for sid, ps in trunk[f].items():
                if sid in b.ids:
                    b.params[sid] = {**b.params.get(sid, {}), **ps}
            while b.pending and b.pending[0][0] <= self.number + f:
                for sid, ps in b.pending.pop(0)[1].items():
                    b.params[sid] = {**b.params.get(sid, {}), **ps}
            if all([self._selected(b, i, r, said[f], self.number + f) for i, r in enumerate(select)]):
                out.append((f, dict(b.params)))
        return out

    def _selected(self, b, i, rule, said, number):
        """Whether a `select` rule holds for a frame: by the tracker's fields, or an earlier step's"""
        if rule["step"] == self.cell_id:
            fields = said
        else:
            now = self._published.get(rule["step"], {}).get(number, {})
            if rule.get("fresh"):
                fields = now
            else:
                fields = self._held.setdefault((b.name, i), {})
                fields.update(now)
        if not fields:
            return False
        return bool(_config.evaluate(rule["when"], fields, f"profile {self.name} select"))

    def _publish(self, sid, number, fields):
        self._published.setdefault(sid, {}).setdefault(number, {}).update(fields)

    def _chain(self, b, params, like):
        """The branch's steps under `params`, with what its own steps say for those after them"""
        mine = [(k, v) for k, v in params.items() if k in b.fixed]
        key = (len(like), tuple((k, tuple(v.items())) for k, v in mine)) # (asked for every frame)
        try:
            got = b.chains.get(key)
        except TypeError: # (a list among the values)
            key = (len(like), repr(mine))
            got = b.chains.get(key)
        if got is None:
            params = dict(params)
            chain, extra, d = [], {}, like
            last = max((b.ids.index(k) for k in b.inside), default=-1)
            for i, sid in enumerate(b.ids):
                step = b.op(i, params.get(sid))
                chain.append(step)
                if i <= last:
                    d = apply(d, *step)
                    if sid in b.inside:
                        published = [p for p in control.of(d.meta.stream).published if p[0] is step[1]]
                        if published:
                            for to, ps in b.inside[sid].values(published[0][1], "rx")[0].items():
                                params[to] = {**params.get(to, {}), **ps}
                                extra[to] = {**extra.get(to, {}), **ps}
            got = b.chains[key] = (chain, extra)
            while len(b.chains) > settings.batch.KEPT:
                b.chains.popitem(last=False)
        else:
            b.chains.move_to_end(key)
        return got

    def _pieces(self, b, frames, said, grid):
        """What the branch reads of each of its frames: [(frame, parameters, first item, one past the last)]"""
        take = self.run.take.get(b.name)
        out = []
        for f, params in frames:
            a, e = 0, grid.shape[1]
            if take is not None:
                a, e = (int(self._value(v, said[f])) for v in take["ranges"][0]["range"])
            if 0 <= a < e <= grid.shape[1]:
                out.append((f, params, a, e))
        return out

    def _value(self, v, said):
        where = f"profile {self.name} take"
        return _config.evaluate(v["calc"], said, where) if isinstance(v, dict) else v

    def _branch(self, b, trunk, said, grid, H, rows, at, place, found):
        frames = self._pieces(b, self._parameters(b, trunk, said, len(grid)), said, grid)
        for n in sorted({e - a for _, _, a, e in frames}): # (frames of one length together)
            self._length(b, [x for x in frames if x[3] - x[2] == n], n, said, grid, H, rows, at, place, found)

    def _length(self, b, frames, n, said, grid, H, rows, at, place, found):
        which = np.array([f for f, _, _, _ in frames])
        offset = np.array([a for _, _, a, _ in frames])
        if self.run.take.get(b.name) is None: # (whole frames: no copy when they are all of them)
            x = grid if len(which) == len(grid) else grid[which]
        else:
            x = grid[which[:, None], offset[:, None] + np.arange(n)]
        like = self._block(x[0], None if H is None else H[which[0]], rows)
        built = [self._chain(b, p, like) for _, p, _, _ in frames]
        chains = [c for c, _ in built]
        params = [{k: {**p.get(k, {}), **extra.get(k, {})} for k in {*p, *extra}}
                  for (_, p, _, _), (_, extra) in zip(frames, built)]
        groups = OrderedDict() # frames whose outputs are of one shape -> their places in `frames`
        for i, chain in enumerate(chains):
            lead = chain[:self.frames.leading(chain)]
            key = tuple(op.batch_form() if hasattr(op, "batch_form") else None if kind(op) == MOVES else id(op)
                        for _, op in lead)
            groups.setdefault(key, []).append(i)
        for mine in groups.values():
            self._group(b, [chains[i] for i in mine], [params[i] for i in mine], which[mine], x[mine], offset[mine], like,
                        grid, H, rows, at, place, found)

    def _group(self, b, chains, params, which, x, offset, like, grid, H, rows, at, place, found):
        data = alone(like, x.reshape(-1), None if H is None else H[which].reshape(-1, *H.shape[2:]))
        d, lengths, done = self.frames(chains, data, rows, place[which])
        starts = np.concatenate(([0], np.cumsum(lengths)))
        number = self.number + which
        sample = at[which] + offset
        last = len(b.ids) - 1
        tr = chains[0][last][1] if done <= last and isinstance(chains[0][last][1], Try) else None
        end = last if tr is not None else len(b.ids) # (what is between: frame by frame)
        if done < end:
            parts = []
            for i in range(len(which)):
                if not lengths[i]:
                    parts.append(None)
                    continue
                a, e = starts[i], starts[i + 1]
                piece = alone(d, d.data[a:e], None if d.csi is None else d.csi[a:e],
                              None if d.weights is None else d.weights[a:e])
                if d.failed is not None and d.failed[a:e].any():
                    piece.failed = d.failed[a:e]
                piece, published, messages = self._rest(chains[i][done:end], piece, params[i], b.ids[done:end])
                parts.append(piece)
                for op, fields, _, _, span, _ in published:
                    self._drive(b, op, chains[i], fields, int(number[i]), span, from_start=isinstance(op, Try))
                for op, what, fields, bits, ok, _, frame in messages:
                    self._found(found, b, op, chains[i], what, dict(fields), bits, ok, frame, int(sample[i]))
            if tr is None:
                return
            d, lengths, starts = self._joined(parts)
        if tr is not None and d is not None:
            self._try(b, tr, b.ids[last], chains, params, d, starts, lengths, number, sample, found)

    @staticmethod
    def _joined(parts):
        """Frames read one by one, together again: (data, lengths, starts)"""
        lengths = np.array([0 if p is None else len(p) for p in parts], np.int64)
        have = [p for p in parts if p is not None and len(p)]
        if not have:
            return None, lengths, None
        join = lambda name: (None if any(getattr(p, name) is None for p in have)
                             else np.concatenate([getattr(p, name) for p in have]))
        d = alone(have[0], np.concatenate([p.data for p in have]), join("csi"), join("weights"))
        if any(p.failed is not None for p in have):
            d.failed = np.concatenate([np.zeros(len(p), bool) if p.failed is None else p.failed for p in have])
        return d, lengths, np.concatenate(([0], np.cumsum(lengths)))

    def _rest(self, steps, piece, params, ids):
        """A frame through the steps that are not batched: (its output, what they published, their messages). The frame is a stream of
        its own, so steps that read decided bits say the same for the same bits: kept (a header says only a few things)"""
        key = None
        if piece.data.dtype == bool and piece.csi is None and piece.weights is None and piece.failed is None:
            key = (tuple(steps), piece.data.tobytes())
            if key in self._said:
                self._said.move_to_end(key)
                return self._said[key]
        for (how, op), sid in zip(steps, ids):
            if isinstance(op, Try):
                key = None
                if params.get(sid):
                    op.control(**params[sid])
            op.mark_frame()
            piece = apply(piece, how, op)
        log = control.of(piece.meta.stream)
        got = (piece, list(log.published), list(log.messages))
        if key is not None:
            self._said[key] = got
            while len(self._said) > settings.batch.KEPT:
                self._said.popitem(last=False)
        return got

    def _try(self, b, tr, sid, chains, params, d, starts, lengths, number, sample, found):
        """A `try` at the end of a branch: its frames read together"""
        reads, controls = [], []
        for i in range(len(lengths)):
            given = dict(params[i].get(sid, {}))
            size = given.get("frame", tr.frame)
            if lengths[i] and lengths[i] >= size:
                if lengths[i] != size:
                    raise ConfigError(f"profile {self.name}: rx(batch=): {b.name} gives {lengths[i]} items for frames of {size}")
                reads.append(i)
                controls.append(given)
        if not reads:
            return
        take = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in reads])
        data = alone(d, d.data[take], None if d.csi is None else d.csi[take], None if d.weights is None else d.weights[take])
        tr.read_frames(data, [int(lengths[i]) for i in reads], controls, [int(number[i])*_POS for i in reads])
        log = control.of(data.meta.stream)
        frame_of = {int(number[i]): i for i in reads}
        for op, fields, pos, _, span, _ in log.published:
            # (a `try` publishes at its frame's start: later branches read that frame with it, as the plain receiver's do)
            self._drive(b, op, [(None, tr)], fields, pos//_POS, span, sid, from_start=True)
        for op, what, fields, bits, ok, pos, frame in log.messages:
            n, item = divmod(pos, _POS)
            i, at = frame_of[n], int(sample[frame_of[n]])
            if item: # (read from within the frame: each its own sample, so two of a kind are two messages)
                ahead = [] if self.ofdm is None else [(STAGE, self.ofdm)]
                at += int(round(_within(ahead + chains[i][:len(b.ids) - 1], item)))
            self._found(found, b, op, [(None, tr)], what, fields, bits, ok, frame, at, sid)

    def _drive(self, b, op, chain, fields, number, span, sid=None, from_start=False):
        """What a step published, to the branches its controls drive"""
        sid = sid or next(i for i, (_, o) in zip(b.ids, chain) if o is op)
        self._publish(sid, number, fields)
        entry = self.run.bus.entries.get(sid)
        if entry is None:
            return
        first = number if entry.from_frame or from_start else number + 1
        changes = [(first, fields)]
        if span:
            changes.append((first + 1, entry.revert(fields)))
        for when, values in changes:
            params = entry.values(values, "rx")[0]
            for other in self.branches:
                if other is not b:
                    mine = {k: v for k, v in params.items() if k in other.ids}
                    if mine:
                        other.pending.append((when, mine))

    def _found(self, found, b, op, chain, kind, fields, bits, ok, frame, sample, sid=None):
        sid = sid or next(i for i, (_, o) in zip(b.ids, chain) if o is op)
        kind = kind or sid
        if (b.name, sample, kind) in found:
            return
        Fs = self._like.meta.Fs
        payload, n = Message.payload_of(bits)
        whole, nw = Message.payload_of(frame[0]) if frame is not None else (None, 0)
        t0 = self._like.meta.stream.t0
        found[b.name, sample, kind] = Message(self.name, kind, fields, payload, n, ok, sample, (t0 or 0.0) + sample/Fs,
                                              self._like.meta.cf or None, None, op.check_name, whole, nw,
                                              frame[1] if frame is not None else None)

    def _block(self, values, H, rows):
        """One frame as the branches take it, its estimate for every item (what the chains are worked out on)"""
        if H is None: # (samples)
            return alone(Data(np.zeros(0, np.complex64), Fs=self._like.meta.Fs, flush=True), values)
        d = Data(np.zeros(0, np.complex64), Fs=self._like.meta.Fs, sps=1, flush=True)
        d = alone(d, values)
        d.csi = H[rows]
        return d
