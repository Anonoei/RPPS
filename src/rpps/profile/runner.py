"""Profile runners: a profile's operators on a stream of blocks, with header-driven control

A runner holds one slot per operator. Each slot knows its step, how far it has read its input, and how its input
positions map to its output positions (control.PosMap). Changes come from the control path (rpps.profile.control):

  * ahead: the change is for a step after the one that published it (a DVB-S2 PLS sets the constellation of its own
    payload, which has not been demapped yet). It travels with the data like a tag: before a slot runs, the runner splits
    the slot's input at the change's position and applies it between the two parts; after the slot ran, the position is
    carried to its output through the slot's map, and on to the next target.
  * late: the change is for a step before the one that published it (an 802.11b PLCP header sets the rate of the payload
    the demapper already demapped as DBPSK). Its position is carried back through the maps to that step, and the runner
    re-runs from the last checkpoint before it: the steps from the earliest such target (the re-run span) run piece by
    piece, with a checkpoint of their state at the start of every piece and the span's input kept back, sized from the
    signal (`reach` in the controls, carried into the span's units through the current rates). A change older than the
    oldest checkpoint is applied from there instead, and the drop is reported on the stream.

Transmitting, the runner itself publishes each frame's fields at the first step: the caller's, else the profile's
schedule, else the defaults. Those drive the steps up to the header step; a header step that publishes in turn (an
802.11b PLCP builder, which knows where its payload starts) drives the steps after it.
"""
import copy
from collections import OrderedDict

import numpy as np

from .. import events
from ..base import dtype
from ..errors import ConfigError
from ..base.rpps import FLUSH, failed_of, join_weights
from . import control as _ctl
from ..base import control as _control
from .steps import STAGE, DECODE
from . import settings

DEFINITION = ("name", "mapping", "params") # With load arguments in use, these build the step again too
_MISSING = object()

class Slot:
    """One operator of a runner and its stream positions"""
    __slots__ = ("how", "op", "step", "index", "map", "in_end", "out_next", "params", "rate")
    def __init__(self, how, op, step, index):
        self.how, self.op, self.step, self.index = how, op, step, index
        self.restart()

    def restart(self):
        """Forget the stream: the positions, as before the first block"""
        try:
            r0 = _ctl.rate_of(self.op, self.how)
        except Exception: # (an operator that can't say before it runs)
            r0 = None
        self.map = _ctl.PosMap(r0=r0 or 1.0)
        self.in_end = None   # Input position read up to
        self.out_next = None # Pipes: the position of their next output item (stages keep theirs in the stream)
        self.params = {}     # Controlled parameters, as last applied
        self.rate = None     # Output per input item, measured, for an operator that can't say

    def __repr__(self):
        return f"<Slot {self.index} {self.how}{self.op} ({self.step.id})>"

class Change:
    """Field values on their way to the steps they drive

    params: {slot: {parameter: value}}. Ahead targets are applied as the tag (`hop`, `pos`: a position in slot hop's input)
    reaches them; late targets have their position in `back` ({slot: input position}); `s0` is the position at the start
    of the re-run span. lead: a transmitter's frame start (Runner.drive): carried forward to before what a step inserts
    there (a sync word), not to the data after it"""
    __slots__ = ("key", "fields", "origin", "at", "seq", "params", "hop", "pos", "fwd", "back", "s0", "step", "group", "btargets",
                 "lead")

    def copy(self):
        c = Change.__new__(Change)
        for k in Change.__slots__:
            setattr(c, k, getattr(self, k))
        c.fwd, c.back = set(self.fwd), dict(self.back)
        return c

    def __repr__(self):
        return f"<Change {self.step} {self.fields} at {self.at}: fwd {sorted(self.fwd)} @{self.hop}:{self.pos} back {self.back}>"

class _Ckpt:
    __slots__ = ("pos", "ctx", "slots", "states", "out_pos", "changes", "keys", "call", "outs", "est", "log", "mseq", "last")

def _taken(reports, op):
    """op's entries of a control list, taken out of it (the list itself stays: another thread may be adding to it)"""
    mine = [r for r in reports if r[0] is op]
    for r in mine:
        reports.remove(r)
    return mine

def _attrs(op):
    """An operator's attributes, to put back after a re-run (its parameters: what `control` changes)"""
    d = dict(vars(op)) if hasattr(op, "__dict__") else {}
    for cls in type(op).__mro__:
        for k in getattr(cls, "__slots__", ()):
            if k not in ("__dict__", "__weakref__") and hasattr(op, k):
                d.setdefault(k, getattr(op, k))
    return d

def _set_attrs(op, d):
    for k, v in d.items():
        setattr(op, k, v)

class Reporting:
    """A receiver that says what it does as rp.events.StreamEvents: its stages' own, and "found" or "failed" for each
    frame, when given a `progress` (Profile.rx(progress=)). A runner defines `_call` (a block through it) and `_new_messages`
    (the frames since the last)"""
    _listener, _said = None, ()

    def watch(self, progress):
        """Report to `progress` from here on (None: stop). It runs on the thread that calls the runner"""
        self._listener = None if progress is None else events.sink(progress)
        return self

    def __call__(self, data, fields=None):
        if self._listener is None:
            return self._call(data, fields)
        return self._reported(lambda: self._call(data, fields))

    def _reported(self, work):
        with events.using(self._listener):
            out = work()
            if self._listener is not None:
                for m in self._new_messages(): # (held for take_messages: each frame is placed and said once)
                    events.report("failed" if m.crc_ok is False else "found", m.kind, step=m.profile, sample=m.sample, message=m)
                    self._said = [*self._said, m]
        return out

    def take_messages(self):
        """The frames decoded since the last call, by position"""
        held, self._said = list(self._said), ()
        return held + self._new_messages()

def _one_width(parts):
    """Channel estimates of differing port counts (a control changed it within a block), as wide as the widest to be one
    array: the ports a part has not got are NaN, and `_own_ports` takes them off where the block is cut again"""
    width = max(c.shape[-1] for c in parts)
    if all(c.shape[-1] == width for c in parts):
        return parts
    return [c if c.shape[-1] == width else
            np.concatenate((c, np.full((*c.shape[:-1], width - c.shape[-1]), np.nan, c.dtype)), axis=-1) for c in parts]

def _own_ports(c):
    """A piece of a channel estimate without the trailing ports `_one_width` filled in for all of it"""
    if c.ndim < 2 or not len(c) or not np.isnan(c[(0,)*(c.ndim - 1) + (-1,)]):
        return c
    width = c.shape[-1]
    while width > 1 and np.isnan(c[..., width - 1]).all():
        width -= 1
    return c[..., :width]

def outputs(got, branch=None):
    """The blocks of whatever a runner gave, in order: one block; a list (bursts, a detect's windows); a dict of
    branches, of which `branch` (None: the last) is taken, at whatever depth; KeyError where there is no such branch"""
    if isinstance(got, dict):
        if not got:
            return []
        got = got[list(got)[-1] if branch is None else branch]
    if isinstance(got, (list, tuple)):
        return [o for g in got for o in outputs(g, branch)]
    return [got]

class Runner(Reporting):
    """Operators in order, run on a stream of blocks: `out = runner(block)`; transmitting, `runner(block, fields=...)`

    Stages keep their state in the block's stream; encoders and decoders keep theirs in the data's ctx, which the runner
    carries from one call to the next. So call one runner with consecutive blocks of one stream, and the output is the same
    whatever the cut. A new stream wants `reset()`, which keeps the built operators and their codes, or a new runner
    (`profile.rx()` / `profile.tx()`); each has its own operators.

    fields (transmit): the fields of the frames that start in this block, over the profile's schedule: one dict for all of
    them, or a list, one per frame in order (then the schedule)

    Receiving, the frames its steps decoded come out of `take_messages()` (rpps.profile.message), placed in the stream
    the runner was given. profile: the profile's name, for them
    """
    HANDED = 4096 # Keys of messages handed out kept, so a re-run doesn't hand one out twice
    kinds = None # The message kinds handed out (Profile.rx(kinds=...)), None: all

    def __init__(self, slots, name="", entries=None, direction="rx", profile=None):
        self.slots, self.name, self.direction = list(slots), name, direction
        self._schemas = {} # A message step's field schema, by slot
        self.profile = profile if profile is not None else name
        self._built = {} # {slot: (operator, attributes)} as built, of those a control has changed
        self.entries = dict(entries or {})
        self._step_slots = {}
        for s in self.slots:
            self._step_slots.setdefault(s.step.id, []).append(s.index)
        self.entries = {h: e for h, e in self.entries.items() if h in self._step_slots and e.on in ("both", direction)}
        # Transmit: the entry whose fields the runner publishes, frame by frame
        self.framer = None
        if direction == "tx":
            framers = [e for e in self.entries.values() if e.schedule or e.frame is not None] or list(self.entries.values())
            if len(framers) > 1:
                from ..errors import ConfigError
                raise ConfigError(f"{name}: several controls could frame the transmit side: {[e.header for e in framers]}")
            self.framer = framers[0] if framers else None
        # Receive: the re-run span, from the earliest step a header drives that comes before the header
        self.span = None
        if direction == "rx":
            for e in self.entries.values():
                h = self._header_slot(e)
                for sid, ps in e.drive.items():
                    if all(isinstance(v, dict) and v.get("on", "both") == "tx" for v in ps.values()):
                        continue # (it drives that step only transmitting)
                    for i in self._step_slots.get(sid, []):
                        if i < h:
                            self.span = i if self.span is None else min(self.span, i)
        # Steps whose output is a run of fixed-size frames ({"message": {"bits": n, "kind": k, "check": true, "fields":
        # a schema, rpps.link.fields: [{"name", "from", "bits"}, ...]}} in the profile: TS packets, transfer frames): the runner cuts it into messages, from
        # the step's last op. check: a decoder before it reports failures (an RS), so no failed mask means all good
        self._units = {}
        if direction == "rx":
            for sid, idx in self._step_slots.items():
                spec = self.slots[idx[-1]].step.spec.get("message")
                if spec:
                    if self.span is not None and idx[-1] >= self.span:
                        from ..errors import ConfigError
                        raise ConfigError(f"{name}: step {sid!r} cuts messages inside the re-run span")
                    self._units[idx[-1]] = [spec, None]
        self.stop = len(self.slots) # Slots this runner runs itself: a parallel runner stops where its region starts
        # What each operator's flags say before a stream (Pipe.STREAM_FLAGS: kept on the operator, not in the stream)
        self._flags = [(s.op, {k: getattr(s.op, k) for k in getattr(s.op, "STREAM_FLAGS", ()) if hasattr(s.op, k)})
                       for s in self.slots]
        self._start()

    def _start(self):
        """What a stream leaves in the runner, as it is before the first block"""
        self.messages, self._mseq, self._handed, self._input, self._said = [], 0, {}, (1.0, 0.0), ()
        self.ctx = None
        self.changes, self._keys, self._logent, self._seq, self._calls = [], OrderedDict(), OrderedDict(), 0, 0
        self._added = 0 # Keys ever remembered (a checkpoint's place among them)
        self._last = {} # {(header, step, parameter): value} an "on_change" entry drove last
        self._fresh = []
        self._retired = [] # Operators a restart replaced, whose state is still to be dropped
        self.emitted = None
        self._stream = None
        self.next_frame, self._sched, self._queue = None, 0, []
        self.ckpts, self.buf = [], []
        self._span_ops = set()

    def reset(self):
        """Ready for a new stream, as a new runner is: positions, held items, changes and messages not taken are dropped,
        and what controls changed is put back. The operators and the codes they loaded stay, so it is much quicker than
        building one. Give the next block as a new `rp.Data` (its stream holds the stages' state)"""
        for i, (op, attrs) in self._built.items():
            _set_attrs(op, attrs)
            self.slots[i].op = op
        self._built = {}
        for op, flags in self._flags:
            for k, v in flags.items():
                setattr(op, k, v)
        for slot in self.slots:
            slot.restart()
        for unit in self._units.values():
            unit[1] = None
        self._start()
        return self

    # ---- the operators

    @property
    def ops(self):
        return [(s.how, s.op) for s in self.slots]

    def __iter__(self):
        return iter(self.ops)

    def __len__(self):
        return len(self.slots)

    def __repr__(self):
        return f"<Runner {self.name}: " + " ".join(f"{how}{op}" for how, op in self.ops) + ">"

    def _header_slot(self, entry):
        return self._step_slots[entry.header][-1]

    # ---- one call

    def _call(self, data, fields=None):
        self._calls += 1
        self._stream = data.meta.stream
        self._input = (data.meta.Fs or 1.0, data.meta.cf)
        self._forget()
        if self.ctx is not None:
            ctx = dict(self.ctx)
            ctx[FLUSH] = data.ctx.get(FLUSH, False)
            given, data = data, data.derive(data.data, data.CAT, data.DT, ctx=ctx, rep=data.REP)
            data.weights, data.csi = given.weights, given.csi # (the same items: their reliability stays with them)
        if self.framer is not None:
            self._frames(data, fields)
        s0 = self.span if self.span is not None else self.stop
        for i in range(s0):
            data = self._run_slot(i, data)
        if s0 < self.stop:
            data = self._run_span(data)
        self.ctx = dict(data.ctx)
        return self._finish(data)

    def _forget(self):
        """Before a block: drop the oldest of what would grow with the stream (everything of one block is kept until the
        next, so whoever reads behind this runner, a branch or the caller, has it all)"""
        keep = settings.runner
        ctl = _control.of(self._stream)
        ctl.managed = True
        ctl.log.trim(keep.LOG)
        ctl.reports.trim(keep.LOG)
        for slot in self.slots:
            slot.map.trim(keep.ANCHORS)
        if len(self.messages) > keep.MESSAGES:
            self._report("messages dropped", count=len(self.messages) - keep.MESSAGES)
            del self.messages[:-keep.MESSAGES]

    def _remember(self, key):
        """A publication seen; False when it was already"""
        if key in self._keys:
            return False
        self._keys[key] = None
        self._added += 1
        while len(self._keys) > settings.runner.KEYS:
            self._keys.popitem(last=False)
        return True

    def __radd__(self, data):
        """`block + runner`, so a runner goes where a stage does: `for out in src(n) + p.rx()`"""
        return self(data)

    def _finish(self, data):
        """What the runner does with what its own slots gave (a parallel runner hands it to its region)"""
        return data

    def _run_slot(self, i, data):
        """Slot i on a block: split where changes for it fall, apply them in between, then carry the others' positions on"""
        slot = self.slots[i]
        start = data.meta.pos
        end = start + len(data)
        if slot.in_end is None:
            slot.in_end = start
        todo = []
        for ch in self.changes:
            if i in ch.back:
                todo.append((ch.back[i], ch.seq, ch))
            elif ch.hop == i and i in ch.fwd:
                todo.append((ch.pos, ch.seq, ch))
        todo = sorted((int(round(p)), s, ch) for p, s, ch in todo if int(round(p)) < end)
        idle = self._idle(slot, i, todo)
        cuts = sorted({start, end} | {p for p, s, _ in todo if p > start and s not in idle})
        segments = list(zip(cuts[:-1], cuts[1:])) or [(start, end)]
        flush = data.flush
        ctx = dict(data.ctx)
        outs = []
        k = 0
        for a, b in segments:
            self._retired, restarted = [], False
            while k < len(todo) and todo[k][0] <= a:
                p, _, ch = todo[k]
                if ch.seq not in idle:
                    if p < a and p < slot.in_end:
                        self._report("late", step=slot.step.id, fields=ch.fields, at=p, applied=a)
                    self._apply(slot, ch.params[i], a)
                if i in ch.back:
                    del ch.back[i]
                else:
                    ch.fwd.discard(i)
                k += 1
            if self._retired: # What the replaced operators held goes with them
                restarted = slot.op not in self._retired
                ctx = {key: v for key, v in ctx.items()
                       if not (isinstance(key, tuple) and key and any(key[0] is o for o in self._retired))}
                self._drop_states(slot)
            piece = data if len(segments) == 1 and not self._retired else self._slice(data, a - start, b - start, ctx, flush and b == end)
            out = self._run_op(slot, piece, restarted)
            ctx = dict(out.ctx)
            outs.append(out)
        for _, _, ch in todo[k:]: # (idle ones past the last cut: done here, so they go on to the slots after)
            if i in ch.back:
                del ch.back[i]
            else:
                ch.fwd.discard(i)
        out = self._join(outs)
        slot.in_end = max(slot.in_end, end)
        # Changes waiting at this slot's input go on to its output once the slot has read past them
        for ch in self.changes:
            if ch.hop == i and i not in ch.fwd and ch.fwd and ch.pos < slot.in_end:
                ch.pos, ch.hop = (slot.map.before if ch.lead else slot.map.fwd)(ch.pos), i + 1
        unplaced = {id(ch) for ch in self._fresh} # (published in this piece: their back targets are set once it is through)
        self.changes = [ch for ch in self.changes if ch.fwd or ch.back or id(ch) in unplaced]
        return out

    def _idle(self, slot, i, todo):
        """The seqs of the changes in `todo` that would do nothing to the slot (no new operator, nothing live to set, no
        frame to mark): a header that says each frame what it said before does not cut the blocks"""
        out, touched = set(), set()
        for _, seq, ch in todo:
            params = self._given(slot.step, ch.params[i])
            if params.keys().isdisjoint(touched): # (else an earlier one here changes what it is compared with)
                build, again, live = self._split(slot, params)
                if not (again or live or (build and slot.step.controls.get("name") == _ctl.LIVE)):
                    out.add(seq)
                    continue
            touched.update(params)
        return out

    def _drop_states(self, slot):
        """The stream state of retired stages goes; the new one's output goes on at the old one's position"""
        st = self._stream
        for old in self._retired:
            st.states.pop(old, None)
            pos = st.out_pos.pop(old, None)
            if pos is not None and slot.how == STAGE:
                st.out_pos[slot.op] = pos

    def _run_op(self, slot, piece, restarted=False):
        how, op = slot.how, slot.op
        out = piece + op if how == STAGE else piece / op if how == DECODE else piece * op
        rate = _ctl.rate_of(op, how)
        if how == STAGE:
            if rate is None and piece.meta.Fs and out.meta.Fs:
                rate = out.meta.Fs/piece.meta.Fs
        else:
            if rate is None:
                if slot.rate is None and len(piece) and len(out):
                    slot.rate = len(out)/len(piece)
                rate = slot.rate
            m = out.meta.fork()
            if slot.out_next is None:
                slot.out_next = int(round(piece.meta.pos*(rate or 1.0)))
            m.pos = slot.out_next
            slot.out_next += len(out)
            out.meta = m
        if not slot.map or (restarted and how != STAGE): # (a rebuilt pipe: what the old one held gave no output)
            slot.map.add(piece.meta.pos, out.meta.pos, rate or 1.0)
        ctl = self._stream.control # (its lists are emptied in place: a parallel runner's front reports from two threads)
        if ctl is not None and ctl.messages:
            for op_, kind, fields, bits, ok, at, frame in _taken(ctl.messages, op):
                self._message(slot, kind, fields, bits, ok, at, getattr(op_, "check_name", None), frame)
        if ctl is not None and (ctl.anchors or ctl.published):
            for _, at, o, r, back in _taken(ctl.anchors, op):
                slot.map.add(at, out.meta.pos + o, r if r is not None else (rate or slot.map.rate_at(at)), back)
            for _, fields, at, o, span, group in _taken(ctl.published, op):
                self._accept(slot.index, fields, at, None if o is None else out.meta.pos + o, span, slot.step.id, group)
        if slot.index in self._units: # (after the anchors: they place its frames)
            self._cut_units(slot, out)
        return out

    # ---- messages

    def _message(self, slot, kind, fields, bits, ok, at, check=None, frame=None):
        """A frame a slot's op emitted, at position `at` of its input: placed in the runner's input, kept until taken.
        check: the definition behind ok; frame: (the whole frame's bits, {part: (first bit, bits)}) when the op gave it"""
        from .message import Message
        sample = int(round(self._back(at, slot.index, 0)))
        kind = kind or slot.step.id
        Fs, cf = self._input
        t0 = self._stream.t0
        payload, n = Message.payload_of(bits)
        whole, nw = Message.payload_of(frame[0]) if frame is not None else (None, 0)
        q = self._stream.est.get("quality")
        m = Message(self.profile, kind, fields, payload, n, ok, sample, (t0 or 0.0) + sample/Fs, cf or None,
                    copy.copy(q) if q is not None else None, check, whole, nw, frame[1] if frame is not None else None)
        self.messages.append((self._mseq, slot.index, (slot.index, sample, kind), m))
        self._mseq += 1

    def _cut_units(self, slot, out):
        """A message step's output, cut into its frames: each one emitted from where it starts (a frame cut by a block
        waits for the rest; a gap in the positions starts over)"""
        spec, u = self._units[slot.index]
        n = self._unit_bits(slot, spec)
        if n is None:
            self._units[slot.index][1] = None
            return
        y = np.asarray(out.data)
        y = (y < 0) if y.dtype.kind == "f" else y.astype(bool)
        f = failed_of(out)
        f = np.zeros(len(y), bool) if f is None else np.asarray(f, bool)
        known = failed_of(out) is not None
        if u is None or u[0] + len(u[1]) != out.meta.pos or u[4] != n: # (a new size: what the old one held is cut short)
            u = [out.meta.pos, y[:0], f[:0], known, n]
        u = [u[0], np.concatenate((u[1], y)), np.concatenate((u[2], f)), u[3] or known, n]
        while len(u[1]) >= n:
            bits, bad = u[1][:n], u[2][:n]
            fields = self._unit_fields(slot, spec, bits)
            at = slot.map.back(u[0]) # Where it starts, in the slot's input
            # crc_ok: the failed mask's verdict; none at all after a checking decoder ("check": an RS) is all good
            chk = spec.get("check")
            self._message(slot, spec.get("kind"), fields, bits, (not bad.any()) if u[3] or chk else None, at,
                          chk if isinstance(chk, str) else None)
            u = [u[0] + n, u[1][n:], u[2][n:], u[3], n]
        self._units[slot.index][1] = u

    @staticmethod
    def _unit_bits(slot, spec):
        """A message step's frame size: "bits", a number, or {"calc": ...} over the step's own settings and the
        parameters controls set on it; None while they don't say"""
        n = spec["bits"]
        if isinstance(n, dict):
            from .. import _config
            known = {**{k: v for k, v in dict.items(slot.step.spec) if isinstance(v, (int, float))}, **slot.params}
            try:
                n = _config.evaluate(n["calc"], known, f"{slot.step.id} message")
            except (ConfigError, TypeError, ValueError, ArithmeticError):
                return None
        n = int(n)
        return n if n > 0 else None

    def _unit_fields(self, slot, spec, bits):
        """What a message step's "fields" (a schema: rpps.link.fields) read of one frame; {} where they don't fit"""
        from ..link.fields import Schema, Short
        from ..errors import ConfigError
        if slot.index not in self._schemas:
            self._schemas[slot.index] = Schema(spec.get("fields", ()), "msb", f"{slot.step.id} message")
        try:
            return self._schemas[slot.index].parse(bits)[0]
        except (Short, ValueError, ConfigError):
            return {}

    def _new_messages(self):
        """The frames decoded since the last call, by position (each once: a re-run's second decode is not handed out
        again)"""
        out = []
        for _, _, key, m in self.messages:
            if key not in self._handed:
                self._handed[key] = None
                out.append(m)
        self.messages = []
        while len(self._handed) > self.HANDED:
            self._handed.pop(next(iter(self._handed)))
        return sorted((m for m in out if self.kinds is None or m.kind in self.kinds), key=lambda m: m.sample)

    def inject(self, entry, fields, pos, key, lead=False):
        """Fields a step outside this runner published (another branch's header, a burst cutter's labels), driving this
        runner's steps from `pos` of its input, as its own header's would"""
        if not self._remember(key):
            return
        values, _ = entry.values(fields, self.direction)
        params = {i: dict(ps) for sid, ps in values.items() for i in self._step_slots.get(sid, [])}
        if not params or not self._news(entry, params):
            return
        ch = Change()
        ch.key, ch.fields, ch.origin, ch.at, ch.params, ch.step = key, dict(fields), -1, pos, params, entry.header
        self._seq += 1
        ch.seq = self._seq
        ch.fwd, ch.hop, ch.pos = set(params), 0, pos
        ch.group, ch.btargets, ch.back, ch.s0, ch.lead = (-1, pos), [], {}, None, lead
        self._add_change(ch)

    def _add_change(self, ch):
        """A change from outside, waiting for its position. One still untouched at the same place that sets the same
        parameters of the same slots is dropped: this one sets them all over again (a branch that reads nothing, its
        `select` never holding, would otherwise keep every frame's)"""
        for k, old in enumerate(self.changes):
            if (old.pos == ch.pos and old.origin == -1 and old.hop == 0 and old.at == ch.at and old.lead == ch.lead
                    and not old.back and old.fwd == ch.fwd and old.params.keys() == ch.params.keys()
                    and all(old.params[i].keys() == ps.keys() for i, ps in ch.params.items())):
                del self.changes[k]
                break
        self.changes.append(ch)

    def drive(self, sid, params, pos, key):
        """Parameters of step `sid` set from `pos` of this runner's input (a transmitter's frame: rpps.profile.branch_tx);
        those of the runner's first operator at once, so a call with no items (a header with no payload) takes them"""
        slots = {i: dict(params) for i in self._step_slots.get(sid, [])}
        if 0 in slots:
            self._apply(self.slots[0], slots.pop(0), pos)
        if not slots or not self._remember(key):
            return
        ch = Change()
        ch.key, ch.fields, ch.origin, ch.at, ch.params, ch.step = key, dict(params), -1, pos, slots, sid
        self._seq += 1
        ch.seq = self._seq
        ch.fwd, ch.hop, ch.pos = set(slots), 0, pos
        ch.group, ch.btargets, ch.back, ch.s0, ch.lead = (-1, pos), [], {}, None, False
        self.changes.append(ch)

    def to_input(self, pos):
        """A position in this runner's output, in its input (the stream it was given)"""
        return self._back(pos, len(self.slots), 0)

    @staticmethod
    def _slice(data, a, b, ctx, flush):
        """Items a..b of a block, as a block of the same stream at its own position"""
        meta = data.meta.fork()
        meta.pos = data.meta.pos + a
        c = dict(ctx)
        c[FLUSH] = bool(flush)
        out = type(data)(np.asarray(data.data)[a:b], data.CAT, data.DT, c, meta, data.REP)
        f = failed_of(data)
        out.failed = None if f is None else f[a:b]
        out.weights = None if data.weights is None else data.weights[a:b]
        out.csi = None if data.csi is None else _own_ports(data.csi[a:b])
        return out

    @staticmethod
    def _join(outs):
        if len(outs) == 1:
            return outs[0]
        last = outs[-1]
        forms = {o.DT for o in outs if len(o)}
        if dtype.LLR in forms and len(forms) > 1: # Frames decoded to bits and frames passed on as LLRs (a code switched
            # off by a header): all LLRs, a decided bit as sure as the surest soft one, so neither reads as the other
            soft = [np.asarray(o.data, dtype=dtype.LLR.dtype) for o in outs if len(o) and o.DT == dtype.LLR]
            sure = max(1.0, max(float(np.abs(a).max()) for a in soft if len(a)))
            arrs = [np.asarray(o.data, dtype=dtype.LLR.dtype) if o.DT == dtype.LLR
                    else np.where(np.asarray(o.bits()).astype(bool), -sure, sure).astype(dtype.LLR.dtype) for o in outs if len(o)]
            last = next(o for o in reversed(outs) if len(o) and o.DT == dtype.LLR)
        else:
            arrs = [np.asarray(o.data) for o in outs if len(o)]
        arr = np.concatenate(arrs) if arrs else np.asarray(last.data)
        meta = last.meta.fork()
        meta.pos = outs[0].meta.pos
        out = type(last)(arr, last.CAT, last.DT, dict(last.ctx), meta, last.REP)
        if any(failed_of(o) is not None for o in outs if len(o)):
            out.failed = np.concatenate([failed_of(o) if failed_of(o) is not None else np.zeros(len(o), bool) for o in outs if len(o)])
        out.weights = join_weights([(o.weights, len(o)) for o in outs if len(o)])
        known = [o.csi for o in outs if len(o)]
        if known and all(c is not None for c in known):
            out.csi = np.concatenate(_one_width(known))
        return out

    # ---- changes

    def _split(self, slot, params):
        """How a change of a slot's parameters is taken: (what goes into building the step again, whether it must be built
        again, the live parameters to set on the operator it then has)"""
        st = slot.step
        params = self._given(st, params)
        if not st.loads: # (nothing to build again from arguments: the live ones are set, unless one restarts)
            how = st.controls
            if _ctl.RESTART not in map(how.get, params):
                return {}, False, {p: v for p, v in params.items() if how.get(p) == _ctl.LIVE}
        loaded = any(st.is_load_arg(p) for p in (*slot.params, *params))
        def builds(p):
            how = st.takes_change(p)
            return how == _ctl.RESTART or (loaded and p in DEFINITION and how == _ctl.LIVE)
        build = {p: v for p, v in params.items() if builds(p)}
        def changed(p, v):
            if st.controls.get(p) == _ctl.RESTART and not st.is_load_arg(p):
                return True # (a restart a step declares is a frame start, the same value or not)
            if p in slot.params:
                now = slot.params[p]
            else: # as the profile says it
                head, dot, key = p.partition(".")
                now = (st.spec.get(head) or {}).get(key, _MISSING) if dot else st.spec.get(p, _MISSING)
            return now is _MISSING or bool(now != v)
        again = any([changed(p, v) for p, v in build.items()])
        before = slot.params if again else {} # (a new operator takes what was set on the old one)
        live = {p: v for p, v in {**before, **params}.items() if st.controls.get(p) == _ctl.LIVE and not builds(p)}
        return build, again, live

    @staticmethod
    def _given(st, params):
        """A change without the load arguments, maps, offsets and seeds it says nothing of (None: a field that stopped
        holding, with no default to go back to)"""
        return {p: v for p, v in params.items() if not (v is None and (st.is_load_arg(p) or p in ("map", "offset", "seed")))}

    def _rebuild(self, slot, build):
        """The step's operators in this direction, built again with `build` over what was built with before"""
        st = slot.step
        kept = {p: v for p, v in slot.params.items() if st.is_load_arg(p) or st.controls.get(p) == _ctl.RESTART
                or (p in DEFINITION and any(st.is_load_arg(q) for q in (*slot.params, *build)))}
        new = st.rebuild({**kept, **build})
        return [op for _, op in (new.rx if self.direction == "rx" else new.tx)]

    @staticmethod
    def _control(op, live):
        if live and hasattr(op, "control"):
            op.control(**live)

    def _apply(self, slot, params, pos):
        """Apply controlled parameters to a slot from input position `pos`: in place (live) or by rebuilding (restart)"""
        st = slot.step
        for s in self.slots: # (as built, for reset)
            if s.step is st and s.index not in self._built:
                self._built[s.index] = (s.op, _attrs(s.op))
        params = self._given(st, params)
        build, again, live = self._split(slot, params)
        if again:
            try:
                ops = self._rebuild(slot, build)
            except (ConfigError, ValueError, TypeError, ArithmeticError, FileNotFoundError) as e:
                if self.direction != "rx" or not any(st.is_load_arg(p) for p in build):
                    raise
                # (arguments a header gave that its definition refuses: a header read wrong, most likely)
                self._report("refused", step=st.id, params=build, at=pos, error=str(e))
                params = {p: v for p, v in params.items() if p not in build}
                build, again, live = self._split(slot, params)
        if again:
            mine = [s for s in self.slots if s.step is st]
            ops_old = [s.op for s in mine]
            if len(ops) != len(mine):
                raise RuntimeError(f"{st.id}: a restart rebuilt {len(ops)} operators for {len(mine)}")
            for s, op in zip(mine, ops):
                s.op, s.rate = op, None
                s.params.update(build)
            self._retired += ops_old
            self._report("restart", step=st.id, params=build, at=pos, discarded=[str(o) for o in ops_old])
        elif build and st.controls.get("name") == _ctl.LIVE:
            getattr(slot.op, "mark_frame", lambda: None)() # Nothing changed: a frame starts here all the same
        try:
            self._control(slot.op, live)
        except (ConfigError, ValueError) as e:
            bad = [p for p in ("offset", "seed") if p in live]
            if self.direction != "rx" or not bad:
                raise
            self._report("refused", step=st.id, params={p: live[p] for p in bad}, at=pos, error=str(e))
            params = {p: v for p, v in params.items() if p not in bad}
            self._control(slot.op, {p: v for p, v in live.items() if p not in bad})
        slot.params.update(params)
        rate = _ctl.rate_of(slot.op, slot.how)
        if rate is None:
            rate = slot.map.rate_at(pos)
        slot.map.add(pos, slot.map.fwd(pos), rate)

    def _accept(self, origin, fields, at, out, span, step, group=None):
        """A publication: log it, and make the changes it drives (and their end, after `span` input items)"""
        key = (origin, int(at), _ctl.field_key(fields))
        if not self._remember(key):
            return
        entry_log = {"step": step, "fields": dict(fields), "at": int(at)}
        if group is not None and int(group) != int(at):
            entry_log["group"] = int(group) # Where the header these fields were read from starts
        self._logent[key] = (origin, entry_log)
        while len(self._logent) > settings.runner.KEYS:
            self._logent.popitem(last=False)
        _control.of(self._stream).log.append(entry_log)
        entry = self.entries.get(step) if origin >= 0 else self.framer
        if entry is None:
            return
        group = (origin, at if group is None else group)
        made = [self._make(entry, origin, fields, at, out, key, group)]
        if span: # (a span of nothing holds nothing to go back from: a header with no payload)
            r = self.slots[origin].map.rate_at(at) if origin >= 0 else 1.0
            made.append(self._make(entry, origin, entry.revert(fields), at + span,
                                   None if out is None else out + span*r, key + ("until",), group))
        made = [c for c in made if c is not None]
        if self.span is not None and origin >= self.span:
            self._fresh += made # Placed once the piece is through (see _settle)
        else:
            for ch in made:
                self._place(ch)

    def _news(self, entry, params):
        """Whether a change {slot: {parameter: value}} is to be made: always, but for an "on_change" entry only when a
        value differs from the last it drove (kept here)"""
        if not entry.on_change:
            return True
        now = {(entry.header, self.slots[i].step.id, p): v for i, ps in params.items() for p, v in ps.items()}
        for i, ps in params.items(): # Before it has driven one: the value the step was built with, where the profile says it
            st = self.slots[i].step
            for p in ps:
                head, dot, key = p.partition(".")
                built = (st.spec.get(head) or {}).get(key, _MISSING) if dot else st.spec.get(p, _MISSING)
                if built is not _MISSING:
                    self._last.setdefault((entry.header, st.id, p), built)
        if all(k in self._last and bool(self._last[k] == v) for k, v in now.items()):
            return False
        self._last.update(now)
        return True

    def _make(self, entry, origin, fields, at, out, key, group):
        values, row = entry.values(fields, self.direction)
        if entry.table is not None and row is None and all(fields.get(k) is not None for k in entry.table.key):
            self._report("no row", step=entry.header, fields=dict(fields), table=entry.table.name, at=at)
        h = self._header_slot(entry)
        params = {}
        for sid, ps in values.items():
            for i in self._step_slots.get(sid, []):
                if i == origin or (origin >= 0 and self.slots[i].step is self.slots[origin].step):
                    continue # A step never drives itself
                if self.direction == "tx" and ((origin < 0 and i > h) or (origin >= 0 and i < origin)):
                    continue # Transmitting, the runner drives up to the header, the header what follows
                params[i] = dict(ps)
        if not params or not self._news(entry, params):
            return None
        ch = Change()
        ch.key, ch.fields, ch.origin, ch.at, ch.params, ch.step = key, dict(fields), origin, at, params, entry.header
        self._seq += 1
        ch.seq = self._seq
        ch.fwd = {i for i in params if i > origin}
        ch.hop, ch.pos = origin + 1, (at if origin < 0 else out)
        if ch.fwd and ch.pos is None:
            ch.fwd = set() # The publisher said none of its output is affected
        ch.group = group
        ch.btargets = sorted((i for i in params if i < origin), reverse=True)
        ch.back, ch.s0, ch.lead = {}, None, False
        if not ch.fwd and not ch.btargets:
            return None
        self.changes.append(ch)
        return ch

    def _place(self, ch, cut=False):
        """Carry a change's position back to the steps before its publisher that it drives. cut: forget what those steps'
        maps say after it (the pass that made them is being re-run with the change), so a later position of the same header
        (the end of its span) carries back through what the change will make of them"""
        if not ch.btargets:
            return
        p, low = ch.at, min(ch.btargets + ([self.span] if self.span is not None else []))
        for j in range(ch.origin - 1, low - 1, -1):
            slot = self.slots[j]
            p = slot.map.back(p)
            if cut:
                slot.map.cut(p)
            if j in ch.params:
                if self.span is None or j < self.span:
                    if p < (slot.in_end or 0):
                        self._report("late", step=slot.step.id, fields=dict(ch.fields), at=p, note="no re-run buffer")
                ch.back[j] = p
                self._provisional(slot, ch.params[j], p)
            if j == self.span:
                ch.s0 = p

    def _settle(self):
        """The changes published in the piece just run: placed, and if any came too late for a step, the group of the
        earliest (the publications of one header), placed again with the maps cut at each. Returns that group, or None.
        Late changes of later groups are forgotten: they came from data the re-run will process again"""
        fresh, self._fresh = self._fresh, []
        for ch in fresh:
            self._place(ch)
        late = [ch for ch in fresh if any(p < (self.slots[i].in_end or 0) for i, p in ch.back.items())]
        if not late:
            return None
        first = min(late, key=lambda c: (c.s0 if c.s0 is not None else min(c.back.values()), c.seq)).group
        sel = sorted((c for c in fresh if c.group == first), key=lambda c: (c.at, c.seq))
        for ch in sel:
            ch.back, ch.s0 = {}, None
            self._place(ch, cut=True)
        drop = {id(c) for c in fresh if c.group != first and c in late}
        self.changes = [c for c in self.changes if id(c) not in drop]
        return sel

    def _back(self, pos, frm, to):
        """A position in slot frm's input, in slot to's input (to <= frm), through the maps of the slots between"""
        p = pos
        for j in range(frm - 1, to - 1, -1):
            p = self.slots[j].map.back(p)
        return p

    def _provisional(self, slot, params, pos):
        """A late change's rate, put in the slot's map now, so later positions carry back through it right"""
        build, _, live = self._split(slot, params)
        if not build and (not live or not hasattr(slot.op, "control")):
            return
        try:
            if build: # (whether or not it differs from now: changes before this one may still be on their way)
                mine = [s for s in self.slots if s.step is slot.step]
                tmp = self._rebuild(slot, build)[mine.index(slot)]
            else:
                tmp = copy.copy(slot.op)
            self._control(tmp, live)
        except (ConfigError, ValueError, TypeError, ArithmeticError, FileNotFoundError):
            return # (refused: _apply says so)
        r = _ctl.rate_of(tmp, slot.how)
        if r is not None and r != slot.map.rate_at(pos):
            slot.map.add(int(round(pos)), slot.map.fwd(pos), r)

    def _report(self, what, **kw):
        if self._stream is not None:
            _control.of(self._stream).reports.append({"what": what, **kw})

    # ---- transmit: the fields of each frame

    def _frames(self, data, fields):
        entry = self.framer
        if isinstance(fields, (list, tuple)):
            self._queue += [dict(f) for f in fields]
            fields = None
        start, end = data.meta.pos, data.meta.pos + len(data)
        if self.next_frame is None:
            self.next_frame = start
        if entry.frame is None: # One frame per call
            if len(data):
                self._accept(-1, self._next_fields(entry, fields), start, start, None, entry.header)
                self.next_frame = end
            return
        while self.next_frame < end:
            f = self._next_fields(entry, fields)
            self._accept(-1, f, self.next_frame, self.next_frame, None, entry.header)
            self.next_frame += entry.frame_items(f)

    def _next_fields(self, entry, fields):
        f = {k: v for k, v in entry.defaults.items() if v is not None}
        if entry.schedule:
            f.update(entry.schedule[self._sched % len(entry.schedule)])
            self._sched += 1
        if self._queue:
            f.update(self._queue.pop(0))
        elif fields:
            f.update(fields)
        return f

    # ---- receive: the re-run span

    def _span_slots(self):
        return self.slots[self.span:self.stop]

    def _owned(self, key):
        return isinstance(key, tuple) and len(key) and id(key[0]) in self._span_ops

    def _segment(self):
        """Items per piece at the span's first step, and how far back checkpoints are kept: from `reach` (header input
        items a field can apply before where it is decoded), carried into the span's units through the current rates"""
        reach = 0.0
        for e in self.entries.values():
            h = self._header_slot(e)
            if not any(i < h for sid in e.drive for i in self._step_slots.get(sid, [])):
                continue
            r = float(e.reach or 256)
            for j in range(h - 1, self.span - 1, -1):
                r /= self.slots[j].map.rate_at(self.slots[j].in_end or 0) or 1.0
            reach = max(reach, r)
        seg = max(settings.runner.MIN_SEGMENT, int(reach) + 1)
        return seg, reach + seg

    def _checkpoint(self, pos, ctx, outs):
        if self.ckpts and self.ckpts[-1].pos == pos:
            self.ckpts.pop()
        c = _Ckpt()
        c.pos, c.call, c.outs = pos, self._calls, outs
        c.ctx = {k: copy.deepcopy(v) for k, v in ctx.items()}
        c.slots = [(s, s.op, _attrs(s.op), s.map.copy(), s.in_end, s.out_next, dict(s.params), s.rate) for s in self._span_slots()]
        st = self._stream
        c.states = {id(s.op): (s.op, copy.deepcopy(st.states.get(s.op))) for s in self._span_slots() if s.op in st.states}
        c.out_pos = {id(s.op): (s.op, st.out_pos.get(s.op)) for s in self._span_slots()}
        c.changes = [ch.copy() for ch in self.changes]
        c.keys = self._added
        c.est = copy.deepcopy(st.est)
        log = _control.of(st).log
        c.log = log.dropped + len(log)
        c.mseq = self._mseq
        c.last = dict(self._last)
        self.ckpts.append(c)

    def _restore(self, c):
        st = self._stream
        for s, op, attrs, m, in_end, out_next, params, rate in c.slots:
            s.op = op
            _set_attrs(op, attrs)
            s.map, s.in_end, s.out_next, s.params, s.rate = m.copy(), in_end, out_next, dict(params), rate
        for s in self._span_slots():
            st.states.pop(s.op, None)
            st.out_pos.pop(s.op, None)
        for op, state in c.states.values():
            st.states[op] = copy.deepcopy(state)
        for op, pos in c.out_pos.values():
            if pos is not None:
                st.out_pos[op] = pos
        self.changes = [ch.copy() for ch in c.changes]
        for _ in range(min(self._added - c.keys, len(self._keys))): # (those remembered since)
            self._keys.popitem()
        self._added = c.keys
        self._last = dict(c.last)
        st.est.clear()
        st.est.update(copy.deepcopy(c.est))
        # What the span published after the checkpoint is published again by the re-run (or was wrong)
        ctl = _control.of(st)
        span_ids = {id(e) for o, e in self._logent.values() if o >= self.span}
        i = max(c.log - ctl.log.dropped, 0)
        ctl.log[i:] = [e for e in ctl.log[i:] if id(e) not in span_ids]
        # So are its messages
        self.messages = [m for m in self.messages if m[1] < self.span or m[0] < c.mseq]

    def _rewind(self, late):
        """Back to the last checkpoint before the earliest late change; None when re-running is given up"""
        ctl = _control.of(self._stream)
        p = min(ch.s0 if ch.s0 is not None else min(ch.back.values()) for ch in late)
        fit = [c for c in self.ckpts if c.pos <= p]
        if fit:
            c = fit[-1]
        else:
            c = self.ckpts[0]
            for ch in late:
                lost = c.pos - (ch.s0 if ch.s0 is not None else c.pos)
                self._report("dropped", step=ch.step, fields=dict(ch.fields), at=ch.at, applied=c.pos, lost=lost,
                             note="the change came after its data left the re-run buffer")
        self.ckpts = self.ckpts[:self.ckpts.index(c) + 1] # What came after it is being re-run
        self._restore(c)
        for k in dict.fromkeys(ch.key[:3] for ch in late): # The header that caused it stays in the log
            e = self._logent.get(k)
            if e is not None and all(x is not e[1] for x in ctl.log):
                ctl.log.append(e[1])
        for ch in late:
            ch = ch.copy()
            for i in list(ch.back):
                ch.back[i] = max(ch.back[i], self.slots[i].in_end if self.slots[i].in_end is not None else ch.back[i])
            if ch.s0 is not None:
                ch.s0 = max(ch.s0, c.pos)
            self.changes.append(ch)
            self._remember(ch.key)
            entry = self.entries.get(ch.step)
            if entry is not None:
                self._news(entry, ch.params)
        ctl.rerun += 1
        return c

    def _run_span(self, D):
        s0 = self.span
        self._span_ops = {id(s.op) for s in self._span_slots()}
        flush = D.flush
        start, end = D.meta.pos, D.meta.pos + len(D)
        base = dict(D.ctx)
        self.buf.append(D)
        ctx = dict(D.ctx)
        outs, cur, first, rewinds = [], start, True, 0
        seg, keep = self._segment()
        while cur < end or first:
            first = False
            cuts = [x.s0 for x in self.changes if x.s0 is not None and cur < x.s0 < end]
            nxt = min([end, (cur//seg + 1)*seg] + [int(round(x)) for x in cuts])
            nxt = max(nxt, cur + 1) if cur < end else end
            self._checkpoint(cur, ctx, len(outs))
            x = self._piece(cur, nxt, ctx, flush and nxt == end, D)
            for i in range(s0, self.stop):
                x = self._run_slot(i, x)
            self._span_ops |= {id(s.op) for s in self._span_slots()}
            outs.append(x)
            ctx = dict(x.ctx)
            late = self._settle()
            if late and rewinds < settings.runner.MAX_REWINDS:
                rewinds += 1
                c = self._rewind(late)
                outs = outs[:c.outs] if c.call == self._calls else []
                ctx = {k: copy.deepcopy(v) for k, v in c.ctx.items()}
                cur, first = c.pos, c.pos >= end
                continue
            elif late:
                for ch in late:
                    self._report("late", step=ch.step, fields=dict(ch.fields), at=ch.at, note="too many re-runs in one call")
            cur = nxt
            self._trim(keep)
        out = self._join(outs) if outs else x
        # Upstream state is this call's; the span's own state is what its last piece left
        merged = {k: v for k, v in base.items() if not self._owned(k)}
        merged.update({k: v for k, v in out.ctx.items() if self._owned(k)}) # (a key an op dropped stays dropped)
        merged[FLUSH] = flush
        out.ctx = merged
        if self.emitted is not None and out.meta.pos < self.emitted: # Re-run from an earlier call: what went out already
            cut = int(self.emitted - out.meta.pos)
            meta = out.meta.fork()
            meta.pos = out.meta.pos + min(cut, len(out))
            f = failed_of(out)
            w = out.weights
            out = type(out)(np.asarray(out.data)[cut:], out.CAT, out.DT, out.ctx, meta, out.REP)
            out.failed = None if f is None else f[cut:]
            out.weights = None if w is None else w[cut:]
        self.emitted = out.meta.pos + len(out)
        _control.of(self._stream).buffer = sum(len(d) for d in self.buf)
        return out

    def _piece(self, a, b, ctx, flush, D):
        """Items a..b of the span's input, from the re-run buffer"""
        parts = [np.asarray(d.data)[max(a - d.meta.pos, 0):max(b - d.meta.pos, 0)] for d in self.buf
                 if d.meta.pos < b and d.meta.pos + len(d) > a]
        arr = np.concatenate(parts) if parts else np.asarray(D.data)[:0]
        meta = D.meta.fork()
        meta.pos = a
        c = dict(ctx)
        c[FLUSH] = bool(flush)
        out = type(D)(arr, D.CAT, D.DT, c, meta, D.REP)
        masks = [(failed_of(d), max(a - d.meta.pos, 0), max(b - d.meta.pos, 0), d) for d in self.buf if d.meta.pos < b and d.meta.pos + len(d) > a]
        if any(m is not None for m, _, _, _ in masks):
            out.failed = np.concatenate([np.zeros(len(np.asarray(d.data)[i:j]), bool) if m is None else m[i:j] for m, i, j, d in masks])
        cut = [(d.weights, max(a - d.meta.pos, 0), max(b - d.meta.pos, 0), len(d)) for d in self.buf
               if d.meta.pos < b and d.meta.pos + len(d) > a]
        out.weights = join_weights([(None if w is None else w[i:j], len(range(n)[i:j])) for w, i, j, n in cut])
        return out

    def _trim(self, keep):
        """Forget checkpoints, and the input before them, further back than a field can reach (the last two stay)"""
        if len(self.ckpts) > 2:
            newest = self.ckpts[-1].pos
            while len(self.ckpts) > 2 and self.ckpts[0].pos < newest - keep:
                self.ckpts.pop(0)
        if self.ckpts:
            oldest = self.ckpts[0].pos
            self.buf = [d for d in self.buf if d.meta.pos + len(d) > oldest] or self.buf[-1:]
