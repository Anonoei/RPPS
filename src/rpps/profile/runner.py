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

The runner is in parts: rpps.profile.changes (the changes), rpps.profile.rerun (the re-run span),
rpps.profile.units (frames cut into messages), rpps.profile.blocks (blocks cut and joined).
"""
from typing import TYPE_CHECKING, Any
import copy

import numpy as np

from ..events import checkpoint
from .. import events
from ..errors import ConfigError
from ..base.rpps import FLUSH
from ..base.data import expect
from ..base.meta import timed
from ..base import dtype
from . import blocks
from . import control as _ctl
from .changes import ChangeControl
from .rerun import Rerun
from .units import MessageUnits
from ..base import control as _control
from .steps import STAGE, DECODE
from . import settings
from .. import _strings
_s = _strings.of(__name__)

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

def _taken(reports, op):
    """op's entries of a control list, taken out of it (the list itself stays: another thread may be adding to it)"""
    mine = [r for r in reports if r[0] is op]
    for r in mine:
        reports.remove(r)
    return mine

class Reporting:
    """A receiver that says what it does as `rp.events.StreamEvent`s: its stages' own, and "found" or "failed" for each
    frame, when given a `progress` (Profile.rx(progress=)). A runner defines `_call` (a block through it) and `_new_messages`
    (the frames since the last)"""
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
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

class Runner(ChangeControl, Rerun, Reporting):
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
        self.profile = profile if profile is not None else name
        self._built = {} # {slot: (operator, attributes)} as built, of those a control has changed
        self.entries = dict(entries or {})
        self.step_slots = {}
        for s in self.slots:
            self.step_slots.setdefault(s.step.id, []).append(s.index)
        self.entries = {h: e for h, e in self.entries.items() if h in self.step_slots and e.on in ("both", direction)}
        # Transmit: the entries whose fields the runner publishes, frame by frame, each counting its frames where its
        # `frame_step` reads (the first step): one a layer (a section's header, then the BBFRAMEs its packets fill)
        self.framers = {}
        if direction == "tx":
            framers = [e for e in self.entries.values() if e.schedule or e.frame is not None] or list(self.entries.values())
            if len(framers) > 1 and any(e.frame is None and not e.schedule for e in framers):
                raise ConfigError(_s.several_controls_could_frame_the_transmit(name=name, e_header_for=[e.header for e in framers]))
            for e in framers:
                if e.frame_step is not None and e.frame_step not in self.step_slots:
                    raise ConfigError(_s.controls_frame_step_is_no_step(name=name, e_header=e.header, e_frame_step=e.frame_step, sorted_step_slots=sorted(self.step_slots)))
                at = self.step_slots[e.frame_step][0] if e.frame_step is not None else 0
                if at in self.framers.values():
                    raise ConfigError(_s.controls_both_frame_step_on_transmit(name=name, h_for_h=[h for h, a in self.framers.items() if a == at] + [e.header], slots_at_step=self.slots[at].step.id))
                self.framers[e.header] = at
        self._frame_fields = {}
        # Receive: the re-run span, from the earliest step a header drives that comes before the header
        self.span = None
        if direction == "rx":
            for e in self.entries.values():
                h = self._header_slot(e)
                for sid, ps in e.drive.items():
                    if all(isinstance(v, dict) and v.get("on", "both") == "tx" for v in ps.values()):
                        continue # (it drives that step only transmitting)
                    for i in self.step_slots.get(sid, []):
                        if i < h:
                            self.span = i if self.span is None else min(self.span, i)
        # Steps whose output is a run of fixed-size frames ({"message": {"bits": n, "kind": k, "check": true, "fields":
        # a schema, rpps.link.fields: [{"name", "from", "bits"}, ...]}} in the profile: TS packets, transfer frames): the runner cuts it into messages, from
        # the step's last op. check: a decoder before it reports failures (an RS), so no failed mask means all good
        units = {}
        if direction == "rx":
            for sid, idx in self.step_slots.items():
                spec = self.slots[idx[-1]].step.spec.get("message")
                if spec:
                    if self.span is not None and idx[-1] >= self.span:
                        raise ConfigError(_s.step_cuts_messages_inside_the_re(name=name, sid=sid))
                    units[idx[-1]] = spec
        self.units = MessageUnits(units)
        self.stop = len(self.slots) # Slots this runner runs itself: a parallel runner stops where its region starts
        # What each operator's flags say before a stream (Pipe.STREAM_FLAGS: kept on the operator, not in the stream)
        self._flags = [(s.op, s.op.stream_flags()) for s in self.slots]
        self._start()

    def front(self, cut_last=False):
        """How many of the first slots run apart from the rest, on the stream alone: no header is read from them or drives
        them, and nothing about them belongs to a message, a re-run or a quality monitor. What runs frame-parallel or many
        streams at once starts from these. cut_last: a last step that cuts messages counts (whoever runs it cuts them)"""
        from ..sync.quality import Monitor
        if self.span is not None: # (a re-run takes checkpoints of what every step estimated)
            return 0
        units = [i for i in self.units if not (cut_last and i == len(self.slots) - 1)]
        held = [self.stop, *units]
        held += [self._header_slot(e) for e in self.entries.values()]
        held += [i for e in self.entries.values() for sid in e.drive for i in self.step_slots.get(sid, [])]
        # (a message carries the quality measured last: the monitor stays with the steps that emit them)
        held += [i for i, s in enumerate(self.slots) if isinstance(s.op, Monitor)]
        return min(held)

    def after(self, n):
        """A runner of the slots from `n` on: its input is what the first n give. This runner's slots move to it"""
        tail = self.slots[n:]
        for k, slot in enumerate(tail):
            slot.index = k
        return Runner(tail, self.name, self.entries, self.direction, profile=self.profile)

    def _start(self):
        """What a stream leaves in the runner, as it is before the first block"""
        self.messages, self._mseq, self._handed, self._input, self._said = [], 0, {}, (1.0, 0.0), ()
        self._delay0 = None # The delay [s] the input came with, which whoever gave it takes off its positions
        self.ctx = None
        self._calls = 0
        self.emitted = None
        self._stream = None
        self._start_changes()
        self._start_rerun()

    def reset(self):
        """Ready for a new stream, as a new runner is: positions, held items, changes and messages not taken are dropped,
        and what controls changed is put back. The operators and the codes they loaded stay, so it is much quicker than
        building one. Give the next block as a new `rp.Data` (its stream holds the stages' state)"""
        for i, (op, attrs) in self._built.items():
            op.params_restore(attrs)
            self.slots[i].op = op
        self._built = {}
        for op, flags in self._flags:
            op.params_restore(flags)
        for slot in self.slots:
            slot.restart()
        self.units.reset()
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

    # ---- one call

    def _call(self, data, fields=None):
        data, s0 = self._begin(data, fields)
        return self._finish(self._run_to(data, s0))

    def blocks(self, data, fields=None, limit=None):
        """A transmitter's output a block at a time: what `runner(data, fields)` gives, in blocks of about `limit` items
        (settings.runner.OUT_BLOCK) at most, each made and given up before the next: a step that makes many items of each
        it takes (a code spread over a period, a pulse shaped) is given its input a piece at a time, from the first step
        after the framing. Joined (rpps.profile.blocks.join) they are what the call gives"""
        limit = settings.runner.OUT_BLOCK if limit is None else limit
        data, s0 = self._begin(data, fields)
        if self.direction != "tx" or s0 < self.stop:
            yield self._finish(self._run_to(data, s0))
            return
        last = None
        for last in self._sliced(data, 0, s0, limit):
            yield self._finish(last)
        if last is not None:
            self.ctx = dict(last.ctx)

    def _run_to(self, data, s0):
        for i in range(s0):
            data = self._run_slot(i, data)
        if s0 < self.stop:
            data = self._run_span(data)
        self.ctx = dict(data.ctx)
        return data

    def _sliced(self, data, i, s0, limit):
        """Slots i to s0 on data, each slot's input cut where its output would pass `limit` items: the blocks the last gives"""
        if i >= s0:
            yield data
            return
        expand = 1.0
        for slot in self.slots[i:s0]:
            expand *= slot.map.r0
        n = len(data)
        if limit and n > 1 and i > max(self.framers.values(), default=-1) and n*expand > limit:
            step, ctx = max(1, int(limit/expand)), data.ctx
            for a in range(0, n, step):
                b = min(a + step, n)
                piece = blocks.cut(data, a, b, ctx, data.flush and b == n)
                for out in self._sliced(self._run_slot(i, piece), i + 1, s0, limit):
                    ctx = out.ctx # (the state of every step, on to the next piece)
                    yield out
        else:
            yield from self._sliced(self._run_slot(i, data), i + 1, s0, limit)

    def _begin(self, data, fields):
        """Before the steps: the block as the runner takes it, and where its own steps end"""
        self._calls += 1
        if self.direction == "tx" and data.DT == dtype.BYTES: # Bits from here on: a frame's items and every position
            meta = data.meta.fork() # are in bits, whatever a call gave (a link step counts its input in bits)
            meta.pos = data.meta.pos*8 # (Fs stays: a transmitter's input rate is its bits', bytes given or bits)
            data = data.derive(np.unpackbits(np.asarray(data.data, np.uint8)).astype(bool), data.CAT, dtype.BITS, ctx=data.ctx,
                               meta=meta, rep=data.REP)
        self._stream = data.meta.stream
        self._input = (data.meta.Fs or 1.0, data.meta.cf)
        if self._delay0 is None:
            self._delay0 = data.meta.delay or 0.0
        self._forget()
        if self.ctx is not None:
            ctx = dict(self.ctx)
            ctx[FLUSH] = data.ctx.get(FLUSH, False)
            given, data = data, data.derive(data.data, data.CAT, data.DT, ctx=ctx, rep=data.REP)
            data.weights, data.csi = given.weights, given.csi # (the same items: their reliability stays with them)
        if len(self.framers) > 1 and fields and (not isinstance(fields, dict) or set(fields) - set(self.framers)):
            raise ConfigError(_s.several_controls_frame_the_transmit_side(name=self.name, sorted_framers=sorted(self.framers), fields=fields))
        self._frame_fields = {h: ((fields or {}).get(h) if len(self.framers) > 1 else fields) for h in self.framers}
        if fields and not self.framers:
            raise ConfigError(_s.given_fields_but_no_header_s(name=self.name, fields=fields))
        return data, (self.span if self.span is not None else self.stop)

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

    def __radd__(self, data):
        """`block + runner`, so a runner goes where a stage does: `for out in src(n) + p.rx()`"""
        return self(data)

    def _finish(self, data):
        """What the runner does with what its own slots gave (a parallel runner hands it to its region)"""
        return data

    def _run_slot(self, i, data):
        """Slot i on a block: split where changes for it fall, apply them in between, then carry the others' positions on"""
        checkpoint()
        slot = self.slots[i]
        for h, at in self.framers.items(): # (framed where the first step it drives reads)
            if at == i:
                self._frames(self.entries[h], data, self._frame_fields.pop(h, None))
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
        # (one at the end waits for the next block; transmitting, an empty block takes those at its place: a frame of fields
        # alone, before the next frame's at the same place)
        here = self.direction == "tx" and start == end
        todo = sorted((int(round(p)), s, ch) for p, s, ch in todo if int(round(p)) < end or here and int(round(p)) == end)
        idle = self._idle(slot, i, todo)
        starts = self._starts_only(slot, i, data, todo, idle)
        out = None if starts is None else self._run_frames(slot, data, starts)
        if out is not None:
            for _, seq, ch in todo:
                if seq not in idle:
                    slot.params.update(self._given(slot.step, ch.params[i]))
                if i in ch.back:
                    del ch.back[i]
                else:
                    ch.fwd.discard(i)
            return self._went(slot, i, out, end)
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
                    self.apply_params(slot, ch.params[i], a)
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
            piece = data if len(segments) == 1 and not self._retired else blocks.cut(data, a - start, b - start, ctx, flush and b == end)
            out = self._run_op(slot, piece, restarted)
            ctx = dict(out.ctx)
            outs.append(out)
        for _, _, ch in todo[k:]: # (idle ones past the last cut: done here, so they go on to the slots after)
            if i in ch.back:
                del ch.back[i]
            else:
                ch.fwd.discard(i)
        return self._went(slot, i, blocks.join(outs), end)

    def _starts_only(self, slot, i, data, todo, idle):
        """The item offsets of the block where frames start, when that is all the changes in it say and there are several:
        the operator may then take them in one call (decode_frames) instead of the block being cut at each. None: not so"""
        if (len(todo) < 2 or slot.how != DECODE or not hasattr(slot.op, "decode_frames") or self.direction != "rx"
                or (self.span is not None and i >= self.span) or i in self.units or data.weights is not None
                or data.csi is not None or _ctl.rate_of(slot.op, slot.how) is None):
            return None
        st, start, at = slot.step, data.meta.pos, set()
        if st.controls.get("frame") != _ctl.LIVE or st.is_load_arg("frame"):
            return None
        for p, seq, ch in todo:
            if seq in idle:
                continue
            if p < start or set(self._given(st, ch.params[i])) != {"frame"}:
                return None
            at.add(p - start)
        return sorted(at) if len(at) > 1 else None

    def _run_frames(self, slot, data, starts):
        """The block through the slot's operator in one call, frames starting at `starts`; None: it can't as it is set up.
        What it reports is placed as if each piece had been run: a frame start is an anchor of the slot's map, then what the
        operator said of that frame"""
        op = slot.op
        expect(op, data, op.takes(False), False)
        self._keep_built(slot)
        out = timed(self._stream, op, op.decode_frames, data, starts)
        if out is None:
            return None
        rate = _ctl.rate_of(op, slot.how)
        m = out.meta.fork()
        if slot.out_next is None:
            slot.out_next = int(round(data.meta.pos*rate))
        m.pos = slot.out_next
        slot.out_next += len(out)
        out.meta = m
        ctl = self._stream.control
        messages = _taken(ctl.messages, op) if ctl is not None and ctl.messages else ()
        anchors = _taken(ctl.anchors, op) if ctl is not None and ctl.anchors else ()
        if not slot.map and not starts[0] == 0:
            slot.map.add(data.meta.pos, out.meta.pos, rate)
        k = 0
        anchors = sorted(anchors, key=lambda a: a[1]) # (stable: those of one place stay in the order said)
        for s in starts:
            p = data.meta.pos + s
            while k < len(anchors) and anchors[k][1] < p:
                _, at, o, r, back = anchors[k]
                slot.map.add(at, out.meta.pos + o, r if r is not None else rate, back)
                k += 1
            slot.map.add(p, slot.map.fwd(p), rate)
        for _, at, o, r, back in anchors[k:]:
            slot.map.add(at, out.meta.pos + o, r if r is not None else rate, back)
        for op_, kind, fields, bits, ok, at, frame in messages:
            self._message(slot, kind, fields, bits, ok, at, op_.check_name, frame)
        if ctl is not None and ctl.published:
            for _, fields, at, o, span, group in _taken(ctl.published, op):
                self._accept(slot.index, fields, at, None if o is None else out.meta.pos + o, span, slot.step.id, group)
        return out

    def _went(self, slot, i, out, end):
        """After a slot ran a block ending at `end` of its input, giving `out`: changes waiting at it go on"""
        slot.in_end = max(slot.in_end, end)
        # Changes waiting at this slot's input go on to its output once the slot has read past them
        for ch in self.changes:
            if ch.hop == i and i not in ch.fwd and ch.fwd and ch.pos < slot.in_end:
                lead = ch.lead or (ch.origin < 0 and self.direction == "tx" and getattr(slot.op, "LEADS_FRAME", False))
                ch.pos, ch.hop = (slot.map.before if lead else slot.map.fwd)(ch.pos), i + 1 # (lead: ahead of what the
                # step puts in at the frame's start, its own fields)
        unplaced = {id(ch) for ch in self._fresh} # (published in this piece: their back targets are set once it is through)
        self.changes = [ch for ch in self.changes if ch.fwd or ch.back or id(ch) in unplaced]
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
        if (not slot.map and (len(piece) or len(out))) or (restarted and how != STAGE): # (a rebuilt pipe: what the old one held gave no output)
            slot.map.add(piece.meta.pos, out.meta.pos, rate or 1.0)
        ctl = self._stream.control # (its lists are emptied in place: a parallel runner's front reports from two threads)
        if ctl is not None and ctl.messages:
            for op_, kind, fields, bits, ok, at, frame in _taken(ctl.messages, op):
                self._message(slot, kind, fields, bits, ok, at, op_.check_name, frame)
        if ctl is not None and (ctl.anchors or ctl.published):
            for _, at, o, r, back in _taken(ctl.anchors, op):
                slot.map.add(at, out.meta.pos + o, r if r is not None else (rate or slot.map.rate_at(at)), back)
            for _, fields, at, o, span, group in _taken(ctl.published, op):
                self._accept(slot.index, fields, at, None if o is None else out.meta.pos + o, span, slot.step.id, group)
        if slot.index in self.units: # (after the anchors: they place its frames)
            self.units.cut(slot, out, self._message)
        return out

    # ---- messages

    def _message(self, slot, kind, fields, bits, ok, at, check=None, frame=None):
        """A frame a slot's op emitted, at position `at` of its input: placed in the runner's input, kept until taken.
        check: the definition behind ok; frame: (the whole frame's bits, {part: (first bit, bits)}) when the op gave it"""
        from .message import Message
        sample = int(round(self.back(at, slot.index, 0) - self._search_delay(slot.index)*self._input[0]))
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

    def _search_delay(self, index):
        """The delay [s] in the positions of slot `index`'s input. A preamble search anchors them where it found the
        frame, in its own input's samples: late by the filters before it"""
        from ..sync import Preamble
        for s in reversed(self.slots[:index]):
            if isinstance(s.op, Preamble):
                est = self._stream.est.get(s.op.name) or {}
                if est.get("found"):
                    return est["delay"] - (self._delay0 or 0.0)
        return 0.0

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

    # ---- changes

    def _report(self, what, **kw):
        if self._stream is not None:
            _control.of(self._stream).reports.append({"what": what, **kw})

    # ---- transmit: the fields of each frame

    # ---- receive: the re-run span
