"""Header-driven changes on their way to the steps they drive (rpps.profile.runner, rpps.profile.control): a part of Runner

ChangeControl owns the changes waiting (`changes`), the publications already seen, and what a control has changed of the
operators as built. It decides how each change is taken (live, rebuilt, refused) and applies it where the runner's
slots reach its position.
"""
import copy
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

from .. import _strings
from ..base import control as _control
from ..errors import ConfigError
from . import control as _ctl
from . import settings

_s = _strings.of(__name__)

DEFINITION = ("name", "mapping", "params") # With load arguments in use, these build the step again too
_MISSING = object()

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

class ChangeControl:
    """Runner's changes: see the module"""
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...

    def _start_changes(self):
        self.changes, self._keys, self._logent, self._seq = [], OrderedDict(), OrderedDict(), 0
        self._outside = set() # `_signature` of the outside changes added: all of them waiting are among these
        self._added = 0 # Keys ever remembered (a checkpoint's place among them)
        self._last = {} # {(header, step, parameter): value} an "on_change" entry drove last
        self._fresh = []
        self._retired = [] # Operators a restart replaced, whose state is still to be dropped
        self._framing = {} # {framer's header: {"next", "sched", "queue", "counted"}}

    def _header_slot(self, entry):
        return self.step_slots[entry.header][-1]

    def _remember(self, key):
        """A publication seen; False when it was already"""
        if key in self._keys:
            return False
        self._keys[key] = None
        self._added += 1
        while len(self._keys) > settings.runner.KEYS:
            self._keys.popitem(last=False)
        return True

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

    def _from_outside(self, key, fields, pos, params, step, lead=False):
        """A change that comes from outside this runner: `fields` (what it says), `params` {slot: values} from `pos` of
        its input, `step`: what made it"""
        ch = Change()
        ch.key, ch.fields, ch.origin, ch.at, ch.params, ch.step = key, dict(fields), -1, pos, params, step
        self._seq += 1
        ch.seq = self._seq
        ch.fwd, ch.hop, ch.pos = set(params), 0, pos
        ch.group, ch.btargets, ch.back, ch.s0, ch.lead = (-1, pos), [], {}, None, lead
        return ch

    def inject(self, entry, fields, pos, key, lead=False):
        """Fields a step outside this runner published (another branch's header, a burst cutter's labels), driving this
        runner's steps from `pos` of its input, as its own header's would"""
        if not self._remember(key):
            return
        values, _ = entry.values(fields, self.direction)
        params = {i: dict(ps) for sid, ps in values.items() for i in self.step_slots.get(sid, [])}
        if not params or not self._news(entry, params):
            return
        self._add_change(self._from_outside(key, fields, pos, params, entry.header, lead))

    @staticmethod
    def _signature(ch):
        """What two changes from outside must share for one to replace the other"""
        return ch.pos, ch.at, ch.lead, frozenset((i, frozenset(ps)) for i, ps in ch.params.items())

    def _note_outside(self, ch):
        self._outside.add(self._signature(ch))
        if len(self._outside) > 2*len(self.changes) + 64: # (those long applied: forgotten)
            self._outside = {self._signature(c) for c in self.changes if c.origin == -1 and c.hop == 0}
            self._outside.add(self._signature(ch))

    def _add_change(self, ch):
        """A change from outside, waiting for its position. One still untouched at the same place that sets the same
        parameters of the same slots is dropped: this one sets them all over again (a branch that reads nothing, its
        `select` never holding, would otherwise keep every frame's). Those waiting are only searched when one like it was
        added before (a trunk may leave thousands for a branch)"""
        sig = self._signature(ch)
        if sig in self._outside:
            for k in range(len(self.changes) - 1, -1, -1):
                old = self.changes[k]
                if (old.pos == ch.pos and old.origin == -1 and old.hop == 0 and not old.back and old.fwd == ch.fwd
                        and self._signature(old) == sig):
                    del self.changes[k]
                    break
        self.changes.append(ch)
        self._note_outside(ch)

    def drive(self, sid, params, pos, key, now=False):
        """Parameters of step `sid` set from `pos` of this runner's input (a transmitter's frame: rpps.profile.branch_tx);
        those of the runner's first operator at once, so a call with no items (a header with no payload) takes them.
        now: all of them at once (frames that give the runner no items have no positions to tell them apart)"""
        slots = {i: dict(params) for i in self.step_slots.get(sid, [])}
        if now:
            for i, ps in slots.items():
                self.apply_params(self.slots[i], ps, pos)
            return
        if 0 in slots:
            self.apply_params(self.slots[0], slots.pop(0), pos)
        if not slots or not self._remember(key):
            return
        ch = self._from_outside(key, params, pos, slots, sid)
        self.changes.append(ch)
        self._note_outside(ch)

    def to_input(self, pos):
        """A position in this runner's output, in its input (the stream it was given)"""
        return self.back(pos, len(self.slots), 0)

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
        if live:
            op.control(**live)

    def _mine(self, slot, live):
        """Of a step's live values, those for this operator of it: a step of several (a try's transmit chain) is given a
        header's fields, which its coders are not. What none of them takes stays, and is refused"""
        ops = [s.op for s in self.slots if s.step is slot.step]
        if len(ops) < 2:
            return live
        def takes(op, p):
            return p in op.CONTROLS
        return {p: v for p, v in live.items() if takes(slot.op, p) or not any(takes(o, p) for o in ops)}

    def _keep_built(self, slot):
        """The step's operators as built, for reset, before the first change to them"""
        for s in self.slots:
            if s.step is slot.step and s.index not in self._built:
                self._built[s.index] = (s.op, s.op.params_snapshot())

    def apply_params(self, slot, params, pos):
        """Apply controlled parameters to a slot from input position `pos`: in place (live) or by rebuilding (restart)"""
        st = slot.step
        self._keep_built(slot)
        params = self._given(st, params)
        build, again, live = self._split(slot, params)
        ops = None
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
                raise RuntimeError(_s.a_restart_rebuilt_operators_for(st_id=st.id, len_ops=len(ops), len_mine=len(mine)))
            for s, op in zip(mine, ops):
                s.op, s.rate = op, None
                s.params.update(build)
            self._retired += ops_old
            self._report("restart", step=st.id, params=build, at=pos, discarded=[str(o) for o in ops_old])
        elif build and st.controls.get("name") == _ctl.LIVE:
            slot.op.mark_frame() # Nothing changed: a frame starts here all the same
        if self.direction == "tx" and any(st.is_load_arg(p) for p in params):
            slot.op.mark_frame() # (arguments given a transmitter's frame: it starts over, the operator a new one or not)
        live = self._mine(slot, live)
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
        entry = self.entries.get(step)
        if entry is None:
            return
        group = (origin, at if group is None else group)
        made = [self._make(entry, origin, fields, at, out, key, group)]
        if span and not entry.hold: # (a span of nothing holds nothing to go back from: a header with no payload)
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
            for i in self.step_slots.get(sid, []):
                if i == origin or (origin >= 0 and self.slots[i].step is self.slots[origin].step):
                    continue # A step never drives itself
                if self.direction == "tx" and origin >= 0 and i < origin:
                    continue # Transmitting, the runner drives up to the header, the header what follows (but for the
                if self.direction == "tx" and origin < 0 and i > h: # framer's own fields the header hasn't: a PID)
                    own = set(getattr(self.slots[h].op, "values", ()))
                    ps = {p: v for p, v in ps.items()
                          if (nm := _ctl.source_names(entry.drive[sid][p])) and nm <= set(fields) and not nm & own}
                    if not ps:
                        continue
                params[i] = dict(ps)
        if not params or not self._news(entry, params):
            return None
        ch = Change()
        ch.key, ch.fields, ch.origin, ch.at, ch.params, ch.step = key, dict(fields), origin, at, params, entry.header
        self._seq += 1
        ch.seq = self._seq
        first = self.framers[entry.header] if origin < 0 else origin + 1 # (a framer's: where its frames are counted)
        ch.fwd = {i for i in params if i >= first}
        ch.hop, ch.pos = first, (at if origin < 0 else out)
        if ch.fwd and ch.pos is None:
            ch.fwd = set() # The publisher said none of its output is affected
        ch.group = group
        later = entry.delayed(fields) if "until" not in key else None
        if later is not None: # The steps around the header change at a point of the frame, not at its payload's start
            if origin >= 0:
                ch.at = group[1] + later
            elif ch.pos is not None:
                ch.pos = at + later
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

    def back(self, pos, frm, to):
        """A position in slot frm's input, in slot to's input (to <= frm), through the maps of the slots between"""
        p = pos
        for j in range(frm - 1, to - 1, -1):
            p = self.slots[j].map.back(p)
        return p

    def _provisional(self, slot, params, pos):
        """A late change's rate, put in the slot's map now, so later positions carry back through it right"""
        build, _, live = self._split(slot, params)
        if not build and (not live or not slot.op.controllable):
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

    def _frames(self, entry, data, fields):
        """A framer's frames over a block its first step reads: each frame's fields published at its start"""
        st = self._framing.setdefault(entry.header, {"next": None, "sched": 0, "queue": [], "counted": 0})
        if isinstance(fields, (list, tuple)):
            st["queue"] += [dict(f) for f in fields]
            fields = None
        start, end = data.meta.pos, data.meta.pos + len(data)
        if st["next"] is None:
            st["next"] = start
        if entry.frame in (None, "call"): # One frame per call (with no data, given fields: a frame of them alone)
            if len(data) or fields:
                self._accept(-1, self._next_fields(entry, st, fields), start, start, None, entry.header)
                st["next"] = end
            return
        while st["next"] < end:
            f = self._next_fields(entry, st, fields)
            self._accept(-1, f, st["next"], st["next"], None, entry.header)
            st["next"] += entry.frame_items(f)

    @staticmethod
    def _next_fields(entry, st, fields):
        f = {k: v for k, v in entry.defaults.items() if v is not None}
        f.update({k: st["counted"] % m for k, m in entry.counts.items()})
        st["counted"] += 1
        if entry.schedule:
            f.update(entry.schedule[st["sched"] % len(entry.schedule)])
            st["sched"] += 1
        if st["queue"]:
            f.update(st["queue"].pop(0))
        elif fields:
            f.update(fields)
        return f
