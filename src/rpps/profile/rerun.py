"""The re-run span: checkpoints, and going back to one for a change that arrived late (rpps.profile.runner): a part of Runner

Rerun owns the checkpoints (`ckpts`) and the span's input kept back (`buf`).
"""
from typing import TYPE_CHECKING, Any
import copy
from enum import Enum
from types import SimpleNamespace

import numpy as np

from ..base import control as _control
from ..base.rpps import FLUSH, failed_of, join_weights
from . import blocks
from . import settings

_AS_IS = frozenset((int, float, complex, str, bytes, bool, type(None)))

def _snapshot(v, memo=None):
    """`copy.deepcopy(v)` of what a stream's states hold (namespaces, dicts, lists, arrays, numbers), several times faster:
    a checkpoint is made at each piece of a burst. Anything else is deep-copied"""
    t = v.__class__
    if t in _AS_IS or isinstance(v, (np.generic, Enum)):
        return v
    memo = {} if memo is None else memo # (as deepcopy's: what is held twice is copied once)
    got = memo.get(id(v))
    if got is not None:
        return got
    if t is dict:
        got = memo[id(v)] = {}
        for k, x in v.items():
            got[k] = _snapshot(x, memo)
    elif t is SimpleNamespace:
        got = memo[id(v)] = SimpleNamespace()
        for k, x in v.__dict__.items():
            got.__dict__[k] = _snapshot(x, memo)
    elif t is list:
        got = memo[id(v)] = []
        got.extend(_snapshot(x, memo) for x in v)
    elif t is np.ndarray and not v.dtype.hasobject:
        got = memo[id(v)] = v.copy(order="K")
    else:
        got = copy.deepcopy(v, memo)
    return got

class _Ckpt:
    __slots__ = ("pos", "ctx", "slots", "states", "out_pos", "changes", "keys", "call", "outs", "est", "log", "mseq", "last")

class Rerun:
    """Runner's re-run span: see the module"""
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...

    def _start_rerun(self):
        self.ckpts, self.buf = [], []
        self._span_ops = set()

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
            if not any(i < h for sid in e.drive for i in self.step_slots.get(sid, [])):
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
        c.ctx = {k: _snapshot(v) for k, v in ctx.items()}
        c.slots = [(s, s.op, s.op.params_snapshot(), s.map.copy(), s.in_end, s.out_next, dict(s.params), s.rate) for s in self._span_slots()]
        st = self._stream
        c.states = {id(s.op): (s.op, _snapshot(st.states.get(s.op))) for s in self._span_slots() if s.op in st.states}
        c.out_pos = {id(s.op): (s.op, st.out_pos.get(s.op)) for s in self._span_slots()}
        c.changes = [ch.copy() for ch in self.changes]
        c.keys = self._added
        c.est = _snapshot(st.est)
        log = _control.of(st).log
        c.log = log.dropped + len(log)
        c.mseq = self._mseq
        c.last = dict(self._last)
        self.ckpts.append(c)

    def _restore(self, c):
        st = self._stream
        for s, op, attrs, m, in_end, out_next, params, rate in c.slots:
            s.op = op
            op.params_restore(attrs)
            s.map, s.in_end, s.out_next, s.params, s.rate = m.copy(), in_end, out_next, dict(params), rate
        for s in self._span_slots():
            st.states.pop(s.op, None)
            st.out_pos.pop(s.op, None)
        for op, state in c.states.values():
            st.states[op] = _snapshot(state)
        for op, pos in c.out_pos.values():
            if pos is not None:
                st.out_pos[op] = pos
        self.changes = [ch.copy() for ch in c.changes]
        for _ in range(min(self._added - c.keys, len(self._keys))): # (those remembered since)
            self._keys.popitem()
        self._added = c.keys
        self._last = dict(c.last)
        st.est.clear()
        st.est.update(_snapshot(c.est))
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
        whole = flush and len(D) <= settings.runner.WHOLE
        x = None
        while cur < end or first:
            first = False
            cuts = [x.s0 for x in self.changes if x.s0 is not None and cur < x.s0 < end]
            # (a packet's burst has one header, so one re-run: pieces would only cost. A buffer of many frames re-runs
            # again and again, each time from its last checkpoint: pieces keep that near)
            piece = end if whole and rewinds < 2 else (cur//seg + 1)*seg
            nxt = min([end, piece] + [int(round(x)) for x in cuts])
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
                ctx = {k: _snapshot(v) for k, v in c.ctx.items()}
                cur, first = c.pos, c.pos >= end
                continue
            elif late:
                for ch in late:
                    self._report("late", step=ch.step, fields=dict(ch.fields), at=ch.at, note="too many re-runs in one call")
            cur = nxt
            self._trim(keep)
        out = blocks.join(outs) if outs else x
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
