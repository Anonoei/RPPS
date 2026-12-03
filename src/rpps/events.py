"""What long work is doing, as it does it: the events a `progress` callback is given

    rp.analysis.profile(source, progress=print)         # a line an event
    def progress(ev):
        if ev.kind == "done":
            show(ev.profile)
        else:
            bar(ev.percent, ev.remaining)

An Event holds what any long work has: `kind` and `what` (in words), `done` of `total` where it counts something,
`elapsed` (seconds since it began), `percent` (0-100 of the whole, never back), `remaining` (estimated seconds left,
None until it can be judged) and `profile` (the processing chain concerned, or the result). The kinds in common:

    read      input read
    trying    what is being tried
    found     something that holds
    done      a result is final

What only one kind of work knows goes in a subclass that says where it is (`where`): rpps.analysis.SignalEvent adds
the signal and its frequency, and kinds of its own. A callback written for Event reads every subclass.

The callback runs on the caller's thread (work done in other processes has its events brought there). One that raises
ends the work with its exception. str(event) stays within 80 columns.

For code that does work: `emit` does nothing unless a caller is `watching`, which also says what Event class the work
makes. The sink, and the fields `on` gives the events of what is at hand, are context variables, so nothing is passed
down to it. `advance` says how far the run is; inside `within`, an event's `done` of `total` advances it too.
"""
import textwrap
import time
from contextlib import contextmanager
from contextvars import ContextVar

WIDTH = 79 # The longest line str(event) gives

def _span(seconds):
    return f"{seconds:.0f}s" if seconds < 100 else f"{seconds/60:.0f}m"

class Event:
    """One thing some work did or is doing (see the module)"""
    __slots__ = ("kind", "what", "done", "total", "elapsed", "percent", "remaining", "profile")

    def __init__(self, kind, what="", done=None, total=None, elapsed=0.0, percent=0.0, remaining=None, profile=None):
        self.kind, self.what = kind, what
        self.done, self.total = done, total
        self.elapsed, self.percent, self.remaining = elapsed, percent, remaining
        self.profile = profile

    def where(self):
        """What it concerns, in words ("": the whole of the work)"""
        return ""

    def __str__(self):
        left = "" if self.remaining is None or self.percent >= 100 else f"~{_span(self.remaining)} left"
        head = f"{int(self.percent):3d}% {self.elapsed:6.1f}s {left:<10} "
        count = "" if self.total is None else f" {self.done}/{self.total}"
        where = self.where()
        return textwrap.fill(f"{head}{self.kind:<8} {where + ': ' if where else ''}{self.what}{count}", WIDTH,
                             subsequent_indent=" "*len(head), break_on_hyphens=False)

    __repr__ = __str__

class _Sink:
    """Where events go, how far the run is, and the exception the callback raised: kept, as the work between has handlers
    of its own that would swallow it, and raised again at the next `check`"""
    def __init__(self, callback, cls):
        self.callback, self.cls, self.error, self.t0 = callback, cls, None, time.monotonic()
        self.percent = 0.0

    def give(self, ev):
        if self.error is not None:
            return
        ev.elapsed = time.monotonic() - self.t0
        ev.percent = self.percent
        ev.remaining = ev.elapsed*(100 - self.percent)/self.percent if self.percent >= 5 else None
        try:
            self.callback(ev)
        except Exception as e:
            self.error = e

_SINK: ContextVar = ContextVar("rpps_events", default=None)
_ABOUT: ContextVar = ContextVar("rpps_events_about", default=None)
_WITHIN: ContextVar = ContextVar("rpps_events_within", default=None)

@contextmanager
def watching(callback, cls=Event):
    """Events emitted inside, of class `cls`, go to `callback` (None: nowhere)"""
    token = _SINK.set(None if callback is None else _Sink(callback, cls))
    try:
        yield
        check()
    finally:
        _SINK.reset(token)

@contextmanager
def on(**about):
    """Events emitted inside concern one thing: each gets these fields of the watcher's Event class"""
    token = _ABOUT.set(about)
    try:
        yield
    finally:
        _ABOUT.reset(token)

@contextmanager
def within(lo, hi):
    """The work inside takes the run from `lo` to `hi` percent: an event of `done` out of `total` says how far"""
    token = _WITHIN.set((lo, hi))
    try:
        yield
    finally:
        _WITHIN.reset(token)

def watched():
    return _SINK.get() is not None

def advance(percent):
    """The run is this far (0-100); it never goes back"""
    sink = _SINK.get()
    if sink is not None:
        sink.percent = max(sink.percent, min(100.0, float(percent)))

def emit(kind, what="", **kw):
    """An event, about the signal `on` names; nothing without a watcher"""
    sink = _SINK.get()
    if sink is None:
        return
    span, done, total = _WITHIN.get(), kw.get("done"), kw.get("total")
    if span is not None and total:
        advance(span[0] + (span[1] - span[0])*(done - 1)/total)
    sink.give(sink.cls(kind, what, **{**(_ABOUT.get() or {}), **kw}))

def forward(ev):
    """An event made elsewhere (a worker process), to the watcher here, with this run's time and progress"""
    sink = _SINK.get()
    if sink is not None:
        sink.give(ev)

def check():
    """Raise what the callback raised"""
    sink = _SINK.get()
    if sink is not None and sink.error is not None:
        raise sink.error
