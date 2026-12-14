"""What long work is doing, as it does it: the events a `progress` callback is given

    rp.analysis.identify.signals(source, progress=print)         # a line an event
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

The data path reports too, as `StreamEvent`: what changes in a stream, not every block of it.

    rx = p.rx(progress=print)                       # a receiver: frames, sync, codes, bursts
    for blk in src(65536, progress=print):          # a source: samples read, samples dropped
        rx(blk)
    with rp.events.watching(print, rp.events.StreamEvent):    # or everything inside, sinks and stages included
        ...

    read      samples a source has read (`done` of `total` where it has an end), a few times a second
    dropped   samples a source or radio has lost, `done` in all (a radio's: `sample` is where the first lost ones began)
    overload  a radio's converter at full scale, a worse share than before (`what` says it)
    stalled   a radio stopped delivering or taking samples (pysdrlib's "stall", "tx_stall"; `what` gives the reason)
    underrun  a transmitting radio sent `done` samples of silence for want of samples (`sample`: sent before)
    unlocked  a radio's reference or synthesizer lost lock, its samples are off until ...
    relocked  ... it locks again (`what` says which: pysdrlib's `Device.on_event`; the radio is asked when a stream starts, a setting
              changes or samples are lost, and every 2 s while a listener wants lock events)
    reconnected  a radio that dropped out came back and receiving started again
    sent      samples a sink has written, a few times a second
    found     a frame decoded (`message`, its check passed or it has none)
    failed    a frame whose check failed (`message`)
    locked    sync found something: a signal, a word, a pattern, a carrier, a code
    lost      ... and no longer holds it, or found none
    slip      items dropped or a symbol slipped to keep the alignment
    burst     a burst cut out
    setup     something built once, which takes a moment: a code, a GPU kernel

`sample` is where it happened, in the samples that stage reads, and None where the stage can't say it independently of
how the stream was cut into blocks (a message's is in `message`). A `StreamEvent` goes only to a watcher of its class:
`profile`'s `SignalEvent` listener hears none of the stages it runs. The callback runs on the thread that did the work
(`Blocks.threaded` and `pipelined` threads inherit the watcher), one call at a time.

What only one kind of work knows goes in a subclass that says where it is (`where`): rpps.analysis.SignalEvent adds
the signal and its frequency, and kinds of its own. A callback written for Event reads every subclass.

The callback runs on the caller's thread (work done in other processes has its events brought there). One that raises
ends the work with its exception. str(event) stays within 80 columns.

Work can be stopped part way: a callback that raises does it at the next event. Long searches have places between
events with nothing worth saying (`checkpoint`), and `stopping` says what is called at those and at every event, to
stop the work by raising:

    def stop():
        if flag.is_set():
            raise Stopped               # a BaseException: no handler on the way takes it for a failure
    with rp.events.stopping(stop):
        chain.build()

For code that does work: `emit` does nothing unless a caller is `watching`, which also says what Event class the work
makes. The sink, and the fields `on` gives the events of what is at hand, are context variables, so nothing is passed
down to it. `advance` says how far the run is; inside `within`, an event's `done` of `total` advances it too.
"""
import textwrap
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar

WIDTH = 79 # The longest line str(event) gives
EVERY = 0.25 # Seconds between a Tally's events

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

class StreamEvent(Event):
    """An event of the data path (see the module). Beside Event's: `step` (the stage or profile concerned), `sample`
    (where, or None) and `message` (the rpps.profile.message.Message of "found" and "failed")"""
    __slots__ = ("sample", "step", "message")

    def __init__(self, kind, what="", *, sample=None, step=None, message=None, **kw):
        super().__init__(kind, what, **kw)
        self.sample, self.step, self.message = sample, step, message

    def where(self):
        return self.step or ""

    def __str__(self):
        count = "" if self.done is None else f" {self.done}" + ("" if self.total is None else f"/{self.total}")
        at = "" if self.sample is None else f" at sample {self.sample}"
        head = f"{self.elapsed:7.1f}s {self.kind:<8} "
        where = self.where()
        return textwrap.fill(f"{head}{where + ': ' if where else ''}{self.what}{count}{at}", WIDTH,
                             subsequent_indent=" "*len(head), break_on_hyphens=False)

    __repr__ = __str__

class _Sink:
    """Where events go, how far the run is, and the exception the callback raised: kept, as the work between has handlers
    of its own that would swallow it, and raised again at the next `check`"""
    def __init__(self, callback, cls):
        self.callback, self.cls, self.error, self.t0 = callback, cls, None, time.monotonic()
        self.percent = 0.0
        self.lock = threading.RLock() # (a pipelined stream's stages report from their own threads)

    def give(self, ev):
        with self.lock:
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
_STOP: ContextVar = ContextVar("rpps_events_stop", default=None)

@contextmanager
def stopping(stop):
    """Call `stop` at every checkpoint and event inside, to end the work by raising (see the module)"""
    token = _STOP.set(stop)
    try:
        yield
    finally:
        _STOP.reset(token)

def checkpoint():
    """A place the work may be stopped at, nothing unless a caller is `stopping`: where one batch of a search starts,
    and what is part done can be dropped"""
    if (stop := _STOP.get()) is not None:
        stop()

@contextmanager
def watching(callback, cls=Event):
    """Events emitted inside, of class `cls`, go to `callback` (None: nowhere)"""
    token = _SINK.set(None if callback is None else _Sink(callback, cls))
    try:
        yield
        check()
    finally:
        _SINK.reset(token)

def sink(callback):
    """A watcher of StreamEvents to keep: `using` it, work on any thread reports to `callback` with one clock"""
    return _Sink(callback, StreamEvent)

@contextmanager
def using(keep):
    """Events inside go to a `sink` kept (None: as outside). What its callback raised is raised on the way out"""
    if keep is None:
        yield
        return
    token = _SINK.set(keep)
    try:
        yield
        if keep.error is not None:
            raise keep.error
    finally:
        _SINK.reset(token)

def report(kind, what="", **kw):
    """A StreamEvent from the data path; nothing unless a watcher of that class is listening"""
    s = _SINK.get()
    if s is not None and issubclass(s.cls, StreamEvent):
        s.give(s.cls(kind, what, **kw))

class Tally:
    """A running count reported as `kind` at most every EVERY seconds, and by `close` at the end"""
    def __init__(self, kind, step=None, total=None):
        self.kind, self.step, self.total = kind, step, total
        self.count, self.said, self.last = 0, 0, None

    def add(self, n):
        self.count += n
        if _SINK.get() is not None and (self.last is None or time.monotonic() - self.last >= EVERY):
            self.close()

    def close(self):
        if self.count != self.said:
            report(self.kind, "samples", step=self.step, done=self.count, total=self.total)
            self.said, self.last = self.count, time.monotonic()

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

def callback():
    """The watcher's callback, to hand to work that takes a `progress` of its own (which replaces the watcher), or None"""
    s = _SINK.get()
    return None if s is None else s.callback

def advance(percent):
    """The run is this far (0-100); it never goes back"""
    sink = _SINK.get()
    if sink is not None:
        sink.percent = max(sink.percent, min(100.0, float(percent)))

def emit(kind, what="", **kw):
    """An event, about the signal `on` names; nothing without a watcher. A checkpoint too"""
    checkpoint()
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
