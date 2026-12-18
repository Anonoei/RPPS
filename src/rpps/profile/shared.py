"""The channels of a wideband stream's signals cut out once for all of them (rpps.profile.receive): one signal.PFBank in
the parent, each signal's process given the bank's channels its signal lies in, which it puts together itself

A channel's sample j is the input's sample j D (`Cut.D`), so a signal's messages are placed in the stream fed by D."""
import queue
import threading
from concurrent.futures import Future
from typing import NamedTuple

import numpy as np

from ..signal import PFBank
from ..signal.pfbank import Span, channels_for
from . import settings
from .catalogue import info


class Cut(NamedTuple):
    """A signal's channels: its offset and width [Hz], the bank's channel count and the span of it taken"""
    offset: float
    width: float
    M: int
    span: Span

    @property
    def D(self):
        """The input samples a sample of the signal's own stands for"""
        return self.M//self.span.size


def bank(Fs):
    """The bank of a stream at `Fs`: channels settings.receive.SPACING apart, or a little less"""
    return PFBank(Fs, channels_for(Fs, settings.receive.SPACING))


def cut(demod, Fs):
    """The channels of a signal the bank serves (what rp.profile.Decoder.from_demod takes), or None: one too wide to be
    put together at less than the stream's rate, or one only a Decoder can tell"""
    try:
        req = info(demod["profile"], baud=demod.get("baud"), **demod.get("params", {})).requires
    except Exception: # (the signal's own process says what is wrong with it)
        return None
    if req["baud"] is None or (demod.get("bw") is None and req["bw"] is None):
        return None
    width = max(demod.get("bw") or 0.0, req["bw"] or 0.0, (req["Fs"] or 0.0)/4)
    if width >= Fs:
        return None
    offset = float(demod.get("offset", 0.0))
    b = bank(Fs)
    span = b.span(offset, width)
    return None if span is None else Cut(offset, float(width), b.M, span)


class Receiving:
    """A signal's side: the frames of its Cut's channels put together. (frame, Y) -> (index, samples), sample `index` the
    input's index D"""
    def __init__(self, Fs, c):
        self.join = bank(Fs).synthesis(c.span)
        self.offset = c.offset - self.join.center # Where the signal is in what comes out
        self.center = self.join.center

    def __call__(self, frame, Y):
        return self.join.step(frame, Y)


class Shared:
    """The bank of one stream, signals added and removed as it runs. What it gives a signal is (frame, Y): the bank's
    frames from `frame` on (frame n begins at the input's sample n M/2), the signal's columns"""
    def __init__(self, Fs):
        self.Fs = float(Fs)
        self._keys = {} # {key: (Cut, its first frame)}
        self._start(0)

    def _start(self, position, history=None):
        """A bank going on from the stream's sample `position`. history: the samples just before it, which its first frames
        are made of (None: zeros)"""
        self.bank = bank(self.Fs)
        M = self.bank.M
        back = position % M # (the bank's sample 0, `origin`, is a multiple of M: the channels' phases count from sample 0)
        self._primed = history is not None
        if self._primed:
            back += self.bank.taps*M
        self.origin = position - back
        lead = np.zeros(back, np.complex64)
        if self._primed and back and len(history):
            lead[max(back - len(history), 0):] = history[-back:]
        self._new, self._held = ([lead] if back else []), back
        self._keys = {key: (c, None) for key, (c, _) in self._keys.items()}

    def __len__(self):
        return len(self._keys)

    def __contains__(self, key):
        return key in self._keys

    def add(self, key, c, x=None, start=0):
        """The signal from here on. x: the samples before, x[0] at input index `start`, if it is to have them -> {key:
        (frame, Y)} of those, up to the bank's own first frame for it (empty without x)"""
        n = max(self.bank.n, 0) if self._primed else self.bank.n # (those before 0 lack the samples before `origin`)
        first = self.origin//self.bank.hop + n
        self._keys[key] = (c, first)
        if x is None:
            return {}
        item = backlog(self.Fs, c, x, start, first)
        return {key: item} if len(item[1]) else {}

    def _columns(self, key):
        return self.bank.columns(self._keys[key][0].span)

    def _given(self, key, frame, Y):
        """(frame, Y) from the signal's first frame on"""
        first = self._keys[key][1]
        skip = 0 if first is None else max(first - frame, 0)
        return frame + skip, Y[skip:]

    def remove(self, key):
        """-> (frame, Y): what the bank still held of the signal's channels"""
        x = np.concatenate(self._new) if self._new else ()
        n, (Y,) = self.bank.tail(x, [self._columns(key)])
        out = self._given(key, self.origin//self.bank.hop + n, Y)
        del self._keys[key]
        return out

    def keys(self):
        return list(self._keys)

    def feed(self, x, position):
        """The stream's next samples, x[0] at index `position` -> {key: (frame, Y)} of what has come out. Samples are
        gathered for settings.receive.BLOCK seconds"""
        out = {}
        if position != self.origin + self.bank.seen + self._held: # A gap: what is held comes out, the bank starts over
            out = self.flush()
            self._start(position)
        self._new.append(x)
        self._held += len(x)
        if self._held >= settings.receive.BLOCK*self.Fs:
            for key, (frame, Y) in self._step().items():
                out[key] = (out[key][0], np.concatenate((out[key][1], Y))) if key in out else (frame, Y)
        return out

    def _take(self, run, *args):
        """{key: (frame, Y)} of a run of the bank (`step` or `flush`)"""
        keys = list(self._keys)
        n, got = run(*args, take=[self._columns(k) for k in keys])
        out = {key: self._given(key, self.origin//self.bank.hop + n, Y) for key, Y in zip(keys, got)}
        return {key: item for key, item in out.items() if len(item[1])}

    def _step(self):
        if not self._held:
            return {}
        x = np.concatenate(self._new)
        self._new, self._held = [], 0
        return self._take(self.bank.step, x)

    def flush(self):
        """The end of the stream, as far as it has come -> {key: (frame, Y)}"""
        out = self._step()
        for key, (frame, Y) in self._take(self.bank.flush).items():
            out[key] = (out[key][0], np.concatenate((out[key][1], Y))) if key in out else (frame, Y)
        return out


class Banked:
    """`Shared` in a thread of its own: it is much of the work of a wide stream, and the
    thread that reads the stream does not wait for them. The same calls: `feed` gives back what the bank has finished since the
    last call (in order, as `Shared.feed`'s), the rest wait for the thread where they need its answer (`add`, `remove`, `flush`)"""
    def __init__(self, Fs):
        self.bank = Shared(Fs)
        self._keys = set()           # (here: the thread's own are the bank's)
        self._in, self._out = queue.Queue(), queue.SimpleQueue()
        self._ready = {}              # {key: [(index, samples)]}: finished, not given yet
        self._thread = threading.Thread(target=self._run, daemon=True, name="rpps-bank")
        self._thread.start()

    def _run(self):
        while (cmd := self._in.get()) is not None:
            fn, args, future = cmd
            try:
                got = fn(*args)
            except BaseException as e:
                if future is None:
                    self._out.put(e)
                else:
                    future.set_exception(e)
                continue
            if future is not None:
                future.set_result(got)
            elif got:
                self._out.put(got)

    def _ask(self, fn, *args):
        future = Future()
        self._in.put((fn, args, future))
        return future.result()

    def _collect(self):
        while True:
            try:
                got = self._out.get_nowait()
            except queue.Empty:
                return
            if isinstance(got, BaseException):
                raise got
            for key, item in got.items():
                self._ready.setdefault(key, []).append(item)

    def _given(self):
        """What is finished, a block of the bank an item: a signal's queue holds a bounded number of items, and so a
        bounded length of stream (joined ones would let a file run seconds ahead of its receivers)"""
        out = [(key, item) for key, parts in self._ready.items() for item in parts if len(item[1])]
        self._ready = {}
        return out

    @property
    def origin(self):
        return self.bank.origin

    @property
    def hop(self):
        """Input samples a frame"""
        return self.bank.bank.hop

    def __len__(self):
        return len(self._keys)

    def __contains__(self, key):
        return key in self._keys

    def keys(self):
        return list(self._keys)

    def _start(self, position, history=None):
        self._ask(self.bank._start, position, history)

    def add(self, key, c, x=None, start=0):
        """As Shared.add; what it gives comes with later calls, before the signal's own frames (not waited for: a long
        backlog takes a while)"""
        self._keys.add(key)
        self._in.put((self.bank.add, (key, c, x, start), None))

    def remove(self, key):
        """-> [(index, samples)]: what the channel finished and has not been given, and what it still held"""
        self._keys.discard(key)
        item = self._ask(self.bank.remove, key)
        self._collect()
        return [part for part in self._ready.pop(key, []) + [item] if len(part[1])]

    def feed(self, x, position, drop=False):
        """The next samples, queued. A file's waits where the thread is QUEUE blocks behind (as far as a receiver's own
        queue lets it fall: what the receivers say stays about as old); drop (a radio's): they are not taken where it is
        more than BANK_SECONDS behind -> ([(key, (frame, Y))] finished, whether x was dropped)"""
        room = settings.receive.QUEUE
        if drop:
            room = max(room, int(settings.receive.BANK_SECONDS*self.bank.Fs/max(len(x), 1)))
        while self._in.qsize() > room and self._thread.is_alive():
            self._collect()
            if drop:
                return self._given(), True
            threading.Event().wait(0.002)
        self._in.put((self.bank.feed, (x, position), None))
        self._collect()
        return self._given(), False

    def ready(self):
        """-> [(key, (frame, Y))] finished and not given yet"""
        self._collect()
        return self._given()

    def flush(self):
        got = self._ask(self.bank.flush)
        self._collect()
        for key, item in got.items():
            self._ready.setdefault(key, []).append(item)
        return self._given()

    def close(self):
        self._in.put(None)
        self._thread.join(timeout=5.0)


def backlog(Fs, c, x, start, frame):
    """The signal's channels of the samples x, x[0] at input index `start`, up to `frame`, where the shared bank takes over
    -> (frame, Y), which the bank's own go on from. A bank of its own over them, a piece at a time"""
    b = bank(Fs)
    pad = start % b.M
    first = (start - pad)//b.hop # (a bank begun at a multiple of M: the same phases and frame numbers as the shared one's)
    columns, parts, at = [b.columns(c.span)], [], first + b.n
    pieces = [np.zeros(pad, np.complex64)] + [x[a:a + settings.receive.PIECE] for a in range(0, len(x), settings.receive.PIECE)]
    for piece in pieces:
        n, (Y,) = b.step(piece, columns)
        if first + n >= frame:
            break
        parts.append(Y[:frame - first - n])
    return at, np.concatenate(parts) if parts else np.zeros((0, c.span.count), np.complex64)
