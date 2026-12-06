"""The channels of a wideband stream's signals cut out once for all of them (rpps.profile.receive): one signal.FFTBank in
the parent, each signal's process given its own channel alone

A channel's sample j is the input's sample j D (`Cut.D`), so a signal's messages are placed in the stream fed by D."""
import queue
import threading
from concurrent.futures import Future
from typing import NamedTuple

import numpy as np

from ..signal import FFTBank
from . import settings
from .catalogue import info


class Cut(NamedTuple):
    """A signal's channel: its offset and width [Hz], its decimation, and the bank's transform length"""
    offset: float
    width: float
    D: int
    n: int


def length(Fs):
    """The transform length of the bank of a stream at `Fs`: settings.receive.BANK_N, or the power of two whose narrowest
    channel is BANK_WIDTH (at most 2^21: a narrower one is not cut)"""
    s = settings.receive
    return int(s.BANK_N or min(1 << 21, 1 << max(12, int(np.ceil(np.log2(80*Fs/s.BANK_WIDTH))))))


def cut(demod, Fs):
    """The channel of a signal the bank serves (what rp.profile.Decoder.from_demod takes), or None: a channel decimated less than
    BANK_D times or too narrow for the bank, or one only a Decoder can tell"""
    s = settings.receive
    try:
        req = info(demod["profile"], baud=demod.get("baud"), **demod.get("params", {})).requires
    except Exception: # (the signal's own process says what is wrong with it)
        return None
    if req["baud"] is None or (demod.get("bw") is None and req["bw"] is None):
        return None
    width = max(demod.get("bw") or 0.0, req["bw"] or 0.0, (req["Fs"] or 0.0)/4)
    bank = FFTBank(Fs, [], n=length(Fs))
    if width < bank.narrowest or width >= Fs:
        return None
    offset = float(demod.get("offset", 0.0))
    D = bank.D[bank.add(offset, width)]
    return Cut(offset, float(width), D, bank.n) if D >= s.BANK_D else None


class Shared:
    """The parent's bank: `add` a signal's cut, `feed` the stream -> {key: (index of the first sample, samples)}"""
    def __init__(self, Fs):
        self.Fs = float(Fs)
        self._keys = {} # {key: (channel, Cut)}
        self._start(0)

    def _start(self, position):
        """A bank whose sample 0 is the stream's sample `origin`, a multiple of every decimation, holding nothing"""
        had = list(self._keys.items())
        self.bank = FFTBank(self.Fs, [], n=length(self.Fs))
        self.origin = position - position % (self.bank.n//8)
        self._new = [np.zeros(position - self.origin, np.complex64)] if position > self.origin else []
        self._held = sum(len(a) for a in self._new)
        self._keys = {key: (self.bank.add(c.offset, c.width), c) for key, (_, c) in had}

    def __len__(self):
        return len(self._keys)

    def __contains__(self, key):
        return key in self._keys

    def add(self, key, c):
        """The signal from here on -> the input index its channel starts at"""
        self._keys[key] = (self.bank.add(c.offset, c.width), c)
        return self.origin + self.bank.position

    def remove(self, key):
        """-> (index, samples): what the channel still held"""
        k, c = self._keys.pop(key)
        index = self.origin//c.D + self.bank.out[k]
        y = self.bank.tail(k, np.concatenate(self._new) if self._new else ())
        self.bank.remove(k)
        return index, y

    def keys(self):
        return list(self._keys)

    def feed(self, x, position):
        """The stream's next samples, x[0] at index `position` -> {key: (index, samples)} of what has come out. Samples
        are gathered for settings.receive.BLOCK seconds"""
        out = {}
        if position != self.origin + self.bank.seen + self._held: # A gap: what is held comes out, the bank starts over
            out = self.flush()
            self._start(position)
        self._new.append(x)
        self._held += len(x)
        if self._held >= settings.receive.BLOCK*self.Fs:
            for key, (start, y) in self._step().items():
                out[key] = (out[key][0], np.concatenate((out[key][1], y))) if key in out else (start, y)
        return out

    def _step(self):
        if not self._held:
            return {}
        at = {key: self.origin//c.D + self.bank.out[k] for key, (k, c) in self._keys.items()}
        x = np.concatenate(self._new)
        self._new, self._held = [], 0
        got = self.bank.step(x, active=[k for k, _ in self._keys.values()])
        return {key: (at[key], got[k]) for key, (k, _) in self._keys.items() if len(got[k])}

    def flush(self):
        """The end of the stream, as far as it has come -> {key: (index, samples)}"""
        out = self._step()
        at = {key: self.origin//c.D + self.bank.out[k] for key, (k, c) in self._keys.items()}
        got = self.bank.flush(active=[k for k, _ in self._keys.values()])
        for key, (k, _) in self._keys.items():
            if len(got[k]):
                out[key] = ((out[key][0], np.concatenate((out[key][1], got[k]))) if key in out else (at[key], got[k]))
        return out


class Banked:
    """`Shared` in a thread of its own: its transforms are most of the work of a wide stream (0.7 of its time at 100 MS/s), and the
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

    @staticmethod
    def _join(parts):
        """[(index, samples)] in order, the runs that follow each other joined"""
        out = []
        for index, y in parts:
            if not len(y):
                continue
            if out and out[-1][0] + len(out[-1][1]) == index:
                out[-1] = (out[-1][0], np.concatenate((out[-1][1], y)))
            else:
                out.append((index, y))
        return out

    def _given(self):
        out = [(key, item) for key, parts in self._ready.items() for item in self._join(parts)]
        self._ready = {}
        return out

    @property
    def origin(self):
        return self.bank.origin

    def __len__(self):
        return len(self._keys)

    def __contains__(self, key):
        return key in self._keys

    def keys(self):
        return list(self._keys)

    def _start(self, position):
        self._ask(self.bank._start, position)

    def add(self, key, c):
        self._keys.add(key)
        return self._ask(self.bank.add, key, c)

    def remove(self, key):
        """-> [(index, samples)]: what the channel finished and has not been given, and what it still held"""
        self._keys.discard(key)
        item = self._ask(self.bank.remove, key)
        self._collect()
        return self._join(self._ready.pop(key, []) + [item])

    def feed(self, x, position, drop=False):
        """The next samples (queued: a file's waits where the thread is more than BANK_SECONDS of blocks behind; drop: they
        are not taken then) -> ([(key, (index, samples))] finished, whether x was dropped)"""
        room = max(settings.receive.QUEUE, int(settings.receive.BANK_SECONDS*self.bank.Fs/max(len(x), 1)))
        while self._in.qsize() > room and self._thread.is_alive():
            self._collect()
            if drop:
                return self._given(), True
            threading.Event().wait(0.002)
        self._in.put((self.bank.feed, (x, position), None))
        self._collect()
        return self._given(), False

    def flush(self):
        got = self._ask(self.bank.flush)
        self._collect()
        for key, item in got.items():
            self._ready.setdefault(key, []).append(item)
        return self._given()

    def close(self):
        self._in.put(None)
        self._thread.join(timeout=5.0)


def backlog(Fs, c, x, start, origin, end):
    """The channel of the samples x, x[0] at input index `start`, up to input index `end`, where the shared bank (its
    sample 0 at input index `origin`) takes over -> (index, samples), continuing into it"""
    pad = start % (c.n//8)
    first = start - pad
    bank = FFTBank(Fs, [], n=c.n)
    bank.add(c.offset, c.width)
    y = np.concatenate((bank.step(np.concatenate((np.zeros(pad, np.complex64), x)))[0], bank.flush()[0]))
    y = y[:max((end - first)//c.D, 0)]
    turn = -((c.offset*(first - origin)/Fs) % 1.0) # (the shared bank's phase counts from its own sample 0)
    return first//c.D, y*np.complex64(np.exp(2j*np.pi*turn))
