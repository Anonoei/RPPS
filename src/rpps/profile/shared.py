"""The channels of a wideband stream's signals cut out once for all of them (rpps.profile.receive): one signal.FFTBank in
the parent, each signal's process given its own channel alone

A channel's sample j is the input's sample j D (`Cut.D`), so a signal's messages are placed in the stream fed by D."""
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


def cut(demod, Fs):
    """The channel of a signal the bank serves (what rp.profile.Decoder.from_demod takes), or None: a stream below
    BANK_RATE, a channel decimated less than BANK_D times or too narrow for the bank, or one only a Decoder can tell"""
    s = settings.receive
    if Fs < s.BANK_RATE:
        return None
    try:
        req = info(demod["profile"], baud=demod.get("baud"), **demod.get("params", {})).requires
    except Exception: # (the signal's own process says what is wrong with it)
        return None
    if req["baud"] is None or (demod.get("bw") is None and req["bw"] is None):
        return None
    width = max(demod.get("bw") or 0.0, req["bw"] or 0.0, (req["Fs"] or 0.0)/4)
    bank = FFTBank(Fs, [], n=s.BANK_N)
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
        self.bank = FFTBank(self.Fs, [], n=settings.receive.BANK_N)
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
