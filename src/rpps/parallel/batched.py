"""A message step's frames cut from many channels at once (rpps.parallel.Channels): what rpps.profile.runner does for one
stream, with a frame's fields read only when something asks for them (reading them is most of what a message costs)"""
import numpy as np

from ..profile.message import Message

_FIELDS = Message.__dict__["fields"] # (the slot the property below is kept in)

class _Unread(Message):
    """A Message whose fields are read from its bits at the first look. Copied or pickled, it is a plain Message"""
    __slots__ = ("_read",)

    def __init__(self, *args):
        self._read = None
        super().__init__(*args)

    @property
    def fields(self):
        if self._read is not None:
            read, self._read = self._read, None
            _FIELDS.__set__(self, dict(read()))
        return _FIELDS.__get__(self)

    @fields.setter
    def fields(self, value):
        _FIELDS.__set__(self, value)

    def __reduce__(self):
        return Message, (self.profile, self.kind, self.fields, self.payload, self.bits, self.crc_ok, self.sample,
                         self.time, self.freq, self.quality, self.check, self.frame, self.frame_bits, self.parts)

class Cutter:
    """The frames of one message step of `runner`'s slot, of `channels` streams of bits"""
    def __init__(self, runner, slot, channels):
        self.runner, self.slot = runner, slot
        self.spec = runner.units.spec(slot.index)
        self.n = runner.units.size(slot, self.spec)
        check = self.spec.get("check")
        self.checked, self.check = bool(check), check if isinstance(check, str) else None
        self.kind = self.spec.get("kind") or slot.step.id
        self.held = [(np.zeros(0, bool), np.zeros(0, bool))]*channels
        self.at = [0]*channels # The bit each channel's next frame starts at, of those it has given
        self.messages = [[] for _ in range(channels)]

    def push(self, c, bits, failed):
        """Channel c's next bits and which of them failed to decode (None: no decoder says)"""
        n = self.n
        if n is None:
            return
        held, bad = self.held[c]
        known = failed is not None
        bits = np.concatenate((held, bits))
        bad = np.concatenate((bad, failed if known else np.zeros(len(bits) - len(bad), bool)))
        k = len(bits)//n
        self.held[c] = (bits[k*n:].copy(), bad[k*n:].copy())
        if not k:
            return
        frames = bits[:k*n].reshape(k, n)
        packed = np.packbits(frames, axis=1)
        ok = ~bad[:k*n].reshape(k, n).any(axis=1)
        said = known or self.checked
        runner, slot, spec, out, at = self.runner, self.slot, self.spec, self.messages[c], self.at[c]
        for i in range(k):
            m = _Unread(runner.profile, self.kind, None, packed[i].tobytes(), n, bool(ok[i]) if said else None,
                        at + i*n, None, None, None, self.check)
            m._read = lambda row=frames[i]: runner.units.fields(slot, spec, row)
            out.append(m)
        self.at[c] = at + k*n

    def restart(self, c):
        self.held[c] = (np.zeros(0, bool), np.zeros(0, bool))
        self.at[c], self.messages[c] = 0, []

    def take_from(self, c, other, from_c):
        """Channel c's bits held and its place, from `other`'s channel `from_c`"""
        self.held[c], self.at[c] = other.held[from_c], other.at[from_c]

    def take(self):
        got, self.messages = self.messages, [[] for _ in self.messages]
        return got
