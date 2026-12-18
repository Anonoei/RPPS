"""What the operations over rows share: a stage that keeps state between pushes (`RowStage`), and what passes between
stages (`Rows_`)

A stage declares what a row keeps with `state_of`, and `kept()` and `restart()` follow from it; it names in `COUNTERS` the
positions all its rows share, and `counters()` and `set_counters()` follow from that. Its `push` takes its input with
`rows_in` or `samples_in` and builds its dispatches with `step`, whose bind groups live and die with the stage."""
from typing import TYPE_CHECKING, Any

import numpy as np

from ... import _strings
from .core import DeviceArray

_s = _strings.of(__name__)


class Rows_:
    """Rows of `data` (rows, cap) on the device with how many of each are meant (`counts`, a buffer)"""
    def __init__(self, core, data, counts, binds=None):
        self.core, self.data, self.counts = core, data, counts
        self.binds = binds # (the bind groups of the stage that made them: what takes them keeps its own there)

    def numpy(self):
        """A list of the rows, each at its length: the counts first, then only what they say is there"""
        rows, cap = self.data.shape
        n, = self.core.run(self.data.steps, reads=[(self.counts, np.uint32, rows)])
        self.data.steps = []
        return self.core.run([], reads=[(self.data.buffer, self.data.dtype, min(int(n[c]), cap), c*cap)
                                        for c in range(rows)])


class Kept:
    """What each row keeps between pushes: `row` bytes of `buffer` a row, at a stream's start `start` (None: zeros).
    pair: a second buffer the next is written into (`flip`)"""
    def __init__(self, core, rows, row, start=None, pair=False):
        self.row, self.start = int(row), None if start is None else np.ascontiguousarray(start)
        self.buffer = core.new_buffer(self.row*rows) # (a new buffer is zeros)
        self.other = core.new_buffer(self.row*rows) if pair else None
        if self.start is not None:
            core.write(self.buffer, np.tile(self.start, rows))

    def flip(self):
        """(what is kept now, where the next is written): the two change places"""
        self.buffer, self.other = self.other, self.buffer
        return self.other, self.buffer


class RowStage:
    """An operation over `rows` streams, a block of each at a time (see the module)"""
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    COUNTERS = () # Attributes that say where all rows are together

    def __init__(self, core, rows):
        self.core, self.rows = core, int(rows)
        self.binds, self._kept, self._blocks = {}, [], {}

    def state_of(self, row, start=None, pair=False):
        """A Kept of `row` bytes a row"""
        k = Kept(self.core, self.rows, row, start, pair)
        self._kept.append(k)
        return k

    def buffer(self, nbytes):
        """A buffer of the stage's own"""
        return self.core.new_buffer(nbytes)

    def constant(self, a):
        """A buffer of the stage's own holding `a`"""
        a = np.ascontiguousarray(a)
        b = self.core.new_buffer(a.nbytes)
        self.core.write(b, a)
        return b

    def kept(self):
        """[(buffer, bytes a row)] of what a row keeps between pushes, in the order declared"""
        return [(k.buffer, k.row) for k in self._kept]

    def restart(self, row):
        """Row `row` as at the start of a stream"""
        for k in self._kept:
            self.core.clear_row(k.buffer, row, k.row, k.start)

    def restart_all(self, counters):
        """Every row as at the start of a stream, in one write a buffer, the rows' counters `counters` (a new stage's)"""
        self.set_counters(counters)
        # (zeros are cleared on the device: what a row keeps can be long, and writing it would cost more than a batch)
        self.core.run([], clear=[k.buffer for k in self._kept if k.start is None])
        for k in self._kept:
            if k.start is not None:
                self.core.write(k.buffer, np.tile(k.start, self.rows))

    def counters(self):
        """Where the rows are, all together: what the samples pushed so far have made of it"""
        return tuple(getattr(self, name) for name in self.COUNTERS)

    def set_counters(self, counters):
        for name, value in zip(self.COUNTERS, counters, strict=True):
            setattr(self, name, value)

    def uniform_in(self, name, *values):
        """A uniform block of the stage's own buffer `name`, rewritten where the values are new: for values that differ
        from push to push, whose bind group then stays. One content a submission"""
        words = self.core.uniform_words(values)
        kept = self._blocks.get(name)
        if kept is None:
            kept = self._blocks[name] = [self.core.new_buffer(len(words), uniform=True), None]
        if kept[1] != words:
            self.core.queue.write_buffer(kept[0], 0, words) # (not an upload of data: as core.uniform's)
            kept[1] = words
        return kept[0]

    def step(self, source, entry, bindings, groups):
        """core.step, the bind group kept with the stage"""
        return self.core.step(source, entry, bindings, groups, self.binds)

    def on_host(self, state, n):
        """The `n` u32 words a row of a Kept, on the host (waits for the device): (rows, n)"""
        got, = self.core.run([], reads=[(state.buffer, np.uint32, n*self.rows)])
        return got.reshape(self.rows, n)

    def rows_in(self, x, incap):
        """(steps that make it, data, counts, the most a row) of `x`, Rows_ of `incap` items at most (None: nothing came)"""
        if x is None:
            return [], self.none, self.none, 0
        rows, n = x.data.shape
        if rows != self.rows or n > incap:
            raise ValueError(_s.rows_of_items_at_most_not(type_name=type(self).__name__, rows=self.rows, incap=incap, rows_n=(rows, n)))
        steps, x.data.steps = list(x.data.steps), []
        return steps, x.data.buffer, x.counts, n  # (no stage's rows come with buffers to zero)

    def samples_in(self, x, name, most=None):
        """(steps that make it, buffers to zero first, data, samples a row) of complex samples (rows, n): a DeviceArray,
        or a host array uploaded to the thread's buffer `name`"""
        device = isinstance(x, DeviceArray)
        if not device:
            x = np.ascontiguousarray(x, np.complex64)
        rows, n = x.shape
        if rows != self.rows or most is not None and n > most:
            raise ValueError(_s.rows_of_samples_at_most_not(type_name=type(self).__name__, rows=self.rows, most_or_any=most or 'any number of', rows_n=(rows, n)))
        if not device:
            return [], [], self.core.upload(name, x), n
        steps, x.steps = list(x.steps), []
        return steps, list(x.clear), x.buffer, n

    def rows_out(self, data, counts, cap, dtype):
        """What push gives: Rows_ of the buffers `data` (rows, cap) and `counts`"""
        return Rows_(self.core, DeviceArray(self.core, data, (self.rows, cap), dtype, []), counts, self.binds)
