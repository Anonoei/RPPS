"""Signals of one profile received together on a GPU: one front end brings each its channel of the same samples, and
rp.parallel.Channels runs every step of the profile for all of them at once

    plan = rp.profile.group.plan({"profile": "ccsds/tm_concat", "offset": -2e6, "baud": 1e6}, Fs=20e6)
    if isinstance(plan, str):
        print("on the host:", plan)                          # why a signal can't be grouped
    else:
        g = rp.profile.group.Group(plan, Fs=20e6)
        g.add(0, -2e6)                                       # row 0: the signal at that offset
        for block in blocks:
            for row, (bits, messages) in g.feed(block).items():
                ...

rp.profile.Receiver(gpu=True) does this for the signals it is given.

A signal can be grouped when its demod says everything (profile, symbol rate, params: nothing to measure first), every
step of the profile has a device form, and there is a GPU. It shares a group with those of the same profile and params
whose symbol rate and width are near enough (settings.group: the timing loop follows the difference in rate).

A group has `settings.group.ROWS` rows, added to and taken from while it runs; a row added starts at the samples fed
next. Samples are taken `settings.group.BLOCK` a row at a time, so output comes that much later. Against a
rp.profile.Decoder: the same frames where the channel decodes (not byte for byte before lock, after a loss, or where it
does not), and a message's `sample` is where in the stream the pass that gave it began, later than its frame by what the
profile holds; `time` is None.
"""
from dataclasses import dataclass

import numpy as np

from .. import _accel
from . import settings

@dataclass(frozen=True)
class Plan:
    """What signals must share to be received together. Fs: the rows' sample rate; bw: their channels' width"""
    profile: str
    params: tuple
    Fs: float
    bw: float
    sps: float
    inverted: bool = False

    def joins(self, other):
        """Whether a signal planned as `other` can be a row of a group of this plan"""
        return ((self.profile, self.params, self.sps, self.inverted) ==
                (other.profile, other.params, other.sps, other.inverted)
                and abs(other.Fs/self.Fs - 1) <= settings.group.RATE and abs(other.bw/self.bw - 1) <= settings.group.WIDTH)

_ALL = {} # (profile, params, Fs, sps): why not every step runs on this process's GPU, None where they do

def _on_device(name, params, Fs, sps):
    """None where every step of the profile has a device form, else why"""
    from ..parallel import Channels
    from .profile import load
    key = (name, params, round(Fs), sps)
    if key not in _ALL:
        rx = Channels(load(name, **dict(params)), 1, Fs, sps=sps)
        _ALL[key] = None if rx.on_device and rx._tails[0] is None else rx.describe().rsplit("\n", 1)[-1].strip(" ()")
    return _ALL[key]

def plan(demod, Fs, cf=None):
    """The Plan of a signal (what rp.profile.Decoder.from_demod takes) of samples at Fs, or why it is received on the
    host (str)"""
    from .decoder import Decoder
    if _accel.gpu() is None:
        return "no GPU"
    try:
        dec = Decoder.from_demod(demod, Fs, cf=cf)
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    if dec._pending or dec.req["baud"] is None:
        return "its symbol rate or a param is measured first"
    if dec.req["input"] == "audio":
        return "it takes an FM channel's audio"
    sps = {**{k: v["default"] for k, v in dec.info.params.items()}, **dec.params}.get("sps") or dec.req.get("sps")
    if not sps:
        return "no samples a symbol"
    params = tuple(sorted(dec.params.items()))
    why = _on_device(dec.name, params, dec.req["Fs"], sps)
    if why is not None:
        return why
    return Plan(dec.name, params, float(dec.req["Fs"]), float(dec.bw or dec.req["bw"]), float(sps), dec.inverted_spectrum)

def explain(demods, Fs, cf=None):
    """Where each of `demods` ({key: demod}) would run: {key: (group number from 1, or None; why on the host)}"""
    plans, out = [], {}
    for key, demod in demods.items():
        p = plan(demod, Fs, cf)
        if isinstance(p, str):
            out[key] = (None, p)
            continue
        for g in plans:
            if g[0].joins(p) and g[1] < settings.group.ROWS:
                g[1] += 1
                break
        else:
            g = [p, 1]
            plans.append(g)
        out[key] = (next(i for i, h in enumerate(plans, 1) if h is g), None)
    return out

class Group:
    """A group of `settings.group.ROWS` rows of one Plan of samples at Fs (see the module). cf: the samples' centre
    [Hz], for the messages' `freq`"""
    def __init__(self, plan, Fs, cf=None, rows=None):
        from ..parallel import Channels
        from ..signal.channelize import channelize_rows
        from .profile import load
        self.plan, self.Fs, self.cf = plan, float(Fs), cf
        self.rows = settings.group.ROWS if rows is None else int(rows)
        block = settings.group.BLOCK
        gpu = _accel.gpu()
        if gpu is None:
            raise RuntimeError("a Group needs a GPU")
        self._front, Fs_rows = channelize_rows(gpu, [0.0]*self.rows, plan.bw, self.Fs, plan.Fs,
                                               oversample=max(plan.Fs/plan.bw, 1.0), block=int(block*self.Fs/plan.Fs))
        self._take = self._front.block
        self._rx = Channels(load(plan.profile, **dict(plan.params)), self.rows, Fs_rows, sps=plan.sps,
                            block=block + 64)
        self._held, self._n = [], 0
        self.position = 0 # Of the samples passed on: where the next pass begins
        self._next = None # The index the next block starts at
        self._offset = [None]*self.rows

    def __len__(self):
        return sum(o is not None for o in self._offset)

    def free(self):
        """A row without a signal, or None"""
        return next((r for r, o in enumerate(self._offset) if o is None), None)

    def add(self, row, offset):
        """Row `row` receives the signal `offset` Hz from the samples' centre, from the next pass on"""
        self._front.restart(row)
        self._front.tune(row, (offset if self.plan.inverted else -offset)/self.Fs)
        self._rx.restart(row)
        self._offset[row] = float(offset)

    def remove(self, row):
        """Row `row` is free again; what it holds is dropped (`close` first gives it out)"""
        self._offset[row] = None

    def feed(self, samples, start=None):
        """{row: (data bits, [rp.profile.Message])} the samples complete, rows with a signal and something to give.
        start: the caller's index of samples[0] (None: right after the last). Blocks that don't follow on are taken as
        rp.profile.Decoder takes them: an overlap cut off, a gap up to settings.group.FILL seconds filled with zeros,
        after a longer one (or a seek back) every row starts over"""
        x = np.asarray(samples, np.complex64)
        if self.plan.inverted:
            x = np.conj(x)
        got = {}
        if start is None:
            start = self._next or 0
        start = int(start)
        if self._next is None:
            self.position = start
        elif start != self._next:
            gap = start - self._next
            if gap < 0 and -gap <= len(x):
                x, start = x[-gap:], self._next
            elif 0 < gap <= settings.group.FILL*self.Fs:
                x, start = np.concatenate((np.zeros(gap, np.complex64), x)), self._next
            else:
                self._end(got)
                self._rx.reset()
                for row in range(self.rows):
                    self._front.restart(row)
                self.position = start
        self._next = start + len(x)
        self._held.append(x)
        self._n += len(x)
        if self._n >= self._take:
            x = np.concatenate(self._held)
            whole = len(x)//self._take*self._take
            for a in range(0, whole, self._take):
                self._pass(x[a:a + self._take], got)
            self._held, self._n = [x[whole:]], len(x) - whole
        return self._joined(got)

    def close(self):
        """The end of the stream: what every row holds -> as `feed`. The Group takes no more"""
        got = {}
        self._end(got)
        return self._joined(got)

    def _end(self, got):
        """What is held, and what every row holds, out"""
        if self._n:
            self._pass(np.concatenate(self._held), got)
        self._held, self._n = [], 0
        self._collect(self._rx(np.zeros((self.rows, 0), np.complex64), flush=True), got)

    def _pass(self, x, got):
        rows = self._front.push(x)
        if rows is not None:
            self._collect(self._rx(rows), got)
        self.position += len(x)

    def _collect(self, bits, got):
        messages = self._rx.take_messages()
        for r, (b, said) in enumerate(zip(bits, messages)):
            if self._offset[r] is None or not (len(b) or said):
                continue
            for m in said:
                m.sample, m.freq = self.position, None if self.cf is None else self.cf + self._offset[r]
            had = got.setdefault(r, ([], []))
            had[0].append(b)
            had[1].extend(said)

    @staticmethod
    def _joined(got):
        return {r: (np.concatenate(b), said) for r, (b, said) in got.items()}
