"""A profile's receiver on many channels at once: `Channels`, the one way many streams are received together

Every profile's receiver is taken as two parts. The front (Runner.front: the steps no header reads or drives) is one set of
rows for all the channels, on a GPU where its steps have a device form (rpps.base.rows.gpu_form, as
rpps.base.rows.Chain's). What follows, whatever it is (headers, frames, branches, bursts), is each channel's own runner,
the channels as tasks of one batcher (rpps._batcher), so that the array work several of them ask for at once runs as one
batch."""
import numpy as np

from .. import _accel
from .._batcher import Batcher
from ..base.data import Data
from ..base.device import DeviceIn, BITS, SOFT, SAMPLES
from ..base.rows import gpu_form
from ..base.rpps import FLUSH
from ..code.coding import sharing
from ..profile.runner import Runner
from .batched import Cutter

def _head(runner):
    """The runner of the steps on the stream of a profile's receiver, None where it starts with something else"""
    if type(runner) is Runner:
        return runner
    return next((r for name in ("pre", "trunk") if type(r := getattr(runner, name, None)) is Runner), None)

def _reorder(runner, order):
    """The receiver with its head's first steps in `order`"""
    head = _head(runner)
    head.slots[:len(order)] = [head.slots[k] for k in order]
    for k, slot in enumerate(head.slots):
        slot.index = k
    return runner

def _rest(runner, n):
    """The receiver without the first `n` steps of its head (None: nothing is left of it)"""
    head = _head(runner)
    if not n:
        return runner
    if head is runner:
        return None if n == len(runner.slots) else runner.after(n)
    name = "pre" if getattr(runner, "pre", None) is head else "trunk"
    setattr(runner, name, None if n == len(head.slots) else head.after(n))
    return runner

class Channels:
    """A profile receiving `channels` streams of one sample rate, in step: the front's steps with a form on a GPU run there
    for all of them at once, the rest on the host, a runner a channel (see the module).

        rx = rp.parallel.Channels(rp.profile.load("dvbs/qpsk_3_4"), channels=32, Fs=4e6, sps=4)
        outs = rx(samples)                  # samples (channels, n); outs: what each channel gave, as p.rx() would
        outs = rx(samples, flush=True)      # the last block
        print(rx.describe())                # which steps run where, and why the device stops where it does

    The device goes as far as the first step without a device form (or with settings its form does not take) or the end of
    the front; nothing goes back to it. Without a GPU (or gpu=False) every step runs on the host.

    messages: have `take_messages()` give each channel's frames (TS packets, transfer frames). When the step that cuts
    them is the last and all run on the device, the frames are cut from what comes back, their fields read when first
    looked at; else that step and what follows run on the host, and a frame's position is that of its place in what the
    host took over, brought back to samples (to within the front's filters' delay). False: bytes only.

    The device's stages differ from the host's in rounding, and its Viterbi decodes in overlapped blocks: the same
    bits where the channel decodes, not at every bit of one that does not. block: the most samples a channel in one
    pass on the device (longer input is cut).

    flush=True ends the streams: reset() before the next ones."""
    def __init__(self, profile, channels, Fs, sps=None, gpu=True, block=65536, messages=True):
        self.profile, self.channels, self.Fs, self.block = profile, int(channels), float(Fs), int(block)
        self.sps = sps
        self._use_gpu, self._messages = bool(gpu), bool(messages)
        self.reset()

    @sharing() # (the channels' receivers share their codes, each built once: an LDPC code takes a while)
    def reset(self):
        """Ready for new streams, as a new Channels is: what is held, positions and messages not taken are dropped"""
        profile, sps, messages = self.profile, self.sps, self._messages
        gpu = _accel.gpu() if self._use_gpu else None
        self._ended = False
        self._forms, self._device_steps, self._why, self._cutter = [], [], None, None
        runner = profile.rx()
        head = _head(runner)
        slots = [] if head is None else list(head.slots)
        front = 0 if head is None else head.front(cut_last=head is runner or not messages)
        self._order = order = list(range(front)) # (the head's first steps as they run)
        if gpu is None:
            self._why = "no GPU"
        elif head is None:
            self._why = f"a {type(runner).__name__} has no steps on the stream before the rest"
        else:
            i = DeviceIn(SAMPLES, self.block, self.Fs, sps or 1)
            k = 0
            while k < front:
                slot = slots[order[k]]
                f = gpu_form(slot.how, slot.op, i, gpu, self.channels)
                if f is None:
                    # (a step that only conjugates waits for a conjugate symmetric one after it that the device takes)
                    after = slots[order[k + 1]] if k + 1 < front else None
                    if (getattr(slot.op, "CONJUGATES", False) and getattr(after and after.op, "conjugate_symmetric", False)
                            and gpu_form(after.how, after.op, i, gpu, self.channels) is not None):
                        order[k], order[k + 1] = order[k + 1], order[k]
                        continue
                    self._why = f"{slot.how}{slot.op} has no device form here"
                    break
                self._forms.append(f)
                self._device_steps.append(f"{slot.how}{slot.op}")
                i = f.out
                k += 1
            else:
                if front < len(slots):
                    self._why = f"{slots[front].how}{slots[front].op} and what follows are each channel's own"
        whole = head is runner # (nothing but these steps: all of them on the device leaves the host nothing)
        for k, f in enumerate(self._forms): # (bits where the host gives LLRs: only where nothing later could use them)
            if f.slices and not (whole and len(self._forms) == len(slots)) and not any(g.checks for g in self._forms[k + 1:]):
                self._why = f"{slots[k].how}{slots[k].op} would give the host bits where it takes LLRs"
                del self._forms[k:], self._device_steps[k:]
                break
        n = len(self._forms)
        if messages and whole and n and n == len(slots) and n - 1 in head.units:
            self._cutter = Cutter(runner, slots[n - 1], self.channels)
        rest = [slots[k] for k in order[n:]] + slots[front:]
        self._host_steps = [f"{s.how}{s.op}" for s in rest] if whole else [*(f"{s.how}{s.op}" for s in rest), type(runner).__name__]
        self._kind = self._forms[-1].out.kind if n else None
        self._tails, self._templates, self._at = [], [], [0]*self.channels
        for _ in range(self.channels):
            r = profile.rx()
            if not n:
                self._tails.append(r)
                self._templates.append(self._samples(np.zeros(0, np.complex64)))
                continue
            _reorder(r, order)
            front_ = Runner(_head(r).slots[:n], f"{profile.name} rx", _head(r).entries, "rx", profile=profile.name)
            tail = _rest(r, n)
            self._tails.append(tail)
            # (what the host's own steps give the one after them: the form the tail is handed)
            self._templates.append(None if tail is None else front_(self._samples(np.zeros(0, np.complex64))))
        self.gpu = gpu
        self._checks = any(f.checks for f in self._forms) # (a device step says which of its words failed)

    def _samples(self, x):
        return Data(x, Fs=self.Fs, sps=self.sps)

    def restart(self, c):
        """Channel c as at the start of a stream, the others going on: another signal takes its place. What it holds and
        its messages not taken are dropped. Its device stages stay in step with the others (a window grid that began
        before it did), so its output is not byte for byte a new stream's"""
        for f in self._forms:
            if f.stage is not None:
                f.stage.restart(c)
        if self._cutter is not None:
            self._cutter.restart(c)
        if self._tails[c] is not None:
            self._tails[c] = self._tail()
        self._at[c] = 0

    def counters(self):
        """Where the device's stages are, for all channels together: it follows from the samples a channel given so far,
        in the blocks they came in"""
        return tuple(f.stage.counters() if hasattr(f.stage, "counters") else None for f in self._forms)

    def set_counters(self, counters):
        """Take the `counters` of a Channels of this profile and rate: before the first samples, to go on beside it"""
        for f, c in zip(self._forms, counters, strict=True):
            if c is not None:
                f.stage.set_counters(c)

    def take(self, c, other, from_c):
        """Channel c goes on as `other`'s channel `from_c` would: what it holds and where it is in its stream. Both of one
        profile and rate, every step on the device, and at the same `counters`"""
        if any(t is not None for t in (self._tails[c], other._tails[from_c])):
            raise ValueError("take: channels whose every step runs on the device")
        if self.counters() != other.counters():
            raise ValueError("take: the two are not at the same counters")
        for f, g in zip(self._forms, other._forms, strict=True):
            if f.stage is not None:
                self.gpu.take_rows(f.stage, c, g.stage, from_c)
        if self._cutter is not None:
            self._cutter.take_from(c, other._cutter, from_c)
        self._at[c] = other._at[from_c]

    @sharing()
    def _tail(self):
        """A runner of what the host runs"""
        runner = self.profile.rx()
        return _rest(_reorder(runner, self._order) if self._forms else runner, len(self._forms))

    def describe(self):
        """The steps on the device and on the host, and what stopped the device"""
        lines = [f"device: {' '.join(self._device_steps) or '-'}",
                 f"host:   {' '.join(self._host_steps) if self._tails[0] is not None else '-'}"]
        if self._why and self._tails[0] is not None:
            lines.append(f"        ({self._why})")
        return "\n".join(lines)

    @property
    def on_device(self):
        """How many of the steps run on the device"""
        return len(self._forms)

    def take_messages(self):
        """The frames decoded since the last call: a list a channel. Where every step runs on the device, `sample` is the
        frame's first bit in what the channel has given, and `time` is None"""
        if self._cutter is not None:
            return self._cutter.take()
        out = [[] if t is None else t.take_messages() for t in self._tails]
        if not self._forms:
            return out
        scale = self.Fs/self._forms[-1].out.Fs # (the tail counts in what the front gives: back to samples)
        return [[m.placed(m.sample*scale, self.Fs) for m in said] for said in out]

    def __call__(self, samples, flush=False):
        """samples (channels, n), or rows already on the GPU (rpps._gpu's DeviceArray, `block` samples at most) where
        every step runs there"""
        here = not hasattr(samples, "buffer") or isinstance(samples, np.ndarray)
        if here:
            samples = np.ascontiguousarray(samples, np.complex64)
        elif not self._forms or samples.shape[1] > self.block:
            raise ValueError(f"rows on the device: for a receiver with device steps, {self.block} samples at most")
        if samples.ndim != 2 or len(samples) != self.channels:
            raise ValueError(f"{self.channels} channels of samples (channels, n), not {samples.shape}")
        if self._ended:
            raise ValueError("these streams ended with flush=True: reset() before the next ones")
        self._ended = bool(flush)
        got = [[] for _ in range(self.channels)] # what the front gave each channel: items, and failed masks
        if self._forms:
            for a in range(0, samples.shape[1], self.block):
                self._pass(samples[:, a:a + self.block] if here else samples, False, got)
            if flush:
                self._pass(None, True, got)
                while any(f.backlog is not None and f.backlog() for f in self._forms):
                    self._pass(None, True, got)
        else:
            got = [[(samples[c], None)] for c in range(self.channels)]

        def run(c):
            items = [y for y, _ in got[c]]
            if self._tails[c] is None:
                return np.concatenate(items) if items else np.zeros(0, {BITS: bool, SOFT: np.float32}.get(self._kind, np.complex64))
            failed = None
            if any(f is not None for _, f in got[c]):
                failed = np.concatenate([f for _, f in got[c]])
            y = np.concatenate(items) if len(items) > 1 else items[0] if items else None
            return self._host(c, y, flush, failed)
        host = [c for c in range(self.channels) if self._tails[c] is not None]
        if len(host) < 2:
            return [run(c) for c in range(self.channels)]
        done = dict(zip(host, Batcher(self.gpu).map(run, host))) # (together: what they ask for at once runs as one)
        return [done[c] if c in done else run(c) for c in range(self.channels)]
    def _pass(self, x, flush, got):
        """A block (or the end: x None, flush) through the device, then to the tails"""
        for f in self._forms:
            x = f.push(x, flush)
        if x is None:
            return
        if isinstance(x, np.ndarray):
            rows = list(x)
        else:
            rows = x.numpy()
        real = self._forms[-1].out.real
        for c, y in enumerate(rows):
            if real:
                y = y.real
            failed = None
            if self._kind == BITS:
                # (bit 1: of a word Reed-Solomon could not correct)
                failed = (y & 2).astype(bool) if self._checks else None
                y = (y & 1).astype(bool)
            got[c].append((y, failed))
            if self._cutter is not None:
                self._cutter.push(c, y, failed)

    def _host(self, c, y, flush, failed=None):
        """What channel c's host runner gives for y (None: nothing more) after what it has had: an array, or for a
        receiver that gives bursts or branches, what it gives"""
        t = self._templates[c]
        if y is None:
            y = np.asarray(t.data)[:0]
        y = np.asarray(y, np.asarray(t.data).dtype)
        meta = t.meta.fork()
        meta.pos = self._at[c]
        self._at[c] += len(y)
        data = type(t)(y, t.CAT, t.DT, {FLUSH: bool(flush)}, meta, t.REP)
        data.failed = failed
        out = self._tails[c](data)
        return out if isinstance(out, (list, dict)) else np.asarray(out)
