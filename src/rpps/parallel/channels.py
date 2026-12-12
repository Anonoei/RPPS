"""A profile's receiver on many channels at once, its first steps on a GPU: `Channels`"""
import numpy as np

from .. import _accel
from ..base.data import Data
from ..base.device import DeviceIn, BITS, SOFT, SAMPLES
from ..base.rpps import FLUSH, Stage
from ..profile.runner import Runner
from .batched import Cutter

def device_form(how, op, i, gpu, rows):
    """The device's form (rpps.base.device) of operator `op`, applied by `how`, on `i`, or None"""
    make = getattr(op, "device_form", None)
    return make(i, gpu, rows) if make is not None and how == ("+" if isinstance(op, Stage) else "/") else None

class Channels:
    """A profile receiving `channels` streams of one sample rate, in step: the steps from the first that have a form on
    a GPU run there for all of them at once, the rest on the host, a runner a channel.

        rx = rp.parallel.Channels(rp.profile.load("dvbs/qpsk_3_4"), channels=32, Fs=4e6, sps=4)
        outs = rx(samples)                  # samples (channels, n); outs: what each channel gave, as p.rx() would
        outs = rx(samples, flush=True)      # the last block
        print(rx.describe())                # which steps run where, and why the device stops where it does

    The fallback: from the first step without a device form (or with settings its form does not take) everything runs on
    the host; nothing goes back to the device. A profile with header controls, branches or bursts runs on the host
    whole, as does any without a GPU (or gpu=False).

    messages: have `take_messages()` give each channel's frames (TS packets, transfer frames). When the step that cuts
    them is the last, all of them run on the device and the frames are cut from what comes back, their fields read when
    first looked at; else that step and what follows run on the host. Either way their positions count from where the
    host took over. False: bytes only.

    The device's stages differ from the host's in rounding, and its Viterbi decodes in overlapped blocks: the same
    bits where the channel decodes, not at every bit of one that does not. block: the most samples a channel in one
    pass on the device (longer input is cut).

    flush=True ends the streams: reset() before the next ones."""
    def __init__(self, profile, channels, Fs, sps=None, gpu=True, block=65536, messages=True):
        self.profile, self.channels, self.Fs, self.block = profile, int(channels), float(Fs), int(block)
        self.sps = sps
        self._use_gpu, self._messages = bool(gpu), bool(messages)
        self.reset()

    def reset(self):
        """Ready for new streams, as a new Channels is: what is held, positions and messages not taken are dropped"""
        profile, sps, messages = self.profile, self.sps, self._messages
        gpu = _accel.gpu() if self._use_gpu else None
        self._ended = False
        self._forms, self._device_steps, self._why, self._cutter = [], [], None, None
        runner = profile.rx()
        slots = list(getattr(runner, "slots", ()))
        if gpu is None:
            self._why = "no GPU"
        elif type(runner) is not Runner or runner.entries:
            self._why = "header controls, branches or bursts"
        else:
            i = DeviceIn(SAMPLES, self.block, self.Fs, sps or 1)
            for k, slot in enumerate(slots):
                if messages and k in runner.units and k != len(slots) - 1:
                    self._why = f"{slot.how}{slot.op} cuts the messages"
                    break
                f = device_form(slot.how, slot.op, i, gpu, self.channels)
                if f is None:
                    self._why = f"{slot.how}{slot.op} has no device form here"
                    break
                self._forms.append(f)
                self._device_steps.append(f"{slot.how}{slot.op}")
                i = f.out
        for k, f in enumerate(self._forms): # (bits where the host gives LLRs: only where nothing later could use them)
            if f.slices and len(self._forms) < len(slots) and not any(g.checks for g in self._forms[k + 1:]):
                self._why = f"{slots[k].how}{slots[k].op} would give the host bits where it takes LLRs"
                del self._forms[k:], self._device_steps[k:]
                break
        n = len(self._forms)
        if messages and n and n == len(slots) and n - 1 in runner.units:
            self._cutter = Cutter(runner, slots[n - 1], self.channels)
        self._host_steps = [f"{s.how}{s.op}" for s in slots[n:]] if slots else [str(runner)]
        self._kind = self._forms[-1].out.kind if n else None
        self._tails, self._templates, self._at = [], [], [0]*self.channels
        for _ in range(self.channels):
            if not n:
                self._tails.append(profile.rx())
                self._templates.append(self._samples(np.zeros(0, np.complex64)))
                continue
            r = profile.rx()
            if n == len(r.slots):
                self._tails.append(None)
                continue
            # (what the host's own steps give the one after them: the form its tail is handed)
            head = Runner(r.slots[:n], f"{profile.name} rx", r.entries, "rx", profile=profile.name)
            self._templates.append(head(self._samples(np.zeros(0, np.complex64))))
            self._tails.append(self._tail())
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

    def _tail(self):
        """A runner of the steps the host runs"""
        r = self.profile.rx()
        if not self._forms:
            return r
        tail = r.slots[len(self._forms):]
        for k, slot in enumerate(tail):
            slot.index = k
        return Runner(tail, f"{self.profile.name} rx", r.entries, "rx", profile=self.profile.name)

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
        return [[] if t is None else t.take_messages() for t in self._tails]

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
        got = [[] for _ in range(self.channels)]
        if not self._forms:
            for c in range(self.channels):
                got[c].append(self._host(c, samples[c], flush))
        else:
            for a in range(0, samples.shape[1], self.block):
                self._pass(samples[:, a:a + self.block] if here else samples, False, got)
            if flush:
                self._pass(None, True, got)
                while any(f.backlog is not None and f.backlog() for f in self._forms):
                    self._pass(None, True, got)
                for c, tail in enumerate(self._tails):
                    if tail is not None:
                        got[c].append(self._host(c, None, True))
        return [np.concatenate(g) if g else self._empty(c) for c, g in enumerate(got)]

    def _empty(self, c):
        if self._tails[c] is None:
            return np.zeros(0, {BITS: bool, SOFT: np.float32}.get(self._kind, np.complex64))
        return np.zeros(0, bool)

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
        for c, y in enumerate(rows):
            failed = None
            if self._kind == BITS:
                # (bit 1: of a word Reed-Solomon could not correct)
                failed = (y & 2).astype(bool) if self._checks else None
                y = (y & 1).astype(bool)
            if self._tails[c] is None:
                got[c].append(y)
                if self._cutter is not None:
                    self._cutter.push(c, y, failed)
            elif len(y):
                got[c].append(self._host(c, y, False, failed))

    def _host(self, c, y, flush, failed=None):
        """What channel c's host runner gives for y (None: nothing more) after what it has had"""
        t = self._templates[c]
        if y is None:
            y = np.asarray(t.data)[:0]
        y = np.asarray(y, np.asarray(t.data).dtype)
        meta = t.meta.fork()
        meta.pos = self._at[c]
        self._at[c] += len(y)
        data = type(t)(y, t.CAT, t.DT, {FLUSH: bool(flush)}, meta, t.REP)
        data.failed = failed
        return np.asarray(self._tails[c](data))
