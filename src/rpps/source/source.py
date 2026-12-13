"""Sources and sinks of signal blocks

    src = rp.source.File("ci16", "capture.cs16", Fs=2e6, cf=100e6)
    for out in src(4096) + (lpf + dec):          # blocks flow through the pipeline, its state carried along
        ...
    src(4096) + (lpf + dec) >> rp.source.Sink("cf32", "out.iq")   # or straight into a sink

Threads: `.threaded()` puts everything before it in its own thread, and `.pipelined(pipe)` gives every stage of a
pipeline its own, connected by bounded queues. Stages overlap where they release the GIL (numpy, the rpps._native
kernels), and a radio is drained while the stages work:

    src(16384).threaded(drop=True).pipelined(agc + timing + carrier) >> sink
"""
import collections
import contextlib
import contextvars
import queue
import sys
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pysdrlib import units

from .. import _memory
from .. import base
from .. import events
from ..base import Stream, Data
from ..base.types import Rep
from ..errors import StreamError
from . import formats as fmts
from . import settings

def _close(it):
    """Close a generator: its `finally` runs now (a radio stops, a thread exits)"""
    close = getattr(it, "close", None)
    if close is not None:
        close()

class _End:
    """End of a threaded stream: carries the producer's exception, if any"""
    __slots__ = ("exc",)
    def __init__(self, exc=None):
        self.exc = exc

def _threaded(gen, depth, drop, name):
    """Iterate `gen` in a thread of its own, handing its items over through a queue of `depth`"""
    q = queue.Queue(maxsize=max(1, int(depth)))
    stop = threading.Event()

    def put(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def pump():
        it = iter(gen)
        end = _End()
        try:
            for b in it:
                if drop:
                    try:
                        q.put_nowait(b)
                    except queue.Full: # Counted in source samples, whatever rate the block is at
                        meta = getattr(b, "meta", None)
                        if meta is not None:
                            n, Fs, src = len(b), meta.state.Fs, meta.stream.src_Fs
                            meta.stream.dropped += int(round(n * src / Fs)) if Fs and src else n
                elif not put(b):
                    break
                if stop.is_set():
                    break
        except BaseException as e: # Re-raised in the consumer
            end = _End(e)
        finally:
            try:
                _close(it) # A generator source (a radio) cleans up in the thread that runs it
            except Exception:
                pass
        put(end)

    # (the thread reports to whoever watches here: rpps.events)
    t = threading.Thread(target=contextvars.copy_context().run, args=(pump,), daemon=True, name=name)
    t.start()
    try:
        while True:
            item = q.get()
            if isinstance(item, _End):
                if item.exc is not None:
                    raise item.exc
                return
            yield item
    finally:
        stop.set()
        while t.is_alive(): # Unblock a producer waiting on a full queue
            try:
                q.get_nowait()
            except queue.Empty:
                t.join(timeout=0.05)

class Blocks:
    """Blocks of a stream. The operators apply to every block as it is produced, with state carried between them

        blocks + stage      # DSP stage or pipeline (also blocks * pipe, blocks / pipe)
        blocks >> sink      # write every block; returns the sink
        blocks.threaded()   # everything so far runs in a thread of its own
        blocks.pipelined(a + b + c) # a, b and c each in a thread of their own

    A stage that splits a block (`rp.sync.Burst`: a list of bursts) gives its pieces one by one: what follows runs on each.
    """
    def __init__(self, gen):
        self._gen = gen

    def __iter__(self):
        return iter(self._gen)

    def close(self):
        """Stop a stream that is not read to its end: its source and threads are let go"""
        _close(self._gen)

    def _map(self, fn):
        def gen(src=self._gen):
            try:
                for b in src:
                    r = fn(b)
                    if isinstance(r, list): # A split (bursts): each piece goes on as a block
                        yield from r
                    else:
                        yield r
            finally:
                _close(src) # A generator expression would leave the source (and its threads) to the garbage collector
        return Blocks(gen())

    def __add__(self, pipe):
        return self._map(lambda b: b + pipe)
    def __mul__(self, pipe):
        return self._map(lambda b: b * pipe)
    def __truediv__(self, pipe):
        return self._map(lambda b: b / pipe)

    def __rshift__(self, sink):
        try:
            for b in self._gen:
                sink.write(b)
        finally:
            _close(self._gen)
        return sink

    def threaded(self, depth=8, drop=False):
        """Run everything before this point (the source, the stages applied so far) in its own thread

        depth: blocks the queue to the next thread holds.
        drop: when the queue is full, discard the block and count it in `stream.dropped` (source samples) instead of
            waiting. Use for a radio, which overruns anyway when it isn't read; the stream then has gaps: the stages
            carry on, and the positions of what follows count the block (`meta.pos` stays true to time).
        An exception in the thread is raised where the blocks are read; leaving the loop stops the thread (and
        closes the source).
        """
        return Blocks(_threaded(self._gen, depth, drop, "rpps-blocks"))

    def pipelined(self, pipe, depth=4):
        """blocks + pipe, with every top-level stage of the pipe in its own thread (and the source in another). A
        profile's receiver that branches runs its trunk in one and its branches in another (`pipelined_parts`)"""
        items = pipe.items if isinstance(pipe, base.Pipeline) else (pipe,)
        b = self.threaded(depth)
        for it in items:
            parts = it.pipelined_parts() if hasattr(it, "pipelined_parts") else (it,)
            for part in parts:
                b = (b + part).threaded(depth)
        return b

    def collect(self):
        """All the output joined into one array"""
        try:
            parts, total, check = [], 0, 0
            for b in self._gen:
                parts.append(np.asarray(b.data))
                total += parts[-1].nbytes
                if total > check: # (each time it doubles: joining them takes as much again)
                    _memory.need(total, "collect()", "write the blocks to a sink (>>) instead of collecting them")
                    check = 2*total
        finally:
            _close(self._gen)
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.complex64)

class Source:
    """Parent of the things that produce blocks. Call it with a block length for the blocks

    REP: the representation its blocks are (SAMPLES; a demodulator's ring of timed symbols is SYMBOLS), and APPLIED the
    sync it has done already ({"timing"}): `profile.rx(source=src)` skips the steps before and those (rpps.base, Contracts).
    ppm: how far the radio's reference is off (+15: its clock runs 15 ppm fast). The sample rate and the tuned frequency
    both come from it, so blocks carry Fs and cf times (1 + ppm 1e-6): what was actually sampled, and where.
    context: how the samples were received (a pysdrlib `RxContext`: `Device.get_rx_context()`, a SigMF recording's
        `pysdrlib:rx`; give one for a file that doesn't say), kept as `stream.rx`. A chain whose LO is above the signal
        (`context.inverted`: mirrored, and not `undone` by whoever wrote the samples) mirrors the spectrum: with
        `correct` (the default) the samples are conjugated here, every block and peek, so cf + f is over the air at f
        (`conjugated`; `stream.rx_conjugated`: put right, here or before). An inversion found later (rp.sync.Inversion)
        is then the transmitter's or a transponder's, not ours."""
    REP = Rep.SAMPLES
    APPLIED = frozenset()

    def __init__(self, Fs=1.0, cf=0.0, sps=0.0, ppm=0.0, context=None, correct=True):
        self.Fs, self.cf, self.sps, self.ppm = Fs, cf, sps, ppm
        self.stream = Stream(Fs) # Shared by every block this source makes
        self.correct = bool(correct)
        self.set_context(context)

    def set_context(self, context):
        """How the samples are received (see the class): a new one when the radio retunes or the chain changes"""
        self.context = context
        self.stream.rx, self.stream.rx_conjugated = context, self.conjugated or bool(getattr(context, "undone", False))

    @property
    def conjugated(self):
        """The samples come conjugated, putting right a chain that inverts the spectrum"""
        return bool(self.correct and self.context is not None and getattr(self.context, "inverted", False))

    def _sense(self, x):
        """x the right way round: conjugated when the chain inverts (and nobody undid it: `context.undone`)"""
        if self.conjugated and np.iscomplexobj(x):
            return np.conj(x)
        return x

    def _block(self, samples, flush=False):
        s = self.stream
        s.blocks += 1
        if self.Fs:
            s.add_air(len(samples) / self.Fs)
        k = 1.0 + self.ppm*1e-6
        return Data(self._sense(samples), flush=flush, Fs=self.Fs*k, sps=self.sps, cf=self.cf*k, stream=s)

    def _samples(self, count):
        raise NotImplementedError()

    def __call__(self, count, progress=None):
        """Blocks of `count` samples. progress: called with an rp.events.StreamEvent as they are read (`read`) and when
        samples are lost (`dropped`); without it, whoever is watching (rpps.events)"""
        return Blocks(self._reported(self._samples(count), None if progress is None else events.sink(progress)))

    def _total(self):
        """Samples in all, where the source has an end"""
        return None

    def _first_lost(self):
        """Where the samples lost since the last look began (None: a source that doesn't know)"""
        return None

    def _radio_said(self):
        """What a radio told since the last look, [(kind, what, sample)]: nothing, for a source that is no radio"""
        return ()

    def _reported(self, blocks, keep):
        tally = events.Tally("read", type(self).__name__, self._total())
        dropped, overload = 0, 0.0
        try:
            for block in blocks:
                with events.using(keep):
                    tally.add(len(block))
                    lost = block.meta.stream.dropped
                    if lost != dropped:
                        events.report("dropped", "samples", step=type(self).__name__, done=int(lost), sample=self._first_lost())
                        dropped = lost
                    if block.meta.stream.overload > overload: # (a worse one than any said)
                        overload = block.meta.stream.overload
                        events.report("overload", f"{overload:.2%} of the converter at full scale", step=type(self).__name__)
                    for kind, what, sample in self._radio_said():
                        events.report(kind, what, step=type(self).__name__, sample=sample)
                    if block.flush:
                        tally.close()
                yield block
            with events.using(keep):
                tally.close()
        except Exception: # (the stream ends in an error: what the radio reported before it is still said)
            with events.using(keep):
                for kind, what, sample in self._radio_said():
                    events.report(kind, what, step=type(self).__name__, sample=sample)
            raise
        finally:
            _close(blocks)

    def restart(self):
        """Start the stream over: the stages that ran on it forget their state"""
        self.stream.restart()

    def peek(self, count):
        """The first `count` samples as an array (not a block), without using them up: a File keeps its place"""
        raise StreamError(f"{type(self).__name__} can't peek")

    def __add__(self, pipe):
        raise StreamError("Give the source a block size first: source(4096) + stage")

class File(Source):
    """Samples from a file, in blocks (a short last block is delivered, flushing the stream)

    fmt: pysdrlib format name (see `rp.source.formats.ls()`); None: what the file's extension (".cs16", ".cu8"...) or
        SigMF metadata says
    Fs, cf, sps: what the capture was recorded with
    scale: integer formats become floats in [-1, 1), as a device's samples are
    context, correct: how it was received (a pysdrlib `RxContext`) and whether to undo an inverting chain (see Source)
    """
    def __init__(self, fmt, path, Fs=1.0, cf=0.0, sps=0.0, scale=True, context=None, correct=True):
        super().__init__(Fs, cf, sps, context=context, correct=correct)
        self.fmt = None if fmt is None else fmts.get(fmt)
        self._f = fmts.pysdrlib().File(path, None if self.fmt is None else self.fmt.name, scale=scale)
        self.fmt, self.path = self._f.fmt, self._f.get_path()
        self._start = 0 # The file's sample this source counts from (SigMF: its first capture's)

    def __str__(self):
        return str(self._f)

    def _total(self):
        return int(self.max_samp)

    max_samp = property(lambda self: max(0, self._f.max_samp - self._start))
    cur_samp = property(lambda self: self._f.cur_samp - self._start)

    @property
    def percent(self):
        """Fraction of the file read [0, 1]"""
        return self.cur_samp/self.max_samp if self.max_samp else 0.0

    def open(self):
        if not self._f.is_open:
            self._f.open()

    def close(self):
        if self._f.is_open:
            self._f.close()

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *a):
        self.close()

    def seek(self, samp):
        self._f.seek(int(samp) + self._start)

    def reset(self):
        self.seek(0)
        self.restart()

    def peek(self, count, start=0):
        """`count` samples from sample `start` (fewer near the end) as an array, leaving the read position where it was"""
        self._fits(min(int(count), self.max_samp - int(start)))
        pos, was_open = self.cur_samp, self._f.is_open
        self.seek(start)
        try:
            self.open()
            return self._writable(self._sense(self._f.read(int(count))))
        finally:
            self.seek(pos)
            if not was_open:
                self.close()

    def read(self, count):
        """The next `count` samples as an array (not a block)"""
        self.open()
        self._fits(min(int(count), self.max_samp - self.cur_samp))
        return self._writable(self._sense(self._f.read(int(count))))

    @staticmethod
    def _fits(count):
        _memory.need(8*count, f"reading {count} samples", "read in blocks: source(block)")

    @staticmethod
    def _writable(x):
        return x if x.flags.writeable else x.copy()

    def _samples(self, count):
        was_open = self._f.is_open
        self.open()
        try:
            for x in self._f.forward(int(count), partial=True): # A short last block at the end
                yield self._block(self._writable(x), flush=self._f.cur_samp >= self._f.max_samp)
        finally:
            if not was_open:
                self.close()

class Memory(Source):
    """Samples held in memory, in blocks (a short last block flushes the stream): what was captured from a device, for
    analysis that runs slower than the device does (`Memory.capture`), or an array made some other way"""
    def __init__(self, samples, Fs=1.0, cf=0.0, sps=0.0, context=None, correct=True):
        super().__init__(Fs, cf, sps, context=context, correct=correct)
        self.samples = np.asarray(samples)

    def __str__(self):
        return f"Memory({len(self.samples)} samples at {units.format(self.Fs, 'S/s')}, cf {units.format(self.cf, 'Hz')})"

    def _total(self):
        return len(self.samples)

    def peek(self, count, start=0):
        """`count` samples from sample `start` (fewer near the end), as an array"""
        return self._sense(self.samples[int(start):int(start) + int(count)].copy())

    def _samples(self, count):
        count = int(count)
        n = len(self.samples)
        for i in range(0, n, count):
            yield self._block(self.samples[i:i + count].copy(), flush=i + count >= n)

    @classmethod
    def capture(cls, source, count, block=2**16, skip=0):
        """The next `count` samples of a source (a Device), held: blocks as they come, then nothing more is read. The
        rate and centre are what the source settled on; dropped samples during the capture are in `.dropped`.
        skip: samples to read and throw away first (a radio just tuned can still deliver the old frequency for a while)"""
        _memory.need(16*int(count), f"capturing {int(count)} samples", "record to a file instead (source(block) >> sink)")
        out, n, thrown = [], 0, 0
        tally = events.Tally("read", "capture", int(count))
        for blk in source(block):
            if thrown < skip:
                thrown += len(blk)
                continue
            out.append(np.asarray(blk.data))
            n += len(out[-1])
            tally.add(min(len(out[-1]), count - tally.count))
            if n >= count:
                tally.close()
                break
        ctx = source.context
        if source.conjugated: # (its blocks came the right way round: the context says so)
            import dataclasses
            ctx = dataclasses.replace(ctx, undone=True)
        mem = cls(np.concatenate(out)[:count] if out else np.zeros(0, np.complex64), source.Fs, source.cf, source.sps,
                  context=ctx, correct=source.correct)
        mem.dropped = int(getattr(source.stream, "dropped", 0))
        return mem

def program_name():
    """The name a pysdrlib server shows for this program: `rpps <command>` for `python -m rpps <command>`, `rpps <script>`
    for a script (projects/, examples/), else `rpps`"""
    argv = sys.argv
    if not argv or not argv[0] or argv[0] == "-c":
        return "rpps"
    script = Path(argv[0])
    if script.name == "__main__.py" and script.parent.name == "rpps":
        return f"rpps {argv[1]}" if len(argv) > 1 and not argv[1].startswith("-") else "rpps"
    return "rpps" if script.stem in ("rpps", "pytest", "__main__") else f"rpps {script.stem}"

def open_device(device, open_args):
    """What a radio source or sink takes -> (device, open_args still to use, whether it was opened here). A driver name,
    target string or stream URL is opened now as pysdrlib's options open one (`pysdrlib.options.request`: `open_args`
    its `--arg`s), a `pysdrlib.Radio` (`pysdrlib.discover`) or `DeviceInfo` (`pysdrlib.find`) by `pysdrlib.open`; a
    device is given back. A radio opened here is the program's `program_name()` to a server, unless `open_args` has a
    `program`"""
    pysdrlib = fmts.pysdrlib()
    program = open_args.pop("program", None) or program_name()
    if isinstance(device, (pysdrlib.Radio, pysdrlib.DeviceInfo)):
        return pysdrlib.open(device, program=program, **open_args), {}, True
    if isinstance(device, str):
        want = open_args.pop("want", None) # (a server's or the machine's radio nearest it is chosen: pysdrlib.open's)
        req = pysdrlib.options.request({}, device)
        req.open_args.update(open_args)
        return req.open(program=program, **({} if not want or pysdrlib.targets.is_stream(device) else {"want": want})), {}, True
    return device, open_args, False

# gains that are not set once but kept: the radio's own AGC, and pysdrlib's, searched again as the signal changes
GAIN_MODES = ("agc", "track", "track-clip")
_SEARCH = {"auto": "snr", "auto-clip": "clip"} # a gain searched for once, when the blocks start: find_gain's goal

def _keep_gain(sdr, mode):
    """`set_rx_gain_mode`; pysdrlib's tracking searches as `_find_gain` does"""
    sdr.set_rx_gain_mode(mode, **({} if mode == "agc" else {"seconds": settings.source.AUTO_SECONDS}))

def _find_gain(sdr, goal):
    """pysdrlib's gain search over settings.source.AUTO_SECONDS a step (its own headroom: 6 dB over bursts)"""
    s = settings.source
    n = int(min(max(s.AUTO_SECONDS*sdr.get_rx_sample_rate(), s.AUTO_LEAST), s.AUTO_MOST))
    sdr.find_gain(goal=goal, count=n)

def parse_gain(gain):
    """A receive gain as written: a mode of GAIN_MODES, or what `pysdrlib.units.parse_gain` reads (a fraction 0-1,
    "30dB", "auto", "auto-clip"). ValueError: neither"""
    if gain in GAIN_MODES:
        return gain
    try:
        return units.parse_gain(gain)
    except ValueError as e:
        raise ValueError(f"{e}; or kept adjusting: {', '.join(GAIN_MODES)}") from None

class Device(Source):
    """Samples from a pysdrlib device (RTL-SDR, HackRF, ..., "sim", or "remote"): blocks until the loop is left. A device
    that is open already (pysdrlib.open gives one) stays open; one this opens (from a name) is closed by `close()`, or
    when it is lost; one made but not opened is opened for the blocks and closed when they end

        for blk in rp.source.Device("hackrf", cf=100e6, Fs=10e6)(8192) + rx: ...

    Positions and time come from the radio: samples it lost (an overrun) are counted in `meta.pos`, so a block after a
    gap starts further on and the stages carry the gap into theirs (one inside a block shows at the next block), and
    `stream.dropped` adds them up. The radio's `get_rx_context()` (its chain, reference, gains) is `stream.rx`; a chain that
    inverts the spectrum is undone here unless correct=False (see Source). `stream.t0` is the radio's clock (`hw_time`) where it timestamps its samples, else
    the host's `time.monotonic()` at the first sample, so `meta.time_of(k)` dates any item.

    When the device's frequency or rate changes while it streams (a "freq" / "rate" event: another program retuned it, a
    shared-memory publisher retuned), the block is cut there and the stream starts over (`restart`) at the new setting,
    positions counting from the change. When the device is lost (unplugged, a publisher that stopped: pysdrlib's
    `err.Lost`), the blocks end, the last one flushing, and `lost` says why. A recording played back as a device
    (the "file" driver without `loop`) ends the blocks too, with an empty flushing one.
    """
    def __init__(self, device, cf=None, Fs=None, rx_gain=None, sps=0.0, correct=True, lo_offset=None, notch=(),
                 **open_args):
        """device: a pysdrlib driver name ("hackrf"), a target string ("hackrf@SERIAL", "shm@rpps.ch3",
        "radiohost/hackrf-0", "radiohost/": the server picks), a raw I/Q stream ("tcpiq://host:port" connects to a sender,
        "tcpiq://:port" listens for one; "udpiq://:port" takes datagrams; its layout is `sample_format=`, default cf32),
        all opened here (`open_args`: what the device's open takes; `want={"freq": Hz, "rate": S/s}`: where the target leaves the
        choice of radio to pysdrlib, the one nearest it) and closed by `close()` or when it is lost; a
        `pysdrlib.Radio` or `DeviceInfo`, or a device you made
        (rp.source.Device(pysdrlib.device("sim", realtime=False))). rx_gain: the receive gain as a fraction 0-1 of the
        device's range (the same on any radio), decibels (`pysdrlib.units.dB(30)` or "30dB"), a {stage: gain} dict, "auto"
        (pysdrlib's `find_gain` when the blocks start, settings.source.AUTO_SECONDS a step: the least gain with about the
        best SNR; "auto-clip": the highest that doesn't clip; over bursts, both stay 6 dB under clipping), or kept adjusting (GAIN_MODES,
        `set_rx_gain_mode`: "track", "track-clip", searched the same way, and "agc" where the radio has one). A gain changed while receiving is
        noted at `stream.gain_at`, the position it holds from. lo_offset: the LO this far [Hz] below the frequency
        (pysdrlib's `set_rx_lo_offset`; "auto": settings.source.LO_SHARE of the rate), so the radio's DC leakage falls
        outside the band; the radio then runs faster and its DDC brings the stream back, where it has room. notch: signals to
        take out of the stream before anything decimates it (pysdrlib's `add_rx_notch`): frequencies over the air [Hz], or
        (frequency, width) pairs, for a strong one at a known frequency. Fs: any rate, those the radio has not through
        pysdrlib's DDC; one above what the radio carries without losing samples is warned of"""
        self.lost = None
        self._stopping = threading.Event() # `stop` was called
        self._heard = collections.deque()  # what the radio reported (pysdrlib's RxEvents), until the blocks say it
        self._changes = collections.deque() # ... of its settings: a new frequency, rate or gain, a reconnect
        self._said = collections.deque()   # ... placed in the stream: (kind, what, sample)
        self._lost_at = collections.deque() # where samples were lost (the first of those a "dropped" event says)
        self._waiting = None               # asked as samples are waited for: True ends the blocks too
        device, open_args, self._opened = open_device(device, open_args)
        self.sdr = device
        self.rx_gain = rx_gain
        self.lo_offset = lo_offset
        self.notch = [tuple(map(float, n)) if np.ndim(n) else (float(n),) for n in notch]
        self._open_args = open_args
        super().__init__(Fs if Fs is not None else self.sdr.get_rx_sample_rate(), cf if cf is not None else self.sdr.get_rx_freq(), sps,
                         correct=correct) # (the context once the radio is set up: `_samples`)

    def peek(self, count):
        """The first `count` samples from the device, as an array. A device can't rewind: these are not in the blocks
        that follow (rp.analysis.survey keeps them in Survey.head)"""
        for blk in self._samples(count):
            return np.asarray(blk.data)

    # What a radio's own events (pysdrlib's `Device.on_event`) are called here, and what they say
    _RADIO = {"loss": None, "stall": ("stalled", "the radio stopped delivering"), "unlocked": ("unlocked", "lost lock"),
              "locked": ("relocked", "locked again")}

    _SETTINGS = ("freq", "rate", "gain", "reconnect") # (pysdrlib's others, "bandwidth" and "antenna", change nothing here)

    def _changed(self):
        """The settings the radio changed since the last block, [RxEvent]"""
        got = list(self._changes)
        self._changes.clear()
        return got

    def _first_lost(self):
        got = next((at for at in self._lost_at if at is not None), None)
        self._lost_at.clear()
        return got

    def _radio_said(self):
        said = self._said
        while said:
            yield said.popleft()

    def _place(self, base):
        """Put what the radio reported where it happened: the stream's position (`base` + its index)"""
        heard = self._heard
        while heard:
            ev = heard.popleft()
            at = None if base is None else int(base + ev.index)
            if ev.kind == "loss":
                self._lost_at.append(None if at is None else max(0, at - int(ev.missing))) # (`index` is the first sample after the gap)
                continue
            kind, what = self._RADIO[ev.kind]
            if ev.kind in ("unlocked", "locked"): # (kept in the stream, for a recording to say)
                held = self.stream.unlocked
                if ev.kind == "unlocked":
                    held.append([self.stream.pos if at is None else at, None])
                elif held and held[-1][1] is None:
                    held[-1][1] = self.stream.pos if at is None else at
            self._said.append((kind, f"{what}: {ev.detail}" if ev.detail else what, at))

    def _samples(self, count):
        sdr = self.sdr
        mine = not sdr.state["open"] # A device opened already (pysdrlib.open) is the caller's: left open
        if mine:
            sdr.open(**self._open_args)
        try:
            try:
                if self.cf is not None and sdr.state["rx"]: # Already receiving: skip what is still settling from the tune
                    sdr.set_rx_freq(self.cf, flush=True)
                gain = parse_gain(self.rx_gain) if isinstance(self.rx_gain, str) else self.rx_gain
                mode = gain if isinstance(gain, str) and gain in GAIN_MODES else None
                goal = _SEARCH.get(gain) if isinstance(gain, str) else None
                sdr.initialize(freq=self.cf, rate=self.Fs, rx_gain=None if mode or goal else gain)
                if self.lo_offset is not None: # (before a gain is searched for: it is of what the radio then reads)
                    sdr.set_rx_lo_offset(settings.source.LO_SHARE*sdr.get_rx_sample_rate() if self.lo_offset == "auto"
                                         else self.lo_offset)
                for n in self.notch:
                    sdr.add_rx_notch(*n)
                most = sdr.caps.max_rate()
                if most is not None and sdr.get_rx_sample_rate() > most:
                    warnings.warn(f"{type(sdr).NAME} at {units.format(sdr.get_rx_sample_rate(), 'S/s')}: over "
                                  f"{units.format(most, 'S/s')} it is expected to lose samples", stacklevel=2)
                if mode:
                    _keep_gain(sdr, mode)
                if goal:
                    _find_gain(sdr, goal)
            except BaseException: # (a frequency the radio can't tune: one opened here is not left open)
                self.close()
                raise
            self.cf, self.Fs = sdr.get_rx_freq(), sdr.get_rx_sample_rate() # What the hardware settled on
            self.stream.src_Fs = self.Fs
            self.set_context(sdr.get_rx_context())
            s = self.stream
            base = None
            from pysdrlib import err
            def listen(ev): # (in the thread that reads: placed from the loop, where the stream's position is known)
                (self._heard if ev.kind in self._RADIO else self._changes).append(ev)
            sdr.on_event(listen, kinds=set(self._RADIO) | set(self._SETTINGS)) # (loss and overload come in the blocks' meta)
            try:
                # Exactly `count` samples a block, cut short where the frequency or rate changes; starts and stops receiving
                stop = SimpleNamespace(is_set=lambda: self._stopping.is_set() or bool(self._waiting and self._waiting()))
                with sdr.stream(count, meta=True, cut=True, stop=stop) as rx:
                    for x, m in rx:
                        moved = self._changed() # (what the radio changed as this block was read: pysdrlib's on_event)
                        changed = [e for e in moved if e.kind in ("freq", "rate")]
                        if changed:
                            for ev in changed:
                                if ev.kind == "freq":
                                    self.cf = float(ev.value)
                                else:
                                    self.Fs = float(ev.value)
                            # A new setting: what the stages tracked no longer holds. Positions count from the change
                            self.restart()
                            self.set_context(sdr.get_rx_context())
                            s = self.stream
                            s.src_Fs = self.Fs
                            base = -m.index
                            t = m.hw_time if m.hw_time is not None else m.time
                            if t is not None and self.Fs:
                                s.t0 = t
                        elif base is None: # pysdrlib counts from this stream's start; ours may have run before
                            base = s.pos - m.index
                            t = m.hw_time if m.hw_time is not None else m.time
                            if s.t0 is None and t is not None and self.Fs:
                                s.t0 = t - s.pos/self.Fs
                        s.pos = max(s.pos, base + m.index) # Samples the radio lost (or discarded settling) are counted
                        s.dropped += m.dropped
                        if m.overload is not None and m.overload >= settings.source.OVERLOAD:
                            s.overload, s.overload_at = max(s.overload, float(m.overload)), s.pos
                        self._place(base)
                        for e in moved:
                            if e.kind == "reconnect": # (the radio came back and receiving started again)
                                self._said.append(("reconnected", "the radio came back", s.pos))
                        if any(e.kind == "gain" for e in moved): # (tracking, or another program, moved it: from here)
                            self.set_context(sdr.get_rx_context())
                            s.gain_at = s.pos
                        yield self._block(x)
                self._place(base)
                if stop.is_set() or getattr(sdr, "eof", False): # Stopped, or a recording ran out: what the stages hold comes out
                    yield self._block(np.zeros(0, np.complex64), flush=True)
            except err.Lost as e: # The device (or a shared-memory publisher) is gone: the stream ends here
                self.lost = str(e)
                tail = getattr(e, "samples", None) # (what was there short of a whole block: pysdrlib gives it with the error)
                tm = getattr(e, "meta", None)
                if tm is not None and base is not None: # placed by its index, a gap before it counted as any other
                    s.pos = max(s.pos, base + tm.index)
                    s.dropped += tm.dropped
                self._place(base)
                yield self._block(np.zeros(0, np.complex64) if tail is None else np.asarray(tail, np.complex64), flush=True)
                if self._opened:
                    self.close()
            finally:
                self._place(base) # (a stall's event comes before the error that ends the stream)
                with contextlib.suppress(Exception):
                    sdr.off_event(listen)
        finally:
            self._stopping.clear()
            if mine and sdr.state["open"]:
                sdr.close()

    def stop(self):
        """End the blocks being read, from another thread, also while they wait for samples (a sender that is silent).
        Called with none being read, it ends the next"""
        self._stopping.set()

    def record(self, path, seconds, block=1 << 16, silence=10.0):
        """`seconds` of the radio into `path` (a `Sink`'s: a SigMF recording says its rate and frequency), then it stops
        receiving. Progress and a stop are as any long work's (rpps.events): a stop leaves what there was by then.
        It gives up when no block has come for `silence` seconds (and the time a block takes).
        -> the samples written (0: nothing came, and no file is made). Samples the radio lost are in `stream.dropped`

            rp.source.Device("hackrf", cf=433.92e6, Fs=2e6).record("cap.sigmf", seconds=2)
        """
        if not seconds > 0:
            raise ValueError(f"record: seconds above 0, not {seconds}")
        blocks, out, got, want = self(block), None, 0, None
        last = time.monotonic()
        def quiet():
            events.checkpoint()
            return time.monotonic() - last > silence + block/(self.Fs or 1.0)
        self._waiting = quiet
        try:
            for blk in blocks:
                last = time.monotonic()
                if not len(blk.data):
                    continue
                if out is None: # (the rate and frequency the radio settled on)
                    out, want = Sink("cf32", str(path), Fs=self.Fs, cf=self.cf), int(round(seconds*self.Fs))
                x = np.asarray(blk.data)[:want - got]
                out.write(blk if len(x) == len(blk.data) else x) # (a whole block says what it knows: samples lost, a lock lost)
                got += len(x)
                events.emit("trying", "recording", done=got, total=want)
                if got >= want:
                    break
        finally:
            self._waiting = None
            blocks.close()
            if out is not None:
                out.close()
        return got

    def close(self):
        """Close a device this opened from a target string (one opened by name is closed when its blocks end)"""
        if self._opened and self.sdr.state["open"]:
            self.sdr.close()

class Sink:
    """Write blocks to a file with pysdrlib's FileSink: `block >> sink` or `blocks >> sink`

    The file is opened when the sink is made. Use it as a context manager (or `close()`) to finish the file.
    fmt: a format name or SigMF datatype ("cf32", "ci16", "ci16_le"); None: what the extension names, else cf32.
    A SigMF recording (a path ending .sigmf, .sigmf-data or .sigmf-meta) takes its sample rate, centre frequency and
    receive context from the blocks (or Fs, cf and context here, which win), with a capture where cf changes and an
    annotation where samples are missing; blocks of two sample rates are refused. `annotate` marks samples of your own.
    scale: samples in [-1, 1) are stored at the format's full scale (FileSink's `scale`, the inverse of File's)
    clip: saturate what is out of range instead of failing (FileSink counts it in `clipped` and warns when closed)
    digital_gain, description, extra: SigMF only, FileSink's (samples stored multiplied, which reading divides out;
    what the recording is; more global fields: your own "namespace:name", and `core:` ones it doesn't write)
    """
    def __init__(self, fmt, path, scale=True, append=False, clip=True, Fs=None, cf=None, context=None, digital_gain=None,
                 extra=None, description=None):
        fmt = None if fmt is None else fmts.get(fmt).name
        pysdrlib = fmts.pysdrlib()
        self._sink = pysdrlib.FileSink(path, fmt, append=append, open=True, clip=clip, scale=scale, rate=Fs, freq=cf,
                                       context=context, digital_gain=digital_gain, extra=extra,
                                       description=description)
        self.fmt = self._sink.fmt
        from .sigmf import Followed # (sigmf builds on this module)
        self._followed = Followed() if self._sink.sigmf else None
        self._given_cf = cf is not None
        self._sent = events.Tally("sent", "Sink")

    @property
    def path(self):
        return self._sink.path

    @property
    def count(self):
        return self._sink.count

    @property
    def clipped(self):
        """Samples that were saturated"""
        return self._sink.clipped

    def annotate(self, comment=None, start=None, count=None, label=None, freq=None, **fields):
        """Mark samples in a SigMF recording's metadata (FileSink.annotate; freq: (lower, upper) edges on the air, Hz)"""
        self._sink.annotate(comment, start, count, label, freq=freq, **fields)
        return self

    def write(self, data):
        x = np.asarray(data.data if isinstance(data, base.data.DataBlock) else data)
        if self._followed is not None and isinstance(data, base.data.DataBlock):
            self._say(data)
        self._sink.write(x)
        self._sent.add(len(x))
        return self

    def _say(self, data):
        """Put into the SigMF metadata what the block says of the recording"""
        first = self._followed.Fs is None
        retuned, missing, notes = self._followed.take(data)
        sink = self._sink
        if first:
            if sink.rate is None:
                sink.rate = self._followed.Fs
            if not self._given_cf:
                sink.retune(self._followed.cf)
            if sink.context is None and self._followed.context is not None:
                sink.set_context(self._followed.context)
        elif retuned is not None:
            sink.retune(retuned)
        if missing:
            sink.missing(missing)
        for at, label, comment in notes: # (what the radio said of its lock: SigMF annotations, at the sample it applies to)
            sink.annotate(comment, start=sink.count + at, label=label)

    def close(self):
        self._sent.close()
        if self._sink.f is not None:
            self._sink.close()

    def __enter__(self):
        return self
    def __exit__(self, *a):
        self.close()
