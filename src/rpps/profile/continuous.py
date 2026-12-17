"""A transmitter that never stops: the packets of a source put into one stream of a profile's idle fill, out of a radio

    enc = rp.profile.Encoder("ax25/afsk1200", rate=1200, continuous=True)
    with rp.source.Tun("rpps1", mode="tap") as tap:
        ContinuousTx(enc, lambda Fs: rp.source.DeviceSink("hackrf", cf=433.8e6, Fs=Fs),
                     tap.packets(), lossless=False).run()

The profile's "idle" (rpps.profile.idle) says what a transmitter sends with no frame to send, a flag or a unit. `run` sends it
from the first sample, and a packet from the source goes in where the idle unit being sent ends: no key-up, no gap, no restart
of the line coding, the shaping or the carrier. A packet the profile can't make (shorter or longer than its framing takes) is
left out and counted, as `Encoder.single` would refuse it.

How long a packet waits is what the radio holds ahead of it: the pump makes a chunk (settings.continuous.CHUNK_S of idle, at
least one unit) only when the radio has fewer than settings.continuous.AHEAD_S seconds queued (`sink.pending()`), and wakes the
moment a packet arrives. A sink that doesn't count what it holds (a file) is written as fast as it takes: for a source that
ends, then.

`stats` (and the `report` callback, a dict a packet and a second of the stream): packets, bytes, left (not made), dropped
(a live source's queue was full), samples, idle (samples of idle), latency_s (the last packet's: read to its first sample queued,
plus what the radio holds ahead), latency_max_s, underruns (what the sink counts: the radio sent silence).
"""
import queue
import threading
import time

from .. import _strings
from .._sentinel import SENTINEL
from ..errors import ConfigError
from . import settings

_s = _strings.of(__name__)

class ContinuousTx:
    """A continuous Encoder's stream into a sink, packets from a source in it (see the module)

    encoder: Encoder(..., continuous=True). open_sink: a function of the output rate that gives the sink (`write(Data)`, and
    `pending()` (None: it can't count what it holds) and `underruns` where it has them), called once the stream's first samples are made; `close()` ends the run.
    packets: an iterable of (bytes, link type or None), read in a thread of its own; None: idle only. lossless: wait for room
    for each (a file or a capture), else a full queue drops the packet (a live interface). convert(packet, link type) ->
    (bytes, fields): what the Encoder sends (default: its capture rule undone, `Encoder.unpacket`)"""
    def __init__(self, encoder, open_sink, packets=None, lossless=False, convert=None, report=None, ahead=SENTINEL,
                 chunk=SENTINEL, depth=SENTINEL, clock=time.monotonic):
        if not getattr(encoder, "continuous", False):
            raise ConfigError(_s.continuoustx_the_encoder_is_made_with())
        self.enc, self.open_sink, self.packets, self.lossless = encoder, open_sink, packets, bool(lossless)
        self.convert = convert if convert is not None else encoder.unpacket
        self.report, self.clock = report, clock
        self.ahead = settings.continuous.AHEAD_S if ahead is SENTINEL else float(ahead)
        self.chunk = settings.continuous.CHUNK_S if chunk is SENTINEL else float(chunk)
        self.depth = settings.continuous.QUEUE if depth is SENTINEL else int(depth)
        self.sink, self.Fs = None, None
        self.stop_event = threading.Event()
        self.stats = {"packets": 0, "bytes": 0, "left": 0, "dropped": 0, "samples": 0, "idle": 0,
                      "latency_s": None, "latency_max_s": 0.0, "underruns": 0}
        self._queue = queue.Queue(self.depth)
        self._ended = threading.Event() # (the source has no more)
        self._reader = None

    def stop(self):
        """End the run at its next chunk (from another thread, or a signal)"""
        self.stop_event.set()

    # ---- the source

    def _read(self):
        try:
            for item in self.packets:
                stamped = (*item, self.clock())
                if self.lossless:
                    while not self.stop_event.is_set():
                        try:
                            self._queue.put(stamped, timeout=settings.continuous.POLL_S)
                            break
                        except queue.Full:
                            pass
                else:
                    try:
                        self._queue.put_nowait(stamped)
                    except queue.Full:
                        self.stats["dropped"] += 1
                if self.stop_event.is_set():
                    break
        except (OSError, ValueError): # (an interface closed under the reader)
            pass
        finally:
            self._ended.set()

    # ---- the stream

    def _put(self, out, idle):
        if self.sink is None:
            self.Fs = out.meta.Fs
            self.sink = self.open_sink(self.Fs)
            self._t0 = self.clock() # (the radio plays from the first write: a sink that can't count what it holds is judged by this)
        if len(out):
            self.sink.write(out)
        s = self.stats
        s["samples"] += len(out)
        s["idle"] += len(out) if idle else 0
        if getattr(self.sink, "underruns", None) is not None:
            s["underruns"] = self.sink.underruns

    def _held(self):
        """Samples the radio holds that a packet written now waits behind: the sink's count, else this clock against the samples
        written (a radio that plays in real time from its first sample); None for a sink that takes samples at once (a file)"""
        if not hasattr(self.sink, "pending"):
            return None
        held = self.sink.pending()
        if held is None:
            held = max(0, self.stats["samples"] - (self.clock() - self._t0)*self.Fs)
        return held

    def _said(self):
        if self.report is not None:
            self.report(**self.stats)

    def run(self, duration=None):
        """Send until `stop()`, Ctrl-C, `duration` seconds of the stream (None: no limit), or, for a source that ends, until
        it has and its packets are sent. Then the flags a transmission ends with. -> `stats`"""
        enc, s = self.enc, self.stats
        units = enc.units(self.chunk)
        if self.packets is not None:
            self._reader = threading.Thread(target=self._read, daemon=True, name="continuous-source")
            self._reader.start()
        said = 0.0
        try:
            self._put(enc.fill(units=units), True)
            while not self.stop_event.is_set():
                if duration is not None and s["samples"] >= duration*self.Fs:
                    break
                if self._ended.is_set() and self._queue.empty() and duration is None:
                    break
                pending = self._held()
                wait = 0.0
                if pending is not None and pending > self.ahead*self.Fs:
                    wait = (pending - self.ahead*self.Fs)/self.Fs
                item = None
                paced = pending is not None
                if not paced and self.lossless and self.packets is not None:
                    wait = settings.continuous.POLL_S # (a sink that takes samples at once, a source that ends: the next packet, not idle between)
                try:
                    item = self._queue.get(timeout=wait) if wait > 0 else self._queue.get_nowait()
                except queue.Empty:
                    pass
                if item is None:
                    if not wait:
                        self._put(enc.fill(units=units), True)
                    continue
                pkt, lt, arrived = item
                try:
                    data, fields = self.convert(pkt, lt)
                    out = enc.bits(data, fields)
                except ValueError as e: # (a packet its framing can't take: not sent, said)
                    s["left"] += 1
                    if self.report is not None:
                        self.report(why=str(e), **s)
                    continue
                s["packets"] += 1
                s["bytes"] += len(pkt)
                held = (pending or 0)/self.Fs
                s["latency_s"] = self.clock() - arrived + held
                s["latency_max_s"] = max(s["latency_max_s"], s["latency_s"])
                self._put(out, False)
                self._said()
                if s["samples"]/self.Fs - said >= settings.continuous.REPORT_S:
                    said = s["samples"]/self.Fs
                    self._said()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop_event.set()
            if self.sink is not None:
                self._put(enc.flush(), False)
                self._said()
        return s
