"""A continuous transmitter's idle fill: what it sends with no data, how it starts and how it ends

A broadcast transmitter never stops and never runs empty: with nothing to send it sends filler (MPEG null packets), and
its memories (an interleaver's delay lines, a scrambler's phase) always hold what it sent before. A profile says so:

    "idle": {"unit": {"bits": 1504, "head": "0x471FFF10", "fill": 255},   the filler: `head`, then `fill` bytes to `bits`
             "warm": 104,      filler units sent before the first data, their output not: the transmitter starts as one that
                               has been running (an interleaver's lines full of filler, not zeros, which no running one sends)
             "tail": 52,       filler units after the last data at least: through every memory (an interleaver's delay)
             "frame": 312,     ... and then to a whole frame of units, counted from the warm-up's start (a field: 312
                               packets), so the transmission ends where a frame does
             "at": "tsh"}      the units are what this step gives, transmitting (transport packets); the steps from it on
                               (in receive order) make them of the data (sections), and the filler goes in after them.
                               Default: the transmitter's input. A control may not drive across it

`p.tx()` then gives an IdleTxRunner around the transform runner: data goes in whole units (a stream whose data is not
whole units at its end is refused), the output starts after the warm-up (its positions count from there), and a flush
adds the tail. Between calls nothing is added: a caller with no data for a while sends `tx.idle(n)`, n filler units.
"""
import numpy as np

from ..base.data import Data, DataBlock
from ..base.meta import Meta
from ..errors import ConfigError

KEYS = {"unit", "warm", "tail", "frame", "at", "comment"}


class IdleTxRunner:
    """A transform runner (rpps.profile.runner.Runner) with a continuous transmitter's idle fill (see the module)"""

    def __init__(self, runner, spec, name, units=None):
        """units: the runner of the steps that make the units of the data (`at`), else None"""
        from ..link.packets import filler
        spec = dict(spec)
        if set(spec) - KEYS or "unit" not in spec:
            raise ConfigError(f"{name}: \"idle\" takes {sorted(KEYS)} (needs unit), not {sorted(set(spec) - KEYS)}")
        unit = dict(spec["unit"])
        if set(unit) - {"bits", "head", "fill"} or "bits" not in unit:
            raise ConfigError(f"{name}: \"idle\" \"unit\" takes bits, head and fill (needs bits), not {sorted(unit)}")
        self.runner, self.name, self.units, self.upstream = runner, name, units, None
        self.unit = filler(int(unit["bits"]), unit.get("head", "0x"), unit.get("fill", 0))
        self.warm, self.tail, self.frame = (int(spec.get(k, d)) for k, d in (("warm", 0), ("tail", 0), ("frame", 1)))
        if min(self.warm, self.tail) < 0 or self.frame < 1:
            raise ConfigError(f"{name}: \"idle\" warm and tail are 0 or more units, frame 1 or more")
        self.stream, self.meta, self.given, self.cut = None, None, 0, 0

    @property
    def ops(self):
        return (self.units.ops if self.units is not None else []) + self.runner.ops

    def __iter__(self):
        return iter(self.ops)

    def __repr__(self):
        return f"<IdleTxRunner {self.name}: {len(self.unit)}-bit filler, warm {self.warm}, tail {self.tail}, " \
               f"frame {self.frame} | {self.runner!r}>"

    def __getattr__(self, attr): # (the runner's messages, controls, state)
        if attr == "runner":
            raise AttributeError(attr)
        return getattr(self.runner, attr)

    def _units(self, n):
        return np.tile(self.unit, n)

    def _bits(self, data):
        x = np.asarray(data.data)
        if x.dtype == np.uint8 or isinstance(data.data, (bytes, bytearray)):
            return np.unpackbits(np.frombuffer(bytes(x) if x.dtype == np.uint8 else data.data, np.uint8)).astype(bool)
        return x.reshape(-1).astype(bool)

    def _send(self, bits, flush, fields):
        d = Data(bits, Fs=self.meta.Fs, sps=self.meta.sps, flush=flush,
                 **({"stream": self.stream} if self.stream is not None else {}))
        out = self.runner(d, **({"fields": fields} if fields is not None else {}))
        self.stream = d.stream
        return out

    def _start(self, data):
        if self.stream is not None:
            return
        m = data.meta
        self.meta = Meta(m.Fs, m.sps, m.cf, m.delay)
        self.given = 0
        warmed = self._send(self._units(self.warm), False, None) if self.warm else None
        self.cut = len(warmed) if warmed is not None else 0

    def _rebase(self, out):
        if out is not None and self.cut:
            out.meta.pos -= self.cut
        return out

    def __call__(self, data=None, fields=None, flush=False):
        """data: a block of whole units' bits or bytes (None: none); flush: the tail, and the stream ends"""
        if data is None and not flush:
            raise ValueError(f"{self.name}: give data, or flush=True")
        if data is not None and not isinstance(data, DataBlock):
            raise TypeError(f"{self.name}: data is a Data block (rp.Data(bytes, Fs=..., sps=1)), not {type(data).__name__}")
        if data is None and self.stream is None:
            return None
        flush = flush or bool(data is not None and data.flush)
        if self.units is not None: # The data made into units first (a section's transport packets)
            if data is None:
                data = Data(np.zeros(0, bool), Fs=self.meta.Fs, sps=self.meta.sps, flush=True, stream=self.upstream)
            self.upstream = data.stream
            data = self.units(data, **({"fields": fields} if fields is not None else {}))
            fields = None
            if flush:
                self.upstream = None
        self._start(data)
        bits = self._bits(data) if data is not None else np.zeros(0, bool)
        self.given += len(bits)
        if flush:
            if self.given % len(self.unit):
                raise ValueError(f"{self.name}: the data ends part way through a unit ({self.given} bits, units of "
                                 f"{len(self.unit)}): a continuous transmitter's data is whole units")
            units = self.warm + self.given//len(self.unit) + self.tail
            bits = np.concatenate((bits, self._units(self.tail + (-units) % self.frame)))
        out = self._rebase(self._send(bits, flush, fields))
        if flush:
            self.stream = None
        return out

    def idle(self, n):
        """n filler units (the transmitter with no data for a while)"""
        if self.stream is None:
            raise ValueError(f"{self.name}: idle units go on a stream that has started (send its first data first)")
        self.given += n*len(self.unit)
        return self._rebase(self._send(self._units(n), False, None))

    def flush(self):
        """The tail: the stream ends"""
        return self(None, flush=True)
