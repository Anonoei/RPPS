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

The unit is given one of four ways (`unit()` below): `"unit"` as above, `"payload": "0x..."` (the bytes as they are),
`"zeros": bits` or `"random": bits` (a payload of zeros or of fixed pseudo-random bits, for scrambled or whitened signals;
`"seed"` changes it). `"fields": {step id: {field: value}}` are the fields of the idle units (an idle frame with a header:
a null type, a sequence field); they go through the steps from `at` on as the data's do.

A profile that ends in branches gives one feed per branch that draws items, where its frames are those of a plan or counters:

    "idle": {"branches": {"tch": {"unit": {"bits": 210}, "fields": {"class1a": 0}}, "ccch": {"unit": {"bits": 184}}}}

(`fields`: the header fields its units carry, as an item the branch draws gives them: else a unit has those of the item before it)

with nothing to send, each frame's branches take their items from their packets, else from their feed; a branch that wants items
and has no feed is an error naming it. At the end the same filler plays out what the interleavers hold. The transmitter is
`BranchTxRunner` (rpps.profile.branch_tx).

A signal that sends nothing at all between its transmissions but its carrier says `"idle": {"carrier": true}`: it has no
input to feed, so the idle is output-side. Each call is a transmission (the chain's own, flushed), and `fill(n)` is `n`
chunks (`settings.continuous.CHUNK_S`) of the unmodulated carrier, at the level the chain sends (found once, from a probe
through a spare chain) and the phase it last ended on.

Every transmitter gives the same four calls: `fill(n, rate)` (n pacing units of filler), `pace(seconds, rate)` (how many units
last that long), `queue(...)` where packets wait for the next frame (a branch's) and `flush()` (the end).

`p.tx()` then gives an IdleTxRunner around the transform runner: data goes in whole units (a stream whose data is not
whole units at its end is refused), the output starts after the warm-up (its positions count from there), and a flush
adds the tail. Between calls nothing is added: a caller with no data for a while sends `tx.fill(n)`, n filler units.

A framing that sends flags (HDLC, byte stuffing: SLIP, KISS) has no units of one size (a stuffed frame is any number of bits) and
its filler is the framing's own flag, whose bits the definition gives. Say so with `"fill": "flag"`, `at` the frame step:

    "idle": {"fill": "flag", "at": "frame"}       {"link": "framing", "id": "frame", "name": "ax25", "lead": 45}

`p.tx(continuous=True)` gives a FlagTxRunner (`p.tx()` is what it was: a call a frame, the flags the framing puts around it): the
frame step sends its frames only, flag to flag. The runner puts the framing's start (the
training, the flags before a frame and `lead` more) before the first, `tx.fill(n)` puts n flags after what went before, at
whatever bit that was (a flag needs no byte boundary), and a flush the flags a transmission ends with. Everything after the
frame step (line coding, scrambling, shaping) runs over frames and fill as one stream. A call with `flush` ends the
transmission, so a one-shot transmission is what the framing's `encode` sends: start, frame, end. The framing's own line coding
(`nrzi` in the definition) can't be: its level would have to pass through the fill: use a `line` step, as ax25 does.
"""
import numpy as np

from ..base.data import Data, DataBlock
from ..base.meta import Meta
from ..errors import ConfigError

CARRIER_KEYS = {"carrier", "comment"}
KEYS = {"unit", "payload", "zeros", "random", "seed", "fields", "warm", "tail", "frame", "at", "comment"}
CONTENT = ("unit", "payload", "zeros", "random")
BRANCH_KEYS = {*CONTENT, "seed", "fields", "comment"}


def unit(spec, name):
    """The bits of one unit of filler a feed gives (module): exactly one of unit, payload, zeros, random"""
    from ..link.packets import filler
    given = [k for k in CONTENT if spec.get(k) is not None]
    if len(given) != 1:
        raise ConfigError(f"{name}: \"idle\" gives its filler as one of {list(CONTENT)}, not {given or 'none of them'}")
    k = given[0]
    if k == "unit":
        u = dict(spec["unit"])
        if set(u) - {"bits", "head", "fill"} or "bits" not in u:
            raise ConfigError(f"{name}: \"idle\" \"unit\" takes bits, head and fill (needs bits), not {sorted(u)}")
        return filler(int(u["bits"]), u.get("head", "0x"), u.get("fill", 0))
    if k == "payload":
        text = str(spec["payload"])
        if not text.lower().startswith("0x") or len(text) < 3:
            raise ConfigError(f"{name}: \"idle\" \"payload\" is hexadecimal (\"0x1FFF\"), not {text!r}")
        digits = text[2:]
        if len(digits) % 2:
            raise ConfigError(f"{name}: \"idle\" \"payload\" is whole bytes (an even number of hexadecimal digits), not {text!r}")
        return np.unpackbits(np.frombuffer(bytes.fromhex(digits), np.uint8)).astype(bool)
    n = int(spec[k])
    if n < 1:
        raise ConfigError(f"{name}: \"idle\" {k!r} is 1 or more bits, not {n}")
    if k == "zeros":
        return np.zeros(n, bool)
    return np.random.default_rng(int(spec.get("seed", 0))).integers(0, 2, n).astype(bool)


def branches(spec, name):
    """({branch: its unit's bits}, {branch: the header fields its units carry}) of a branch profile's feed (module). The fields are
    those of an item the branch draws as the receiver gives it out ({"payload", "fields"}): without them a unit has the fields
    of the item drawn before it"""
    spec = dict(spec)
    if set(spec) - {"branches", "comment"} or not isinstance(spec.get("branches"), dict) or not spec["branches"]:
        raise ConfigError(f"{name}: a branch profile's \"idle\" is {{\"branches\": {{branch: feed}}}}, one feed for each branch "
                          f"that draws items, not {sorted(spec)}")
    out, fields = {}, {}
    for b, feed in spec["branches"].items():
        if not isinstance(feed, dict) or set(feed) - BRANCH_KEYS:
            raise ConfigError(f"{name}: \"idle\" branch {b!r} takes {sorted(BRANCH_KEYS)}, not "
                              f"{sorted(set(feed) - BRANCH_KEYS) if isinstance(feed, dict) else feed!r}")
        out[b] = unit(feed, f"{name}: branch {b!r}")
        if feed.get("fields"):
            fields[b] = dict(feed["fields"])
    return out, fields


class IdleTxRunner:
    """A transform runner (rpps.profile.runner.Runner) with a continuous transmitter's idle fill (see the module)"""

    def __init__(self, runner, spec, name, units=None):
        """units: the runner of the steps that make the units of the data (`at`), else None"""
        spec = dict(spec)
        if set(spec) - KEYS:
            raise ConfigError(f"{name}: \"idle\" takes {sorted(KEYS)}, not {sorted(set(spec) - KEYS)}")
        self.runner, self.name, self.units, self.upstream = runner, name, units, None
        self.unit = unit(spec, name)
        self.fields = spec.get("fields")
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
        warmed = self._send(self._units(self.warm), False, self.fields) if self.warm else None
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

    def pace(self, seconds, rate):
        """How many units of filler last `seconds` at `rate` (the data's, bits a second), at least one"""
        return max(1, int(np.ceil(float(seconds)*rate/len(self.unit))))

    def queue(self, *args, **kw):
        raise ConfigError(f"{self.name}: packets go through the call (a unit stream's data is whole units): queue() is for a "
                          f"branch transmitter's frames")

    def fill(self, n, rate=None):
        """n filler units (the transmitter with no data for a while). The first call of a stream (rate: the data's rate at
        the transmitter's first step, a second) starts it, as its first data does: the warm-up first"""
        if self.stream is None:
            if rate is None:
                raise ValueError(f"{self.name}: idle units go on a stream that has started (send its first data first, or "
                                 f"give `rate`)")
            self._start(Data(np.zeros(0, bool), Fs=rate, sps=1))
        self.given += n*len(self.unit)
        return self._rebase(self._send(self._units(n), False, self.fields))

    def flush(self):
        """The tail: the stream ends"""
        return self(None, flush=True)


class FlagTxRunner(IdleTxRunner):
    """A transform runner with the filler of a framing that sends flags (see the module): the frames flag to flag, `idle(n)`
    flags between them, the framing's start and end where a transmission begins and ends"""

    def __init__(self, runner, spec, name, units, frame):
        """units: the runner of the steps from the frame step on (it makes the frames); frame: its Frame operator"""
        spec = dict(spec)
        if set(spec) - {"fill", "at", "comment"} or spec.get("fill") != "flag" or "at" not in spec:
            raise ConfigError(f"{name}: a flag \"idle\" is {{\"fill\": \"flag\", \"at\": the frame step}}, not {spec}")
        if getattr(frame.encoder, "nrzi", False):
            raise ConfigError(f"{name}: the frame definition does its own NRZI, which the filler can't go through: use a "
                              f"{{\"code\": \"line\", \"name\": \"nrzi\"}} step")
        self.runner, self.name, self.units, self.upstream, self.frame = runner, name, units, None, frame
        frame.bare = True
        self.unit = frame.fill(1)
        self.stream, self.meta, self.given, self.cut = None, None, 0, 0
        self.fields = None
        self.strict = False # (a continuous transmitter sends only what its receiver would read: the Encoder says)

    def __repr__(self):
        return f"<FlagTxRunner {self.name}: {len(self.unit)}-bit flags | {self.runner!r}>"

    def _meta(self, data, rate):
        if self.meta is None or data is not None:
            m = data.meta if data is not None else Data(np.zeros(0, bool), Fs=rate, sps=1).meta
            self.meta = Meta(m.Fs, m.sps, m.cf, m.delay)

    def __call__(self, data=None, fields=None, flush=False):
        """data: a block of a frame's bits or bytes (None: none); flush: the transmission ends (its end flags, then the stream)"""
        if data is None and not flush:
            raise ValueError(f"{self.name}: give data, or flush=True")
        if data is not None and not isinstance(data, DataBlock):
            raise TypeError(f"{self.name}: data is a Data block (rp.Data(bytes, Fs=..., sps=1)), not {type(data).__name__}")
        if data is None and self.stream is None:
            return None
        flush = flush or bool(data is not None and data.flush)
        if self.strict and data is not None and (n := len(self._bits(data))): # (what the receiver would not read is not sent: before any state moves)
            if why := self.frame.too_short(n//8):
                raise ValueError(f"{self.name}: {why}")
        if self.units is not None:
            if data is None:
                data = Data(np.zeros(0, bool), Fs=self.meta.Fs, sps=self.meta.sps, flush=True, stream=self.upstream)
            self.upstream = data.stream
            self._meta(data, None)
            data = self.units(data, **({"fields": fields} if fields is not None else {}))
            fields = None
            if flush:
                self.upstream = None
        parts = []
        if self.stream is None:
            self._meta(data, None)
            parts.append(self.frame.start_bits())
        if data is not None:
            parts.append(self._bits(data))
        if flush:
            parts.append(self.frame.end_bits())
        bits = np.concatenate(parts) if parts else np.zeros(0, bool)
        self.given += len(bits)
        out = self._send(bits, flush, fields)
        if flush:
            self.stream = None
        return out

    def fill(self, n, rate=None):
        """n flags (the transmitter with no frame for a while); the first call of a transmission starts it (rate: the data's
        rate at the transmitter's first step, bits a second)"""
        parts = []
        if self.stream is None:
            if rate is None:
                raise ValueError(f"{self.name}: the first idle flags of a transmission need `rate`")
            self._meta(None, rate)
            parts.append(self.frame.start_bits())
        parts.append(self.frame.fill(n))
        bits = np.concatenate(parts)
        self.given += len(bits)
        return self._send(bits, False, None)


class CarrierTxRunner:
    """A transform runner whose idle is the bare carrier (see the module): a call is one transmission, `fill(n)` the carrier
    between them"""

    def __init__(self, runner, make, spec, name):
        """make: builds another runner of the same chain (probed once, for the sample rate and level it sends)"""
        spec = dict(spec)
        if set(spec) - CARRIER_KEYS or spec.get("carrier") is not True:
            raise ConfigError(f"{name}: a carrier \"idle\" is {{\"carrier\": true}}, not {spec}")
        self.runner, self.make, self.name = runner, make, name
        self.level, self.Fs, self.phase, self.rate = None, None, 0.0, None

    def __repr__(self):
        return f"<CarrierTxRunner {self.name} | {self.runner!r}>"

    def __getattr__(self, attr): # (the runner's messages, controls, state)
        if attr == "runner":
            raise AttributeError(attr)
        return getattr(self.runner, attr)

    def _probe(self, rate):
        """The sample rate and level the chain sends data at (from a spare runner, once per data rate)"""
        from . import settings
        if self.rate == rate and self.Fs is not None:
            return
        bits = np.random.default_rng(0).integers(0, 2, settings.continuous.PROBE_BITS).astype(bool)
        try:
            out = self.make()(Data(bits, Fs=rate, sps=1, flush=True))
        except (ValueError, ConfigError) as e:
            raise ConfigError(f"{self.name}: the carrier idle's level is found by sending {settings.continuous.PROBE_BITS} bits "
                              f"through the chain, which refused them: {e}") from e
        x = np.asarray(out.data)
        self.rate, self.Fs, self.level = rate, float(out.Fs), float(np.sqrt(np.mean(np.abs(x)**2)))

    def pace(self, seconds, rate):
        from . import settings
        return max(1, int(np.ceil(float(seconds)/settings.continuous.CHUNK_S)))

    def queue(self, *args, **kw):
        raise ConfigError(f"{self.name}: packets go through the call: queue() is for a branch transmitter's frames")

    def __call__(self, data=None, fields=None, flush=False):
        """data: a transmission's bits (one call, one transmission: it ends with the call)"""
        if data is None:
            return None
        if not isinstance(data, DataBlock):
            raise TypeError(f"{self.name}: data is a Data block (rp.Data(bytes, Fs=..., sps=1)), not {type(data).__name__}")
        self._probe(float(data.Fs))
        out = self.runner(Data(np.asarray(data.data), Fs=data.Fs, sps=data.sps, flush=True),
                          **({"fields": fields} if fields is not None else {}))
        if out is not None and len(out.data):
            self.phase = float(np.angle(np.asarray(out.data)[-1]))
        return out

    def fill(self, n, rate=None):
        """n chunks of the carrier (the first call needs `rate`, the data's, bits a second)"""
        from . import settings
        if rate is None and self.rate is None:
            raise ValueError(f"{self.name}: the first idle carrier of a transmission needs `rate`")
        self._probe(float(rate if rate is not None else self.rate))
        count = int(round(n*settings.continuous.CHUNK_S*self.Fs))
        return Data((self.level*np.exp(1j*self.phase)*np.ones(count)).astype(np.complex64), Fs=self.Fs, sps=1)

    def flush(self):
        return None
