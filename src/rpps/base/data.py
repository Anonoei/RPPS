"""Data containers

Every block carries three tags (see rpps.base.types):
    CAT  the Category of the operation that made it last
    REP  its representation: SAMPLES, SYMBOLS, CHANNEL bits, DATA bits, PACKETS
    DT   its form (dtype): complex samples, LLRs, bits, bytes...

    Analog   samples and symbols
    Mod      symbols, and demodulated bits (LLRs or hard) on the way to the decoder
    Digital  bits and bytes
"""


import numpy as np

from .. import _strings
from ..errors import StreamError
from .meta import Meta, forward, timed
from .rpps import FLUSH
from .types import REP_OF, Category, Rep, dtype

_s = _strings.of(__name__)

class DataBlock:
    __slots__ = (
        "_data",
        "CAT", "REP", "DT", "ctx", "meta", "failed", "errors", "weights", "csi"
    )

    def __init__(self, data=None, cat=Category.UNK, dt=None, ctx=None, meta=None, rep=None):
        self._data: np.ndarray = data # type: ignore
        self.CAT = cat
        self.DT = dt
        self.REP = rep if rep is not None else REP_OF.get(dt) # Inferred from the form unless the maker says
        self.ctx = {} if ctx is None else ctx # State the coding/scrambling pipes carry between calls (see `derive`)
        self.meta: Meta = Meta() if meta is None else meta # Rates and the stream of the signal
        # Bool mask, True where a decoder could not decode the item (rpps.code.Coding sets it from its codewords' status):
        # it goes along with the items (a step that keeps their number keeps it), and a link header drops such frames
        self.failed = None
        # The decode that made this block, per codeword: bits (Reed-Solomon: symbols) corrected, -1 where it failed. None
        # unless a code with codewords decoded it (a marker: its word's bit errors per frame). Not carried to later blocks
        self.errors = None
        # How reliable each symbol is, for the soft demapper: float (n,), or (n, 2) for its I and Q apart; 0 erased; None:
        # all alike. The noise variance of a dimension of weight w is the block's over w (a channel's |H|^2 after zero
        # forcing). Whoever knows it sets it (a Stage with WEIGHTS); only operators that keep or move whole symbols carry it
        # on (rpps.base, Reliability weights)
        self.weights = None
        # The channel each item went through, as an estimator found it, for the multi-antenna detectors: complex
        # (n, receive channels, transmit ports); None: not known (rpps.base, Several channels)
        self.csi = None

    @property
    def flush(self):
        """Is this the end of the stream? Stages hold a partial block for the next data unless it is: then a
        partial last block is padded (encoding) or dropped (decoding), and the stages finish (a terminated conv code's tail)"""
        return bool(self.ctx.get(FLUSH, False))

    @flush.setter
    def flush(self, value):
        self.ctx[FLUSH] = bool(value)

    def derive(self, data, cat, dt, cls=None, ctx=None, meta=None, rep=None):
        """New data of this stream: the stages never modify their input. `ctx` is the stream state they updated.
        rep: the representation of the new data; by default the one its form usually has (REP_OF): bits are data bits,
        LLRs channel bits. A code transform says which side of the decoder its bits are on"""
        out = (cls or type(self))(data, cat, dt, dict(self.ctx) if ctx is None else ctx, self.meta if meta is None else meta, rep)
        if self.failed is not None and data is not None and len(data) == len(self):
            out.failed = self.failed # (the same items, in place: a descrambler, a check)
        return out

    # --- signal information ---
    Fs = forward("meta", "Fs", "Sample rate [Hz]")
    sps = forward("meta", "sps", "Samples per symbol")
    cf = forward("meta", "cf", "Center frequency [Hz]")
    Ts = forward("meta", "Ts", "Sample period [s]")
    delay = forward("meta", "delay", "Group delay of the stages so far [s]")
    stream = forward("meta", "stream", "The Stream the data belongs to (stage states, estimates)")

    @property
    def det(self):
        """What `rp.sync.Acquire` detected (baud, modulation, cfo...) for this block, None before"""
        return self.meta.det

    def state(self, stage):
        """The carried state of a stage in this stream (loop estimates, filter history...), None before it ran"""
        return self.meta.stream.states.get(stage)

    def apply(self, stage):
        """Run a DSP stage on this block: `data + stage`. The stage's state lives in the stream, the rates follow"""
        takes = stage.takes(True)
        if self._data is None or (takes is not None and self.REP not in takes):
            names = ", ".join(sorted(r.name for r in takes)) if takes else "nothing"
            raise StreamError(_s.processes_not(stage=stage, names=names, rep=self.REP, name=self.name, dt=self.DT))
        meta = self.meta.fork()
        meta.refresh()
        meta.flush = self.flush
        st = meta.state_of(stage)
        stream = meta.stream
        weighs = stage.WEIGHTS
        if weighs:
            meta.weights = self.weights # In: the block's; out: the output's, as the step leaves it
        knows = stage.CSI
        if knows:
            meta.csi = self.csi # (likewise)
        masks = stage.FAILED
        if masks:
            meta.failed = self.failed if self.failed is not None and len(self.failed) == len(self) else None
        out = timed(stream, stage, stage.step, self._data, st, meta)
        out = np.asarray(out)
        if out.dtype in (np.complex128, np.float64): # Samples are single precision throughout
            out = out.astype(np.complex64 if out.dtype.kind == "c" else np.float32)
        cat = stage.CATEGORY or Category.SIGNAL
        gap = 0 # Items a source lost before this block (a radio's overrun, a dropped block): carried into the outputs
        if self.meta.timed:
            seen = stream.in_pos.get(stage)
            if seen is not None and self.meta.pos > seen:
                gap = self.meta.pos - seen
            stream.in_pos[stage] = self.meta.pos + len(self)
        else: # (a block not counted by the stage before, as a runner cuts one: where the stage left off is not known from it)
            stream.in_pos.pop(stage, None)
        gives = stage.GIVES # the Rep of a stage that turns the representation (rp.wave.CPM)
        if gives is None and self.REP in (Rep.CHANNEL, Rep.DATA): # A stage on bits: same class, representation and form
            out_meta = meta.fork()
            start = stream.out_pos.get(stage)
            out_meta.pos = meta.pos if start is None else start + gap
            out_meta.timed = True
            if start is not None or len(out) or len(self):
                stream.out_pos[stage] = out_meta.pos + len(out)
            res = self.derive(out, cat, self.DT, ctx=dict(self.ctx), meta=out_meta, rep=self.REP)
            if masks: # (not derive's: as long as the input is not the same items)
                res.failed = meta.failed
            return res
        # One value per symbol is symbols: a stage that takes samples to one per symbol (timing recovery, an FFT) gives
        # them, and a stage on symbols keeps them. Real values (a discriminator's levels, an envelope) are symbols too once
        # there is one per symbol; their form stays REAL
        one_per_symbol = meta.op.sps == 1 or (meta.op.sps <= 1.0 and self.REP == Rep.SYMBOLS)
        if out.dtype.kind == "c":
            dt = dtype.SYMBOLS if one_per_symbol else dtype.SAMPLES
            rep = None
        else:
            dt = dtype.REAL
            rep = Rep.SYMBOLS if one_per_symbol else None
        out_meta = meta.fork()
        start = stream.out_pos.get(stage)
        placed = start is not None
        if start is None: # First block this stage sees in the stream: its outputs start where its input is, at the new rate
            start = int(round(meta.pos * meta.op.Fs / meta.state.Fs)) if meta.state.Fs else 0
        elif gap: # A gap at the input's rate, at the output's
            start += int(round(gap * meta.op.Fs / meta.state.Fs)) if meta.state.Fs else gap
        out_meta.pos = start # Then it counts its own outputs: independent of how the blocks were cut
        out_meta.timed = True
        if placed or len(out) or len(self): # (nothing in yet, a step before still searching for where the stream starts:
            stream.out_pos[stage] = start + len(out) # the first items say where this stage's outputs do)
        if gives in (Rep.CHANNEL, Rep.DATA): # Bits from samples or symbols: LLRs when real, else hard
            dt = dtype.LLR if out.dtype.kind == "f" else dtype.MAPPED_HARD
            return Mod(out, cat, dt, dict(self.ctx), out_meta, gives)
        res = Analog(out, cat, dt, dict(self.ctx), out_meta, gives or rep)
        if weighs and meta.weights is not None:
            if len(meta.weights) != len(out):
                raise StreamError(_s.gave_weights_for_items(stage=stage, len_meta_weights=len(meta.weights), len_out=len(out)))
            res.weights = meta.weights
        if knows and meta.csi is not None:
            if len(meta.csi) != len(out):
                raise StreamError(_s.gave_channel_estimates_for_items(stage=stage, len_meta_csi=len(meta.csi), len_out=len(out)))
            res.csi = meta.csi
        return res

    def __rshift__(self, sink):
        """data >> sink: write this block to a sink"""
        return sink.write(self)

    def __str__(self):
        return f"{self.name} ({self.REP}/{self.DT}) {len(self)}"

    def __len__(self):
        if self._data is None:
            return 0
        return len(self._data)

    @property
    def name(self):
        """Get class name"""
        return type(self).__name__

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, data):
        self._data = data

    def __enter__(self, *args, **kwargs):
        return self._data.__enter__(*args, **kwargs) # type: ignore

    def __exit__(self, *args, **kwargs):
        return self._data.__exit__(*args, **kwargs) # type: ignore

    def __array__(self, dtype=None, copy=None):
        """`np.asarray(block)` is `block.data`, not a copy (without this numpy reads it one item at a time)"""
        x = np.asarray([] if self._data is None else self._data, dtype=dtype)
        return x.copy() if copy else x

    def __iter__(self, *args, **kwargs):
        return self._data.__iter__(*args, **kwargs)

    def __getitem__(self, *args, **kwargs):
        return self._data.__getitem__(*args, **kwargs)

    def append(self, data):
        """Append to data"""
        self._data = np.append(self._data, data)

    def copy(self):
        """Create a copy of data (the stream state is copied too)"""
        out = type(self)(self._data, self.CAT, self.DT, dict(self.ctx), self.meta, self.REP)
        out.failed, out.errors, out.weights, out.csi = self.failed, self.errors, self.weights, self.csi
        return out

class Analog(DataBlock):
    """Analog data"""

class Mod(DataBlock):
    """(De)Modulation data

    Symbols (rep SYMBOLS), or demodulated bits (rep CHANNEL, or DATA from a soft-output decoder): either hard bits
    (MAPPED_HARD), or one LLR per bit (LLR). An LLR is log(P(bit=0)/P(bit=1)), so positive means 0 and the magnitude
    is the confidence.
    """
    def __init__(self, data=None, cat=Category.SYMBOL, dt=None, ctx=None, meta=None, rep=None):
        if dt is None:
            dt = dtype.LLR if np.asarray(data).dtype.kind == "f" else dtype.MAPPED_HARD
        super().__init__(data, cat, dt, ctx, meta, rep)

    def bits(self):
        """Hard decided bits, leaving this data as it is"""
        if self.REP not in (Rep.CHANNEL, Rep.DATA):
            raise ValueError(_s.cannot_get_bits_of_mod(rep=self.REP, dt=self.DT))
        return self._data < 0 if self.DT == dtype.LLR else self._data.astype(bool)

    @property
    def is_soft(self):
        """Does this carry LLRs (rather than hard bits)"""
        return self.DT == dtype.LLR

    def get_soft(self, hard_llr=None):
        """Per-bit LLRs. Hard bits give +-hard_llr if it's set, otherwise None"""
        if self.is_soft:
            return self._data
        if hard_llr is not None and self.DT == dtype.MAPPED_HARD:
            return hard_llr * (1.0 - 2.0*self._data.astype(np.float32))
        return None

    def to_analog(self):
        """Convert to Analog"""
        if self.REP == Rep.SYMBOLS:
            return Analog(self._data, self.CAT, self.DT, self.ctx, self.meta, self.REP)
        raise ValueError(_s.cannot_convert_mod_to_analog(rep=self.REP, dt=self.DT))

    def to_digital(self):
        """Convert to Digital"""
        if self.REP in (Rep.CHANNEL, Rep.DATA):
            self.as_hard()
            return Digital(self._data, self.CAT, dtype.BITS, self.ctx, self.meta, self.REP)
        raise ValueError(_s.cannot_convert_mod_to_digital(rep=self.REP, dt=self.DT))

    def as_hard(self):
        """Make hard decisions: bit 1 where the LLR is negative"""
        if self.DT == dtype.LLR:
            self._data = self._data < 0
            self.DT = dtype.MAPPED_HARD
        return self

    def as_bits(self):
        """Covert to Digital as bits"""
        return self.to_digital().as_bits()

    def as_bytes(self):
        """Convert to Digital as bytes"""
        return self.to_digital().as_bytes()

class Digital(DataBlock):
    """Digital data"""
    @property
    def bin(self):
        """Return binary representation"""
        if self.is_bit():
            return self._data.astype(int)
        raise ValueError(_s.cannot_be_shown_in_binary(rep=self.REP, dt=self.DT, data_dtype=self._data.dtype))

    @property
    def hex(self):
        """Return hexadecimal implementation"""
        if self.is_byte():
            return self._data.tobytes().hex()
        raise ValueError(_s.cannot_be_shown_in_hex(rep=self.REP, dt=self.DT, data_dtype=self._data.dtype))

    def is_bit(self, strict=True):
        """Check if data is bits"""
        idt = self.DT == dtype.BITS
        ndt = self._data.dtype == dtype.BITS.dtype
        if strict:
            return idt and ndt
        else:
            return idt or ndt
    def is_byte(self, strict=True):
        """Check if data is bytes"""
        idt = self.DT == dtype.BYTES
        ndt = self._data.dtype == dtype.BYTES.dtype
        if strict:
            return idt and ndt
        else:
            return idt or ndt

    def as_bits(self):
        """Return self as bits"""
        if not self.is_bit():
            self._data = self.get_bits() # type: ignore
            self.DT = dtype.BITS
        return self
    def as_bytes(self):
        """Return self as bytes"""
        if not self.is_byte():
            self._data = self.get_bytes() # type: ignore
            self.DT = dtype.BYTES
        return self


    def bits(self):
        """The data as bits, leaving this data as it is"""
        return self.get_bits()

    def get_bytes(self):
        """Return self.data as bytes"""
        if self.is_bit(False):
            return np.packbits(self._data)
        elif self.is_byte(False):
            return self._data
        else:
            raise ValueError(_s.cannot_get_bytes(rep=self.REP, dt=self.DT, data_dtype=self._data.dtype))

    def get_bits(self):
        """Return self.data as bits"""
        if self.is_bit(False):
            return self._data
        elif self.is_byte(False):
            return np.unpackbits(self._data)
        else:
            raise ValueError(_s.cannot_get_bits(rep=self.REP, dt=self.DT, data_dtype=self._data.dtype))

    @classmethod
    def from_bytes(cls, data, cat=Category.UNK, dt=dtype.BYTES, ctx=None, meta=None, rep=None):
        """Create Digital from bytes"""
        if isinstance(data, bytes):
            return cls(np.frombuffer(data, dtype=dtype.BYTES.dtype), cat, dt, ctx, meta, rep)
        elif isinstance(data, np.ndarray):
            if data.dtype == dtype.BYTES.dtype:
                return cls(data, cat, dt, ctx, meta, rep)
            raise TypeError(_s.cannot_convert_to(type_data=type(data), data_shape=data.shape, data_dtype=data.dtype, cls_name=cls.__name__))
        raise TypeError(_s.data_cannot_convert_to(type_data=type(data), cls_name=cls.__name__))

    @classmethod
    def from_bits(cls, data, cat=Category.UNK, dt=dtype.BITS, ctx=None, meta=None, rep=None):
        """Create Digital from bits"""
        if isinstance(data, np.ndarray):
            if data.dtype == dtype.BITS.dtype:
                return cls(data, cat, dt, ctx, meta, rep)
            raise TypeError(_s.cannot_convert_to(type_data=type(data), data_shape=data.shape, data_dtype=data.dtype, cls_name=cls.__name__))
        raise TypeError(_s.data_cannot_convert_to(type_data=type(data), cls_name=cls.__name__))

def Data(data, ctx=None, flush=False, Fs=None, sps=None, cf=None, stream=None, delay=0.0, t0=None) -> Digital | Analog:
    """Wrapper to get correct Data type, and set PP and DT

    bool -> bits, uint8/bytes/str -> bytes, complex64 -> samples, float -> real samples
    ctx: the state of earlier data (`out.ctx`) to continue a stream of bits in chunks
    flush: this ends the stream. Otherwise a partial last block is held for the next data; flushed, it is padded (encode) or dropped (decode)
    Fs, sps, cf: sample rate [Hz], samples per symbol and center frequency [Hz] of a signal
    stream: the stream of earlier signal blocks (`out.stream`), which keeps the state of the stages across blocks
    t0: time [s] of the stream's first item, if known (a radio's timestamp): `meta.time_of` then gives any item's time
    Each block gets its absolute position in the stream (`meta.pos`): the items its stream produced before it
    """
    d = None
    ctx = dict(ctx) if ctx else {}
    ctx[FLUSH] = bool(flush)
    meta = Meta(1.0 if Fs is None else Fs, 0.0 if sps is None else sps, 0.0 if cf is None else cf, delay, stream)
    if t0 is not None:
        meta.stream.t0 = float(t0)
    if isinstance(data, np.ndarray):
        if data.dtype == bool:
            d = Digital(data, dt=dtype.BITS, ctx=ctx, meta=meta)
        elif data.dtype == np.uint8:
            d = Digital(data, dt=dtype.BYTES, ctx=ctx, meta=meta)
        elif data.dtype == dtype.SAMPLES.dtype:
            d = Analog(data, dt=dtype.SYMBOLS if meta.state.sps == 1 else dtype.SAMPLES, ctx=ctx, meta=meta)
        elif data.dtype == np.complex128:
            d = Analog(data.astype(np.complex64), dt=dtype.SAMPLES, ctx=ctx, meta=meta)
        elif data.dtype.kind == "f":
            d = Analog(data, dt=dtype.REAL, ctx=ctx, meta=meta)
        else:
            raise TypeError(_s.cannot_convert(type_data=type(data), data_shape=data.shape, data_dtype=data.dtype))
    elif isinstance(data, str):
        d = Digital.from_bytes(data.encode("utf-8"), dt=dtype.BYTES, ctx=ctx, meta=meta)
    elif isinstance(data, bytes):
        d = Digital.from_bytes(data, dt=dtype.BYTES, ctx=ctx, meta=meta)

    if d is None:
        raise TypeError(_s.data_cannot_convert(type_data=type(data)))
    d.meta.pos = d.meta.stream.pos # The stream's source position: this block follows what it produced before
    d.meta.timed = True
    d.meta.stream.pos += len(d)
    return d # type: ignore

def expect(op, data, takes, encode):
    """Refuse `data` an operator does not take: `takes` is the set of representations it accepts (None: anything).
    Raised before any work, with what was expected"""
    if takes is None or not isinstance(data, DataBlock):
        return
    if data.REP not in takes:
        names = ", ".join(sorted(r.name for r in takes))
        raise StreamError(_s.s_not(op=op, encodes_if_encode='encodes' if encode else 'decodes', names=names, data_rep=data.REP, data_name=data.name, data_dt=data.DT))
