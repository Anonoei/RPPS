"""RPPS parent classes"""
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from .. import _strings
from ..errors import StreamError
from .meta import timed

_s = _strings.of(__name__)

def _stream_of(data):
    """The Stream a block belongs to (its time goes there), None for what is not a block"""
    meta = getattr(data, "meta", None)
    return getattr(meta, "stream", None)


def frame_pieces(n, starts):
    """(first, end, whether a frame starts at its first) of a block of `n` items cut at `starts` (item offsets under n):
    what an operator's `decode_frames` reads one after another"""
    at = set(starts)
    cuts = sorted(at | {0, n})
    return [(a, b, a in at) for a, b in zip(cuts[:-1], cuts[1:])]

def align(ctx, key, x, block, pad, log=None):
    """Whole blocks of x for a stage that works on `block` items at a time

    ctx: the stream state (a dict this call updates) holding the leftover of the previous call under `key`.
    A leftover waits for the next call. Only when the stream is flushed is it zero padded up to a whole block
    (pad: encoding) or dropped (decoding, where padding would invent data).
    """
    x = np.asarray(x)
    prev = ctx.pop(key, None)
    if prev is not None and len(prev):
        x = np.concatenate((prev, x))
    n = len(x)//block*block
    rest = x[n:]
    if len(rest):
        if not ctx.get(FLUSH):
            ctx[key] = rest
        elif pad:
            x = np.concatenate((x[:n], rest, np.zeros((block - len(rest), *x.shape[1:]), dtype=x.dtype)))
            n = len(x)
        else:
            ctx.setdefault(DROPPED, []).append(len(rest)) # (a parallel region's worker reports it: a frame cut short)
            if log is not None:
                log.warn(f"Dropped {len(rest)} trailing items short of a block of {block}")
    return x[:n]

def align_csi(ctx, key, data, block, pad, log=None):
    """`align` of a block of one or several channels with its channel estimates (Data.csi): (x, csi). A leftover waits
    with its estimates; padding items have an estimate of 0 (nothing known)"""
    if data.csi is None and len(data):
        raise StreamError(_s.needs_the_channel_of_each_item(v_key=key[0]))
    held = ctx.pop((*key, "csi"), None)
    csi = data.csi if held is None else held if data.csi is None else np.concatenate((held, data.csi))
    x = align(ctx, key, np.asarray(data.data), block, pad, log)
    if csi is None:
        return x, None
    rest = ctx.get(key)
    if rest is not None and len(rest):
        ctx[(*key, "csi")] = csi[len(x):]
    if len(x) > len(csi): # Padding
        csi = np.concatenate((csi, np.zeros((len(x) - len(csi), *csi.shape[1:]), csi.dtype)))
    return x, csi[:len(x)]

def align_weighted(ctx, key, data, block, pad, log=None):
    """`align` of a block's symbols with their reliability weights (Data.weights): (symbols, weights or None). A leftover
    waits with its weights; symbols that came without any, and padding, weigh 1"""
    held = ctx.get(key)
    n_held = 0 if held is None else len(held)
    wheld = ctx.pop((*key, "weights"), None)
    w = join_weights([(wheld, n_held), (data.weights, len(data))])
    x = align(ctx, key, np.asarray(data.data), block, pad, log)
    if w is None:
        return x, None
    rest = ctx.get(key)
    if rest is not None and len(rest):
        ctx[(*key, "weights")] = w[len(x):]
    if len(x) > len(w): # Padding
        w = join_weights([(w, len(w)), (None, len(x) - len(w))])
    return x, w[:len(x)]

STREAM, FRAME = "stream", "frame"
# Scope of an operator's state (rpps.parallel). STREAM: it carries state from one frame to the next (trackers,
# frame sync, convolutional decoders), so frames can't be processed apart. FRAME: it holds nothing across a frame start, so
# a frame is a pure function of its data and the parameters controls gave it. Default STREAM (safe).

DROPPED = "dropped" # ctx entry: items a flushed decoder had to drop, as [count, ...]
FLUSH = "flush" # ctx entry: this is the end of the stream, so nothing is held back (set by Data)
def failed_of(data):
    """The data's `failed` mask (True where a decoder before could not decode it), or None: nothing known to have failed"""
    m = getattr(data, "failed", None)
    return m if m is not None and len(m) == len(data) else None


def join_weights(parts):
    """The reliability weights (Data.weights) of blocks put together: parts is [(weights or None, items)]. None when no
    part has any; a part without counts 1; one weight a symbol widens to one per column where another has them (I and Q
    apart, or a block's channels)"""
    if all(w is None for w, _ in parts):
        return None
    wide = max((np.shape(w)[1] for w, _ in parts if w is not None and np.ndim(w) == 2), default=0)
    out = []
    for w, n in parts:
        w = np.ones(n, dtype=np.float32) if w is None else np.asarray(w, dtype=np.float32)
        out.append(np.repeat(w[:, None], wide, axis=1) if wide and w.ndim == 1 else w)
    return np.concatenate(out)

class Pipe:
    """Parent class for RPPS implementations

    A pipe works on data with the operators: `data * pipe` encodes, `data / pipe` decodes (and `data + pipe` for
    stages that process a signal). Two pipes multiplied/added together give a `Pipeline`, a reusable chain:

        link = scr * ecc * mod          # scrambler, then code, then modulation
        syms = bits * link              # same as bits * scr * ecc * mod
        bits = syms / link              # the decoders, run backwards
    """
    __array_ufunc__ = None # numpy defers to the operators here instead of broadcasting over the object
    CATEGORY = None # The rpps.base.types.Category of what it does (stages without one count as SIGNAL)
    SCOPE = STREAM  # STREAM or FRAME: where its state lives (see above)
    STREAM_FLAGS = () # Attributes that say a stream (or frame) is starting: a runner's reset() puts them back as built
    SCOPE_NEEDS = () # FRAME only while a control drives these parameters (a scrambler restarts at a frame start by `length`)

    # --- What runners, profiles and the parallel runner ask of an operator: override what applies ---
    CONTROLS = {}        # {parameter of `control`: "live" | "restart"} a profile's headers may set
    EMITS = False        # Its frames are messages (rpps.profile.message)
    check_name = None    # The check behind a message's crc_ok (Message.check)
    DECODE_GIVES = None  # The representation decoding gives, when its category doesn't tell (rpps.profile "class" steps)
    BATCH = None         # How frames share a call: "moves", "anywhere" or "rows" (rpps.profile.batch), None: one at a time
    # Optional, with no default, as having them is the point: batch_key and decode_words (many words a call), kernel
    # (rpps.base.kernel, the parallel region)
    # decode_frames(data, starts): `decode` of a block in which frames start at the item offsets `starts`, giving what
    # control(frame=...) and `decode` of each piece between them would, joined, in one call; None: not as it is set up
    # (rpps.profile.runner: a frame start costs it much more than the operator)

    def rows_form(self, i, rows, gpu=None):
        """This operator over `rows` streams of `i` (rpps.base.rows), a stage applied and any other decoded. On the host
        (gpu None) a row at a time, unless it works on them together. gpu: the form on that backend, None where it has
        none"""
        if gpu is not None:
            return None
        from .rows import looped
        return looped(self, i, rows)

    if TYPE_CHECKING: # (an operator names the parameters it takes, each its own)
        control: Callable[..., Any]
    else:
        def control(self, **params):
            """Set parameters of CONTROLS from this point of the stream on; an operator without any ignores it"""

    @property
    def controllable(self):
        """Whether `control` does anything"""
        return type(self).control is not Pipe.control

    def mark_frame(self):
        """A frame starts here, for an operator that cares"""
        if "frame" in self.CONTROLS:
            self.control(frame=True)

    def pos_rate(self, decode) -> Any:
        """Output items per input item, decoding (or processing) or encoding; None: it can't say before it runs"""
        return None

    def params_snapshot(self):
        """The operator's attributes, for `params_restore` after a re-run. Shallow: `control` and processing must rebind a
        container they change, or the class override this and `params_restore`"""
        d = dict(getattr(self, "__dict__", {}))
        for cls in type(self).__mro__:
            for k in getattr(cls, "__slots__", ()):
                if k not in ("__dict__", "__weakref__") and hasattr(self, k):
                    d.setdefault(k, getattr(self, k))
        return d

    def stream_flags(self):
        """The part of a `params_snapshot` that says a stream is starting (STREAM_FLAGS), for a runner's reset()"""
        return {k: getattr(self, k) for k in self.STREAM_FLAGS if hasattr(self, k)}

    def params_restore(self, saved):
        """Put back what `params_snapshot` or `stream_flags` gave"""
        for k, v in saved.items():
            setattr(self, k, v)

    def takes(self, encode) -> Any:
        """The representations (rpps.base.types.Rep) this accepts to encode (True) or decode (False); None: not checked"""
        return None

    def __str__(self) -> str:
        return "Pipe"
    def encode(self, data, /) -> Any:
        """Encode data"""
        return NotImplemented
    def decode(self, data, /) -> Any:
        """Decode data"""
        return NotImplemented
    def __rmul__(self, data):
        """data * pipe: encode, after checking the pipe takes what data is"""
        from .data import expect
        expect(self, data, self.takes(True), True)
        return timed(_stream_of(data), self, self.encode, data)
    def __rtruediv__(self, data):
        """data / pipe: decode, after checking the pipe takes what data is"""
        from .data import expect
        expect(self, data, self.takes(False), False)
        return timed(_stream_of(data), self, self.decode, data)

    def __mul__(self, other):
        if isinstance(other, Pipe):
            return Pipeline(self, other)
        return NotImplemented
    def __add__(self, other):
        if isinstance(other, Pipe):
            return Pipeline(self, other)
        return NotImplemented


class Pipeline(Pipe):
    """Pipes (and stages) applied in order. Build one by combining pipes: `a * b * c` or `a + b + c`

    data * pipeline: every item encodes in order. data / pipeline: every item decodes, last item first.
    data + pipeline: every item processes in order (stages). Pipelines nest and flatten. A stage that splits the data
    (`rp.sync.Burst`) makes the rest run on every piece, and the pipeline gives the list of what they made.
    """
    __slots__ = ("items",)
    def __init__(self, *items):
        flat = []
        for it in items:
            flat += it.items if isinstance(it, Pipeline) else [it]
        self.items = tuple(flat)

    def __str__(self):
        return " | ".join(str(it) for it in self.items)

    def __repr__(self):
        return f"<Pipeline {self}>"

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        return iter(self.items)

    def __getitem__(self, i):
        return Pipeline(*self.items[i]) if isinstance(i, slice) else self.items[i]

    def encode(self, data):
        for it in self.items:
            data = data * it
        return data

    def decode(self, data):
        for it in reversed(self.items):
            data = data / it
        return data

    def __rmul__(self, data):
        return self.encode(data)
    def __rtruediv__(self, data):
        return self.decode(data)

    def __radd__(self, data):
        from .data import DataBlock
        if not isinstance(data, DataBlock):
            return NotImplemented
        out, split = [data], False
        for it in self.items:
            nxt = []
            for d in out:
                r = d + it
                if isinstance(r, list):
                    nxt += r
                    split = True
                else:
                    nxt.append(r)
            out = nxt
        return out if split else out[0]


class Stage(Pipe):
    """A DSP stage operating on a continuous stream of blocks: `block + stage`

    Settings (constructor args) live on the stage. Anything that must carry from one block to the
    next lives in a state object returned by `new_state`, kept in the stream the block belongs to, so the stage
    itself stays reusable. Stages never see Meta being created or reset: the data carries it.

    A stage must accept any block length (including 0), and neither drop nor repeat samples across blocks.
    """
    GIVES = None # The representation (Rep) of the output, for a stage whose output's values and rates do not tell it:
    # one that turns bits to samples (rp.wave.CPM) or samples to LLRs (rp.wave.CPMDemod)
    CSI = False # A stage that estimates or uses the channel: `meta.csi` in and out, as the weights (Data.csi)
    WEIGHTS = False # A stage that knows or keeps its symbols' reliability: `step` finds the input's in `meta.weights`
    # (None: all alike) and leaves the output's there, one per item (Data.weights)
    FAILED = False # A stage that holds back or drops bits a decoder gave: `step` finds the input's mask in `meta.failed`
    # (None: nothing failed) and leaves the output's there, one per item (Data.failed)

    def new_state(self, meta, /) -> Any:
        """Create this stage's carried state"""
        return None

    def step(self, samples, st, meta, /) -> Any:
        """Process a block, returning the output. Set meta.op (the output rates) and add to meta.delay as needed"""
        raise NotImplementedError()

    def takes(self, encode=True):
        """Representations this stage processes (rpps.base.types.Rep): samples and symbols"""
        from .types import Rep
        return {Rep.SAMPLES, Rep.SYMBOLS}

    def __radd__(self, data):
        from .data import DataBlock
        if not isinstance(data, DataBlock):
            return NotImplemented
        return data.apply(self)

class BitStage(Stage):
    """A stage on a stream of bits: channel bits or data bits, as LLRs or hard bits (sync on bits: alignment, polarity)

    `step` gets a numpy array: float LLRs (positive means 0) or bools, and gives the same form back. The output keeps the
    input's representation and form; state carries across blocks as for any stage, so any block length works.
    """
    def takes(self, encode=True):
        from .types import Rep
        return {Rep.CHANNEL, Rep.DATA}

def tag_stages(package, category):
    """Give every Stage class defined in `package` (a module or package name, submodules included) the Category `category`,
    unless the class sets its own. In this architecture the package is the category (rpps.base)"""
    import importlib
    import pkgutil
    import sys
    root = importlib.import_module(package)
    names = [package]
    if hasattr(root, "__path__"):
        names += [m.name for m in pkgutil.walk_packages(root.__path__, package + ".")]
    for name in names:
        mod = sys.modules.get(name) or importlib.import_module(name)
        for obj in vars(mod).values():
            if isinstance(obj, type) and issubclass(obj, Stage) and obj.__module__ == name and "CATEGORY" not in vars(obj):
                obj.CATEGORY = category

class Tee(Pipe):
    """The same blocks through several branches: `data + Tee(name=stage_or_pipeline, ...)` gives {name: data out}

        out = mpx + rp.Tee(mono=audio, stereo=pilot + audio)     # one `audio` pipeline serves both
        left, right = out["mono"].data + out["stereo"].data, ...

    Each branch runs in a stream of its own (kept in the stream's state under the tee), so a stage can sit in several
    branches, each with its state, and every branch is as independent of the block cut as a chain is. A branch's
    estimates and states are on its output (`out["stereo"].state(pilot)`, `out["stereo"].stream.est`). A tee ends a
    chain: what follows takes one branch's output."""
    def __init__(self, **branches):
        if not branches:
            raise ValueError(_s.a_tee_needs_at_least_one())
        self.branches = branches

    def __str__(self):
        return "Tee(" + ", ".join(f"{k}={v}" for k, v in self.branches.items()) + ")"

    def __radd__(self, data):
        from .data import DataBlock
        from .meta import Stream
        if not isinstance(data, DataBlock):
            return NotImplemented
        parent = data.meta.stream
        subs = parent.states.get(self)
        if subs is None: # The branches' streams, made when the tee first runs in this stream
            subs = parent.states[self] = {k: Stream(parent.src_Fs) for k in self.branches}
            for s in subs.values():
                s.t0 = parent.t0
        out = {}
        for name, branch in self.branches.items():
            meta = data.meta.fork()
            meta.state = data.meta.state.copy() # (the block as it is, not as a stage left it)
            meta.op = data.meta.state.copy()
            meta.stream, meta.gen, meta.flush = subs[name], subs[name].gen, data.meta.flush
            out[name] = type(data)(data.data, data.CAT, data.DT, dict(data.ctx), meta, data.REP) + branch
        return out

class PerChannel(Pipe):
    """Single-channel operators on a block of several channels (n, C): channel c goes through the operator on its own, with
    its own state, and the outputs are the columns of the result (rpps.base, Several channels)

        grid = rx + rp.PerChannel(rp.wave.OFDMRx(64, 16))                         # one operator, every receive antenna
        grids = layers * rp.PerChannel(rp.symbol.Carriers(m0), rp.symbol.Carriers(m1))     # one per transmit port

    ops: one operator for every channel, or one per channel. Used as its operators are: `+` (stages), `*` and `/` (pipes).
    Every channel gives the same number of items. A channel's state is in a stream of its own (`streams(data)`: its
    estimates), its reliability weights go with it. Operators that estimate (sync) estimate each channel apart: a common
    carrier or timing offset is not shared between them."""
    def __init__(self, *ops):
        if not ops:
            raise ValueError(_s.perchannel_needs_an_operator())
        self.ops = ops
        self.CATEGORY = ops[0].CATEGORY

    def __str__(self):
        return f"PerChannel({', '.join(str(o) for o in self.ops)})"

    def takes(self, encode):
        return self.ops[0].takes(encode)

    def pos_rate(self, decode):
        return self.ops[0].pos_rate(decode)

    def streams(self, data):
        """The channels' streams in data's stream, None before it ran there"""
        return data.meta.stream.states.get((self, "streams"))

    def __radd__(self, data):
        return self._each(data, lambda d, op: d + op)

    def encode(self, data):
        return self._each(data, lambda d, op: d * op)

    def decode(self, data):
        return self._each(data, lambda d, op: d / op)

    def _each(self, data, apply):
        from .data import DataBlock
        from .meta import Stream
        if not isinstance(data, DataBlock):
            return NotImplemented
        x = np.asarray(data.data)
        if x.ndim != 2 or (len(self.ops) > 1 and x.shape[1] != len(self.ops)):
            want = "C" if len(self.ops) == 1 else len(self.ops)
            raise StreamError(_s.takes_a_block_of_n_items(value=self, want=want, x_shape=x.shape))
        C = x.shape[1]
        parent = data.meta.stream
        subs = parent.states.get((self, "streams"))
        if subs is None:
            subs = parent.states[(self, "streams")] = [Stream(parent.src_Fs) for _ in range(C)]
            for s in subs:
                s.t0 = parent.t0
        if len(subs) != C:
            raise StreamError(_s.channels_after_in_the_same_stream(value=self, c=C, len_subs=len(subs)))
        saved = data.ctx.get((self, "channels")) or [{} for _ in range(C)]
        outs = []
        for c in range(C):
            meta = data.meta.fork()
            meta.state, meta.op = data.meta.state.copy(), data.meta.state.copy()
            meta.stream, meta.gen, meta.timed, meta.flush = subs[c], subs[c].gen, data.meta.timed, data.meta.flush
            ctx = dict(saved[c])
            ctx[FLUSH] = data.ctx.get(FLUSH, False)
            d = type(data)(x[:, c], data.CAT, data.DT, ctx, meta, data.REP)
            w = data.weights
            d.weights = None if w is None else w[:, c] if np.ndim(w) == 2 else w
            outs.append(apply(d, self.ops[c % len(self.ops)]))
        if any(isinstance(o, list) or len(o) != len(outs[0]) for o in outs):
            raise StreamError(_s.the_channels_gave_different_numbers_of(value=self))
        first = outs[0]
        ctx = dict(data.ctx)
        ctx[(self, "channels")] = [o.ctx for o in outs]
        meta = first.meta.fork()
        meta.stream, meta.gen, meta.pos, meta.timed = parent, parent.gen, first.meta.pos, True
        out = type(first)(np.stack([o.data for o in outs], axis=1), first.CAT, first.DT, ctx, meta, first.REP)
        if any(o.weights is not None for o in outs):
            out.weights = np.stack([join_weights([(o.weights, len(o))]) if o.weights is not None
                                    else np.ones(len(o), np.float32) for o in outs], axis=1)
        return out
