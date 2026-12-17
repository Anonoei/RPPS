"""Coding parent classes"""
import contextlib
import copy
import json
import threading
import time
import weakref
from abc import abstractmethod
from collections import OrderedDict
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import _cache, _config, _memory, _strings, events
from ..base import Digital, Mod, dtype
from ..base.control import cut_short
from ..base.device import BITS, SOFT, DeviceIn, bits_of, gpu_only, streamed
from ..base.rpps import FLUSH, FRAME, STREAM, align, failed_of
from ..base.types import Category, Rep
from ..errors import ConfigError
from ..logger import Logger
from . import base, settings
from . import types as types

_s = _strings.of(__name__)


_KEEP = object() # control(): the definition left as it is

FEC = ("block", "conv", "words") # What a profile's `code fec` step names

def fec_folder(name):
    """Which of config/fec's folders (`FEC`) holds the code `name`. Found, it is kept for the config as selected: looking
    in the other two folders is a rescan of the whole tree each (a miss), and a profile asks at each code step it builds.
    Not found (a code added later is looked for again) is not kept"""
    return _fec_folder(name, _config.state())

@_cache.cached("SMALL")
def _fec_folder(name, state):
    have = [f for f in FEC if _config.find("fec", f"{f}/{name}") is not None]
    if len(have) > 1:
        raise ConfigError(_s.code_fec_is_in_give_one(name=name, and_join_fec=' and '.join(('fec/' + f for f in have))))
    if not have:
        found = _config.ls("fec")
        names = sorted({n for f in FEC for n in found.get(f, ())})
        raise FileNotFoundError(_s.code_fec_no_code_in_config(name=name, join_fec=', '.join(FEC), config_hint_fec=_config.hint('fec', name, names)))
    return have[0]

class Decision(Enum):
    """Coding decision type: does the decoder get hard bits or LLRs"""
    HARD = 0
    SOFT = 1

class Coding(base.rpps.Pipe):
    """Coding parent class"""
    __slots__ = ("log", "encoder", "decoder")
    name = "Coding"
    _decision = None
    CATEGORY = Category.CODE
    # A channel code takes data bits to channel bits. A code transform is often several steps (Viterbi, deinterleave,
    # Reed-Solomon, descramble), so each step takes either side's bits; a link step then refuses channel bits
    ENCODE_TAKES, DECODE_TAKES = {Rep.DATA, Rep.CHANNEL}, {Rep.CHANNEL, Rep.DATA}
    ENCODE_GIVES, DECODE_GIVES = Rep.CHANNEL, Rep.DATA

    def takes(self, encode):
        return self.ENCODE_TAKES if encode else self.DECODE_TAKES
    def __init__(self, e_impl, d_impl):
        self.log = Logger().Child("Coding", _config.LOG_CODING).Child(type(self).__name__, _config.LOG_CODING)
        self.encoder = e_impl
        self.decoder = d_impl

    def __str__(self) -> str:
        if self.encoder is None:
            return f"{self.name}:none"
        return f"{self.name}:{self.decision.name}:{type(self.encoder).__name__}_{self.e_num}/{self.e_den}:{type(self.decoder).__name__}_{self.d_num}/{self.d_den}"

    @property
    def decision(self):
        """SOFT when the decoder can use LLRs (the default for those that can), HARD otherwise. Assign to override"""
        if self._decision is not None:
            return self._decision
        return Decision.SOFT if getattr(self.decoder, "soft", False) else Decision.HARD

    @decision.setter
    def decision(self, value):
        self._decision = value

    def encode(self, data):
        """Encode data using specified coding"""
        return self._run(data, True)

    def decode(self, data):
        """Decode data using specified coding

        A soft decoder takes the LLRs a demodulator produced; anything else (or data that isn't soft) gets hard bits.
        """
        return self._run(data, False)

    def _block(self, enc):
        """Items taken at a time on the way in: message bits to encode, or received bits to decode"""
        coder = self.encoder if enc else self.decoder
        # (a decoder that does not take its `den` coded bits as `den` items says how many: a code on amplitudes)
        return (coder.num if enc else getattr(coder, "taken", coder.den))*getattr(coder, "unit", 1)

    # ---- header-driven control (rpps.profile.control): which definition this is, changed at a frame boundary

    CONTROLS = {"name": "live", "frame": "live"} # Block codes and block interleavers; a code with memory restarts
    folder = None # The definition kind it was loaded from ("block", "interleave"): what `control(name=...)` loads

    def control(self, name=_KEEP, frame=None):
        """Become another definition of the same kind (`name`: "ldpc/dvbs2_64800_3_5"), or nothing at all (None: the
        bits pass as they are, an interleaver a modulation does not use). Applied between codewords, it keeps nothing
        of the old code; a profile applies it where a header says the new code starts.
        frame (transmit): a frame of this many bits starts here; where it ends, its last codeword is completed with the
        definition's `fill` (zeros without one) and sent, not held for the next frame"""
        if name is not _KEEP:
            if name is None:
                self.encoder = self.decoder = None
            else:
                folder = self.folder or type(self).__name__.lower()
                if folder == "fec": # (a profile's `code fec` step whose code a header names)
                    folder = fec_folder(name)
                new = cached(f"{folder}/{name}", **self.load_args)
                self.encoder, self.decoder = new.encoder, new.decoder
            self.name = name or "none"
        if frame is not None:
            self._frame_bits = int(frame)
        self._restart = True # A frame starts here: a codeword never spans two

    _restart = False
    _frame_bits = None # (a frame's length a control gave, until the frame starts: then the stream's)
    load_args = {} # The arguments its definitions are loaded with (a profile step's "args")

    def batch_key(self, n):
        """For decoding inputs of `n` soft bits, each a word of its own, many at once (`decode_words`): the operators with
        the same key may share a call. None: this one takes them one at a time"""
        coder = self.decoder
        key = getattr(coder, "batch_key", None)
        if key is None or self.decision != Decision.SOFT or n % self._block(False):
            return None
        key = key(n)
        return None if key is None else (key, n)

    def decode_words(self, words):
        """Soft words (W, n) -> (W, m), as decoding each alone gives them (see `batch_key`)"""
        y = np.asarray(self.decoder.decode_batch(words, True))
        return y.astype(dtype.LLR.dtype) if y.dtype.kind == "f" else y

    def mark_frame(self):
        """A frame starts here: a codeword never spans two"""
        self._restart = True

    def fresh_copy(self):
        """An operator of its own sharing this one's codes, with no frame start pending"""
        op = copy.copy(self)
        op._restart = False
        return op

    def _frame_start(self, data, ctx, enc):
        """At a frame start, drop the part of a codeword the last frame left (a frame cut short), and report it"""
        if not self._restart:
            return
        self._restart = False
        cut_short(data, self, ctx, enc) # (the frame's first item is where the output goes on from)
        if enc and self._frame_bits is not None: # (its length, so its end is filled)
            ctx[(self, "left")], self._frame_bits = self._frame_bits, None

    def _frame_end(self, ctx, x, block):
        """Encoding a frame of known length: whole codewords of x, the frame's last completed with the fill where it ends"""
        left = ctx.get((self, "left"))
        if left is None or len(x) < left:
            if left is not None:
                ctx[(self, "left")] = left - len(x)
            return align(ctx, (self, True), x, block, pad=True, log=self.log)
        del ctx[(self, "left")]
        held = ctx.pop((self, True), None)
        head = x[:left] if held is None else np.concatenate((held, x[:left]))
        n = -len(head) % block
        fill = getattr(self.encoder, "fill", None)
        head = np.concatenate((head, np.resize(np.asarray(fill, x.dtype), n) if fill and n else np.zeros(n, x.dtype)))
        return np.concatenate((head, align(ctx, (self, True), x[left:], block, pad=True, log=self.log)))

    def pos_rate(self, decode):
        """Output bits per input bit (rpps.profile positions)"""
        if self.encoder is None:
            return 1.0
        coder = self.decoder if decode else self.encoder
        return coder.num/getattr(coder, "taken", coder.den) if decode else coder.den/coder.num

    def _process(self, coder, x, ctx, enc):
        """Run whole blocks through the coder (ctx is this call's stream state, for coders that carry some): (output, the
        decoder's errors per codeword, or None)"""
        if not len(x):
            return np.zeros(0, dtype=bool), None
        if enc:
            return coder.encode(x), None
        return remembered(coder, x)

    def _run(self, data, enc):
        self.log.debug("%s %s", _s.coding() if enc else _s.decoding(), data) # (the block's text only when something logs it)
        if self.encoder is None: # control(name=None): nothing to do
            return data.derive(data.data, self.CATEGORY, data.DT, type(data), dict(data.ctx), rep=data.REP)
        x = None
        if not enc and self.decision == Decision.SOFT and isinstance(data, Mod):
            x = data.get_soft()
        if x is None:
            x = data.bits()
        ctx = dict(data.ctx)
        self._frame_start(data, ctx, enc)
        if enc:
            x = self._frame_end(ctx, np.asarray(x), self._block(enc))
        else:
            x = align(ctx, (self, enc), x, self._block(enc), pad=enc, log=self.log)
        y, errs = self._process(self.encoder if enc else self.decoder, x, ctx, enc)
        rep = self.ENCODE_GIVES if enc else self.DECODE_GIVES
        if np.asarray(y).dtype.kind == "f": # Soft values that went through (an interleaver): still LLRs
            out = data.derive(y, self.CATEGORY, dtype.LLR, Mod, ctx, rep=rep)
        else:
            out = data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=rep)
        if not enc:
            out.failed = self._failed(failed_of(data), len(data), len(x), len(y), errs)
            out.errors = errs
        return out

    def _failed(self, prev, n_data, n_in, n, errs):
        """The `failed` mask of a decode's output (None: all decoded): its own verdict per codeword when it has one (a later
        code's success clears an earlier failure: BCH after LDPC), else what came in failed, carried block by block through
        a permutation (an interleaver); nothing known otherwise. prev: the input's mask over n_data items, of which the
        decoder took n_in (whole blocks, the same items when nothing was held back); errs: the decode's status"""
        if not n:
            return None
        mask = None
        if errs is not None and len(errs) and n % len(errs) == 0:
            mask = np.repeat(np.asarray(errs) < 0, n//len(errs))
        elif prev is not None and n_data == n_in == n:
            blk = self._block(False)
            if blk and n % blk == 0:
                mask = np.repeat(np.asarray(prev).reshape(-1, blk).any(axis=1), blk)
        return mask if mask is not None and mask.any() else None

    @staticmethod
    @abstractmethod
    def load(name: str, obj: dict):
        """Load coding from json"""


    @property
    def e_num(self):
        """Return number of encoding data bits"""
        return self.encoder.num
    @property
    def e_den(self):
        """Return number of total encoded bits"""
        return self.encoder.den

    @property
    def d_num(self):
        """Return number of decoding data bits"""
        return self.decoder.num

    @property
    def d_den(self):
        """Return number of total decoded bits"""
        return self.decoder.den

    @property
    def e_rate(self):
        """Return encoding bits/parity rate"""
        return self.e_num/self.e_den

    @property
    def d_rate(self):
        """Return decoding bits/parity rate"""
        return self.d_num/self.d_den

    @gpu_only
    def rows_form(self, i, rows, gpu):
        """rpps.base.rows, a GPU's: its decoder's, when it declares one"""
        make = getattr(self.decoder, "rows_form", None)
        return None if make is None else make(i, rows, gpu)



def puncture_period(code):
    """Channel bits in one period of a convolutional code's puncture pattern (n, the outputs per step, when unpunctured):
    the alignments a decoder can start at. `code`: anything with an `encoder` (a loaded Coding)"""
    p = getattr(code.encoder, "puncture", None)
    return int(p.sum()) if p is not None else int(code.encoder.den)

def mismatch(code, hard):
    """Decode hard channel bits, encode the decision again and compare: (bits that differ, bits compared). At the right
    code and alignment only channel errors differ; a wrong one differs about as often as random bits"""
    hard = np.asarray(hard)
    e = code.encoder.encode(code.decoder.decode(hard.astype(np.uint8)).astype(bool))
    n = min(len(e), len(hard))
    return int(np.count_nonzero(e[:n] != hard[:n].astype(bool))), n

def mismatch_batch(code, hard):
    """mismatch() of each row of hard (W, L), decoded together (`CodeType.decode_batch`): (differing bits (W,), bits
    compared)"""
    hard = np.asarray(hard).astype(np.uint8)
    dec = code.decoder
    e = code.encoder.encode_batch(dec.decode_batch(hard))
    n = min(e.shape[1], hard.shape[1])
    return np.count_nonzero(e[:, :n] != hard[:, :n].astype(bool), axis=1).astype(np.int64), n

def cached(ref, **args):
    """A definition loaded once and shared (a DVB-S2 LDPC code takes a moment to build): what `control` swaps in, and
    what the blind tools try: `rp.code.cached("conv/k7_171_133/3_4")`. args: the definition's parameters

    Kept: the `rpps.code.settings.coding.KEPT` most recently used, none unused for `IDLE` seconds (looked at when the
    cache is next used). One that has aged off but is still held somewhere is handed out again, not loaded twice"""
    if not args:
        return _cached(ref, ref, args)
    key = json.dumps(args, sort_keys=True, default=lambda v: v.tolist() if hasattr(v, "tolist") else repr(v))
    return _cached((ref, key, _config.state()), ref, args)

_CODES = OrderedDict() # {key: (code, when last used)}, the longest unused first
_ALIVE = weakref.WeakValueDictionary() # {key: code}, for as long as anyone holds it
_CODES_LOCK = threading.Lock()

def _cached(key, ref, args):
    with _CODES_LOCK:
        code = _ALIVE.get(key)
        if code is not None:
            return _keep(key, code)
    from .serial import load
    if not args:
        events.report("setup", f"code {ref}")
    code = load(ref, **args) # (outside the lock: a code may be built of cached codes)
    with _CODES_LOCK:
        had = len(_CODES)
        code = _keep(key, _ALIVE.setdefault(key, code)) # (two threads at once: one of the two is shared)
        dropped = len(_CODES) <= had
    if dropped:
        _memory.release() # (a code's tables are large, and freed memory is not otherwise handed back)
    return code

def _keep(key, code):
    """`code` as the newest, and what has aged off dropped (the caller holds the lock)"""
    now = time.monotonic()
    _CODES[key] = (code, now)
    _CODES.move_to_end(key)
    while len(_CODES) > 1: # (the one just asked for stays)
        used = next(iter(_CODES.values()))[1]
        if len(_CODES) <= settings.coding.KEPT and now - used <= settings.coding.IDLE:
            break
        _CODES.popitem(last=False)
    return code

_SHARING = _config.current._SEARCH # The search's memo within `sharing`, else None (the config reads it too: `_config.search_memo`)
_SHARED: dict = {} # (file, arguments) -> (what its definition was worked out from, the code)

@contextlib.contextmanager
def sharing():
    """Profiles loaded within build each of their block codes, interleavers and convolutional codes once (`shared`) and
    share it, each step with an operator of its own: for a search that loads many profiles (rpps.analysis.identify.signals).
    Gives the search's memo, a dict dropped at the end (nested: the outer one's), for what else holds while it runs.
    The config is taken as first read within it (`rpps._config.search_memo`: a definition found or resolved once is not
    looked at again)"""
    memo = _SHARING.get()
    token = _SHARING.set({} if memo is None else memo)
    try:
        yield _SHARING.get()
    finally:
        _SHARING.reset(token)

def search_memo():
    """The memo of the `sharing` this runs within, or None"""
    return _SHARING.get()

def remembered(coder, x):
    """coder.decode(x, status=True), given again within a search (`sharing`) for the same coder and input: the profiles a
    search tries that share their first steps (DVB-S2's variants share the PL frame and the LDPC) decode each word once.
    Only for decoders that make use of soft input (`soft`, not an interleaver's pass-through: `remember` False) and
    inputs of settings.coding.REMEMBER items or more, where hashing them is nothing beside decoding; a decode keeps
    nothing on the code (CodeType), so its output depends on these alone"""
    memo = _SHARING.get()
    x = np.asarray(x)
    if memo is None or not getattr(coder, "remember", getattr(coder, "soft", False)) or x.size < settings.coding.REMEMBER:
        return coder.decode(x, status=True)
    import hashlib
    key = ("decoded", id(coder), x.dtype.str, x.shape, hashlib.blake2b(np.ascontiguousarray(x).data, digest_size=16).digest())
    hit = memo.get(key)
    if hit is None:
        y, errs = coder.decode(x, status=True)
        hit = memo[key] = (coder, np.array(y, copy=True), None if errs is None else np.array(errs, copy=True)) # (the coder
    _, y, errs = hit                                                                        # kept: its id stays its own)
    return y.copy(), None if errs is None else errs.copy()

def shared(ref, **args):
    """`cached`, but built again when a file of its definition or the config directories change (`rpps._config.stamp`)"""
    from .serial import find
    file = find(ref)
    key = (str(file), json.dumps(args, sort_keys=True, default=lambda v: v.tolist() if hasattr(v, "tolist") else repr(v)))
    stamp = _config.stamp(file)
    hit = _SHARED.get(key)
    if hit is None or hit[0] != stamp:
        from .serial import load
        hit = _SHARED[key] = (stamp, load(ref, **args))
    return hit[1]

def _impl(parent, name):
    """Named subclass of `parent`, so each loaded code reports its own name"""
    impl = type(name, (parent,), dict())
    impl.name = name
    return impl

def _code_of(obj):
    try:
        return types.REGISTRY[obj["type"]]
    except KeyError:
        raise ConfigError(_s.unknown_coding_type_have(obj_type=obj['type'], sorted_types_registry=sorted(types.REGISTRY))) from None

DEFAULT_DECODER = {"linear": "trellis", "cyclic": "syndrome"} # What decodes a code type when its definition doesn't say

def _decoder_for(want, code, log, name, obj):
    """The decoder of type `want` built from `code` (a linear code's matrices, for "trellis" and "syndrome"), with the
    keys of the definition `obj` it takes (`decoder_options`), or a ConfigError saying why it can't be"""
    cls = _code_of({"type": want})
    if not hasattr(cls, "from_encoder"):
        raise ConfigError(_s.is_not_a_decoder_another_block(name=name, want=want, sorted_k_for=sorted((k for k, c in types.REGISTRY.items() if hasattr(c, 'from_encoder')))))
    try:
        options = cls.decoder_options(obj) if hasattr(cls, "decoder_options") else {}
        return cls.from_encoder(log, code, **options)
    except AttributeError as e:
        what = "a linear code (one given by matrices or parity equations)"
        hint = " A non-linear expr code decodes from its codebook: leave out \"decoder\"." if type(code).__name__ == "expr" else ""
        raise ConfigError(_s.decoder_is_built_from_and_is(name=name, want=want, what=what, type_code_name=type(code).__name__, e=e, hint=hint)) from None
    except ValueError as e: # (asked for by name: too big is an error, not a fallback)
        raise ConfigError(_s.decoder(name=name, want=want, e=e)) from None

def _block_kernel(self, params, how):
    """The batch decoder of a code that works on whole blocks and keeps nothing between them (block codes, block
    interleavers), for the code as `params` (live parameters) make it; None where there is none (encoding, no code, a code with
    memory)"""
    if how != "/":
        return None
    if params:
        self.control(**params)
    from .kernels import BchDecode, BlockDecode, Identity, LdpcDecode, Permute, permutation_of
    if self.decoder is None: # (switched off for this frame: the items pass)
        return Identity(self.CATEGORY, str(self.name))
    if self.folder == "interleave" and not hasattr(self.decoder, "block_bits"):
        return None
    from .types.bchgf import bchgf
    from .types.ldpc import ldpc
    args = (self.decoder, self._block(False), self.decision == Decision.SOFT, self.CATEGORY, self.DECODE_GIVES, str(self.name))
    if self.folder == "interleave": # (a permutation gathers on any array module)
        perm = permutation_of(self.decoder, self._block(False))
        return BlockDecode(*args) if perm is None else Permute(perm, *args)
    # A plain layered LDPC code (all its bits sent or not) and a binary BCH code decode on a device when the plan runs on
    # one (a subclass decodes in its own way)
    from .types.layout import arranged
    graph = self.decoder
    if isinstance(graph, arranged) and not graph.eqs and not len(graph.repeated): # (copies are combined on the host)
        graph = graph.dec
    if type(graph) is ldpc and graph.schedule == "layered" and graph.osd is None: # (the fallback is the host's)
        return LdpcDecode(*args)
    if type(self.decoder) is bchgf:
        return BchDecode(*args)
    return BlockDecode(*args)

class Block(Coding):
    SCOPE = FRAME # Whole codewords
    """Parent block coding"""
    kernel = _block_kernel
    BATCH = "anywhere" # (whole codewords: frames joined decode as each does)

    @staticmethod
    def load(name, obj, decoder=None):
        """decoder: a registered decoder type to use instead of the code's own (it's built from the encoder),
        or "name"/"decoder" in the definition. Linear codes decode on their syndrome trellis unless that is too big"""
        from .types.layout import arranged
        log = Logger().Child("Coding", _config.LOG_CODING).Child(name)
        enc = _code_of(obj).from_config(log, obj)
        core = enc.inner if isinstance(enc, arranged) else enc # (an expr code that is linear: its own arrangement)
        want = decoder or obj.get("decoder")
        default = DEFAULT_DECODER.get(obj["type"], DEFAULT_DECODER.get(type(core).__name__))
        dec = core
        if want is None and default is not None:
            try:
                dec = _code_of({"type": default}).from_encoder(log, core)
            except ValueError: # Too many trellis states: the encoder's own (hard) decoder it is
                pass
        elif want is not None and want != obj["type"]:
            dec = _decoder_for(want, core, log, name, obj)
        if isinstance(enc, arranged):
            dec = enc.with_decoder(dec)
        # Where the bits go as sent (rpps.code.types.layout), for any block code
        keys = {k: obj[k] for k in ("layout", "xor", "append", "puncture", "shorten", "repeat", "send", "pad")
                if obj.get(k) is not None and k not in core.own_keys}
        if obj.get("extend") and not getattr(core, "extends", False): # (matrix codes build it in)
            keys["extend"] = True
        if keys:
            enc, dec = arranged(log, enc, **keys), arranged(log, enc, dec=dec, **keys)
        if obj.get("fill") is not None: # (the bits completing a frame's last codeword, from its first fill bit on)
            enc.fill = [int(b) for b in obj["fill"]]
        out = _impl(Block, name)(enc, dec)
        out.folder = "block"
        return out

class _FrameEnd:
    """What a convolutional definition's `feedback` (the generator that is the code's input back again: a recursive
    systematic code, divided by it) and `pad` ({"to": N, "bits": [...]}: after the tail, the first bits of this pattern
    that make the frame's input a multiple of N) say, as the one rate 1/n feedforward code sees them: the input u is
    divided by the feedback polynomial (v = u / g, so g*v = u is the systematic output), the code works on v, and the tail
    is the u that holds v at zero (so a feedforward code's is zeros)"""
    def __init__(self, name, K, generator, feedback, pad, tail):
        self.K, self.tail = int(K), bool(tail)
        if feedback is not None:
            if not isinstance(feedback, int) or isinstance(feedback, bool) or not 0 <= feedback < len(generator):
                raise ConfigError(_s.feedback_is_the_number_of_a(name=name, len_generator=len(generator) - 1))
            g = generator[feedback]
            if not g[0]:
                raise ConfigError(_s.the_feedback_generator_must_tap_the(name=name))
            self.taps = [k for k in range(1, self.K) if g[k]] # v[i-k] taps of the feedback
        else:
            self.taps = []
        self.mask = sum(1 << (k - 1) for k in self.taps)
        self.every, self.fill = 1, []
        if pad is not None:
            if not isinstance(pad, dict) or set(pad) - {"to", "bits"} or not isinstance(pad.get("to"), int) or pad["to"] < 1:
                raise ConfigError(_s.pad_is_the_frame_s_input(name=name))
            self.every, self.fill = pad["to"], [int(b) for b in pad.get("bits", [])]
        self.top = (1 << (self.K - 1)) - 1

    def _divide(self, u, st):
        """v = u / g from the register `st["reg"]` (bit k-1: v[i-k])"""
        reg = st.get("reg", 0)
        v = np.empty(len(u), dtype=bool)
        mask, top = self.mask, self.top
        for i, b in enumerate(u.tolist()):
            b ^= (reg & mask).bit_count() & 1
            v[i] = b
            reg = ((reg << 1) | b) & top
        st["reg"] = reg
        return v

    def encode(self, u, st, final):
        """(the input as sent with its end, v)"""
        st["n"] = st.get("n", 0) + len(u)
        v = self._divide(u, st)
        if not final:
            return u, v
        tail, reg = [], st["reg"]
        if self.tail:
            for _ in range(self.K - 1): # u that makes v zero
                tail.append((reg & self.mask).bit_count() & 1)
                reg = (reg << 1) & self.top
        more = (-(st["n"] + len(tail))) % self.every
        if more > len(self.fill):
            raise ConfigError(_s.pad_bits_to_fill_in_the(more=more, len_fill=len(self.fill)))
        end = np.array(tail + self.fill[:more], dtype=bool)
        return np.concatenate((u, end)), np.concatenate((v, self._divide(end, st)))

    def decode(self, v, st):
        """The input back from the code's decisions: u = g * v (the history of the decisions goes on)"""
        h = self.K - 1
        hist = st.get("hist")
        ext = np.concatenate((np.zeros(h, dtype=bool) if hist is None else hist, v))
        u = v.copy()
        for k in self.taps:
            u ^= ext[h - k:h - k + len(v)]
        st["hist"] = ext[len(ext) - h:] if h else ext[:0]
        return u

class Convolutional(Coding):
    """Parent convolutional coding: separate encoder ("encode") and decoder ("decode") implementations"""
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    CONTROLS = {"name": "restart"} # The path metrics belong to the old trellis
    folder = "conv"

    @staticmethod
    def load(name, obj, decoder=None):
        """{"base": "conv", "constraint": K, "generator": [...], "puncture": [...], "decoder": "viterbi"}: one set of keys
        builds the encoder and its decoder. decoder: use this decoder type (viterbi, bcjr) instead of the definition's"""
        log = Logger().Child("Coding", _config.LOG_CODING).Child(name)
        if "encode" in obj or "decode" in obj:
            raise ConfigError(_s.a_convolutional_code_is_one_set(name=name))
        if "generator" not in obj:
            raise ConfigError(_s.a_convolutional_code_needs_generator_and(name=name))
        keys = {k: v for k, v in obj.items() if k not in ("base", "type", "comment", "ref", "tags", "params", "decoder", "lead",
                                                          "feedback", "pad")}
        keys.setdefault("num", 1)
        keys.setdefault("den", len(obj["generator"]))
        lead = int(obj.get("lead", 0))
        if lead and (keys["den"] != 1 or obj.get("puncture") is not None):
            raise ConfigError(_s.lead_bits_sent_as_they_are(name=name))
        feedback, pad = obj.get("feedback"), obj.get("pad")
        recursive = feedback is not None or pad is not None
        if recursive:
            if lead or keys["num"] != 1 or obj.get("puncture") is not None and feedback is not None:
                raise ConfigError(_s.feedback_and_pad_are_for_a(name=name))
            if keys.get("termination", "truncated") == "tailbiting":
                raise ConfigError(_s.feedback_and_pad_end_the_frame(name=name))
        tail = recursive and keys.get("termination") == "zero"
        if tail:
            keys["termination"] = "truncated" # (the frame's end is made here: its tail, then its pad)
        e = {**keys, "type": "conv"}
        d = {**keys, "type": decoder or obj.get("decoder", "viterbi")}
        code = _impl(Convolutional, name)(_code_of(e).from_config(log, e), _code_of(d).from_config(log, d))
        code.lead = lead
        code.ends = _FrameEnd(name, keys["constraint"], code.encoder.generator, feedback, pad, tail) if recursive else None
        return code

    def pos_rate(self, decode):
        p = getattr(self.encoder, "puncture", None)
        if p is None:
            return super().pos_rate(decode)
        sent = int(p.sum())/(self.encoder.num*p.shape[1]) # coded bits per message bit
        return 1/sent if decode else sent

    def _block(self, enc):
        # A punctured code works on whole puncture periods
        coder = self.encoder if enc else self.decoder
        p = getattr(coder, "puncture", None)
        if p is None:
            return coder.num if enc else coder.den
        return coder.num*p.shape[1] if enc else int(p.sum())

    def _process(self, coder, x, ctx, enc):
        """The register / path metrics go on from the previous call; a flush ends the frame (terminated code: its tail).
        `lead` bits first go through as they are (decoded: hard)"""
        key = (self, enc, "state")
        final = bool(ctx.get(FLUSH))
        if getattr(self, "ends", None) is not None:
            return self._process_recursive(coder, x, ctx, enc, key, final)
        lead = getattr(self, "lead", 0)
        if lead:
            lk = (self, enc, "lead")
            done = ctx.get(lk, 0)
            n = min(max(lead - done, 0), len(x))
            head = np.asarray(x[:n])
            head = (head < 0) if head.dtype.kind == "f" else head.astype(bool)
            if final:
                ctx.pop(lk, None)
            else:
                ctx[lk] = done + n
            y, none = self._process_coded(coder, x[n:], ctx, enc, key, final)
            return np.concatenate((head, y)), none
        return self._process_coded(coder, x, ctx, enc, key, final)

    def _process_recursive(self, coder, x, ctx, enc, key, final):
        """A recursive and / or padded code: the input as the feedforward code's (`ends.recursed`), the frame's end after
        it (the tail that zeroes the register, the pad); decoded, the feedforward code's decisions back as the input"""
        ends, rk = self.ends, (self, enc, "recursive")
        st = dict(ctx.get(rk, {}))
        if enc:
            u, v = ends.encode(np.asarray(x).astype(bool), st, final)
            y, none = self._process_coded(coder, v, ctx, enc, key, final)
        else:
            v, none = self._process_coded(coder, x, ctx, enc, key, final)
            y = ends.decode(np.asarray(v).astype(bool), st)
        if final:
            ctx.pop(rk, None)
        else:
            ctx[rk] = st
        return y, none

    def _process_coded(self, coder, x, ctx, enc, key, final):
        if getattr(coder, "stream", True):
            st = dict(ctx.get(key, {}))
            y = coder.encode(x, st, final) if enc else coder.decode(x, state=st, final=final)
            if st and not final:
                ctx[key] = st
            else:
                ctx.pop(key, None)
            return y, None # (no codewords)
        # A decoder of whole frames (bcjr) collects the stream and decodes it at the end
        prev = ctx.pop(key, None)
        if prev is not None:
            x = np.concatenate((prev, x))
        if not final:
            ctx[key] = x
            return np.zeros(0, dtype=bool), None
        if not len(x):
            return np.zeros(0, dtype=bool), None
        if enc:
            return coder.encode(x), None
        # A soft-output decoder (BCJR) gives its a-posteriori LLRs on: the next code step (an outer Reed-Solomon code's
        # erasures, an iterative receiver) still has the soft values
        return (coder.app(x) if hasattr(coder, "app") else coder.decode(x)), None

    def trellis(self):
        """(pred, masks, inputs, puncture, invert) of a trellis the device decodes, or None"""
        dec = self.decoder
        if getattr(self, "ends", None) is not None:
            return None
        if getattr(dec, "prev", None) is None or getattr(dec, "patterns", None) is None or not getattr(dec, "stream", True):
            return None
        prev = np.asarray(dec.prev)
        if prev.ndim != 2 or prev.shape[1] != 2 or len(prev) > 256 or hasattr(dec, "app"):
            return None
        masks = (dec.patterns.astype(np.int64) @ (1 << np.arange(dec.den)))[dec._pat]
        puncture = np.ones((dec.den, 1), bool) if dec.puncture is None else dec.puncture
        return prev, masks, dec.prev_in, puncture, None if dec.invert is None else np.asarray(dec.invert)

    @gpu_only
    def rows_form(self, i, rows, gpu):
        """rpps.base.rows, a GPU's: Viterbi"""
        t = self.trellis() if i.kind == SOFT else None
        if t is None:
            return None
        stage = gpu.viterbi_rows(rows, *t, incap=i.cap)
        return streamed(stage, DeviceIn(BITS, stage.cap, i.Fs*self.decoder.num/self.decoder.den, 1))

class Interleaver(Coding):
    BATCH = "moves" # (rpps.profile.batch)
    SCOPE = FRAME # A block interleaver; a Forney one carries delay lines (STREAM, set when loaded)
    kernel = _block_kernel
    """Interleaver: Forney (convolutional: I branches, M symbols of delay increment, state carried along the stream),
    block (a permutation of each block), or a block permutation shifted from block to block (the count carried along
    the stream)"""

    @staticmethod
    def load(name, obj, decoder=None):
        log = Logger().Child("Coding", _config.LOG_CODING).Child(name)
        code = _code_of(obj).from_config(log, obj)
        out = _impl(Interleaver, name)(code, code)
        out.folder = "interleave"
        if not hasattr(code, "block_bits"):
            out.CONTROLS = {"name": "restart"} # What it carries (delay lines, a block count) is the old one's
            out.SCOPE = STREAM
        return out

    def takes(self, encode):
        """A block interleaver whose definition is "of_symbols" moves symbols too, `symbol` of them a unit (LTE's PDCCH
        quadruplets, with empty ones among them)"""
        got = super().takes(encode)
        if got is None or not getattr(self.encoder, "of_symbols", False):
            return got
        from ..base.types import Rep
        return {*got, Rep.SYMBOLS}

    def _run(self, data, enc):
        from ..base.types import Rep
        if self.encoder is None or data.REP != Rep.SYMBOLS:
            return super()._run(data, enc)
        ctx = dict(data.ctx)
        self._frame_start(data, ctx, enc)
        x = align(ctx, (self, enc), np.asarray(data.data), self._block(enc), pad=enc, log=self.log)
        y = x if not len(x) else (self.encoder.encode(x) if enc else self.decoder.deinterleave(x))
        return data.derive(y, self.CATEGORY, data.DT, type(data), ctx, rep=Rep.SYMBOLS)

    @property
    def held_bits(self):
        """Bits a transmitter sends after its data for the last of it to come out of the deinterleaver: a Forney
        interleaver's delay (a block one's blocks are whole)"""
        delay = getattr(self.encoder, "delay", None)
        return 0 if delay is None else int(delay)*int(self.encoder.symbol)

    def pos_rate(self, decode):
        sent = getattr(self.encoder, "coded_bits", None) # (a padded block: longer sent than interleaved)
        if sent is None:
            return 1.0
        return self.encoder.block_bits/sent if decode else sent/self.encoder.block_bits

    def _block(self, enc):
        if not enc and hasattr(self.encoder, "coded_bits"):
            return self.encoder.coded_bits
        if hasattr(self.encoder, "block_bits"):
            return self.encoder.block_bits
        return self.encoder.width # A shifted block; a Forney's whole rows of I symbols (the first one on branch 0)

    def _frame_start(self, data, ctx, enc):
        if self._restart and getattr(self.encoder, "restarts", False): # The block count begins with the frame
            ctx.pop((self, enc, "delay"), None)
        super()._frame_start(data, ctx, enc)

    def _process(self, coder, x, ctx, enc):
        if not len(x):
            return np.zeros(0, dtype=bool), None
        if hasattr(coder, "block_bits"): # A block interleaver keeps nothing between blocks
            return (coder.encode(x) if enc else coder.decode(x)), None
        key = (self, enc, "delay")
        ctx[key] = state = dict(ctx.get(key, {})) # The delay lines go on from the previous call
        return (coder.encode(x, state=state) if enc else coder.decode(x, state=state)), None

    @gpu_only
    def rows_form(self, i, rows, gpu):
        """rpps.base.rows, a GPU's: a decoder's own (Forney), else a block's permutation"""
        if hasattr(self.decoder, "rows_form"):
            return super().rows_form(i, rows, gpu)
        if i.kind != BITS or self.decoder is None:
            return None
        from .kernels import permutation_of
        block = self._block(False)
        index = permutation_of(self.decoder, block)
        return None if index is None else bits_of(gpu.gather_rows(rows, block, index, incap=i.cap), i)
