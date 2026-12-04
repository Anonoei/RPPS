"""Which operators have a form over rows on a GPU (rpps._gpu), and that form: for rpps.parallel.Channels

A form is made from an operator and what comes into it (`In`), or None where the device's stage would not do what the
host's does with these settings: the host runs that step, and everything after it."""
from dataclasses import dataclass

import numpy as np

from .. import _effort
from ..base.data import Data
from ..code.coding import Coding, Convolutional, Interleaver, puncture_period
from ..code.kernels import permutation_of
from ..code.marker import Marker
from ..code.scram.scrambler import Additive
from ..signal.filters.filter import FIR
from ..symbol.constellation import Constellation
from ..sync.align import Align
from ..sync.frame import Delimiter
from ..sync.phase import MPower
from ..sync.puncture import Puncture
from ..sync.time import OerderMeyr

SAMPLES, SYMBOLS, SOFT, BITS = "samples", "symbols", "soft", "bits"

@dataclass
class In:
    """What comes into a step: its kind, the most items a row a push brings, the rate and samples a symbol"""
    kind: str
    cap: int
    Fs: float
    sps: float

@dataclass
class Form:
    """push(x, flush) -> what the next form takes: x is Rows_ (the first form: samples (rows, n)), None where nothing
    came and the stream may be ending. backlog(): whether it holds output back for another push"""
    push: object
    out: In
    backlog: object = None

def _fir(op, i, gpu, rows):
    if i.kind != SAMPLES:
        return None
    taps = np.asarray(op.new_state(Data(np.zeros(1, np.complex64), Fs=i.Fs, sps=i.sps).meta).taps)
    if not 1 < len(taps) <= gpu.max_fir_taps:
        return None
    stage = gpu.fir_stream(rows, taps)
    return Form(lambda x, flush: None if x is None else stage.push(x), i)

def _timing(op, i, gpu, rows):
    sps = float(op.sps or i.sps or 0)
    if i.kind != SAMPLES or sps < 4 or sps != int(sps):
        return None
    W = max(int(round(op.window*i.Fs)), int(np.ceil(op.min_symbols*sps)))
    if W % int(sps):
        return None
    stage = gpu.timing_rows(rows, int(sps), W, op.gate, op.bw, op.clock, block=i.cap)

    def push(x, flush):
        if flush and x is None:
            return stage.push(None)
        return None if x is None else stage.push(x)
    return Form(push, In(SYMBOLS, stage.cap, i.Fs/sps, 1))

def _carrier(op, i, gpu, rows):
    if i.kind != SYMBOLS or op.group != 16:
        return None
    W = max(int(round(op.window*i.Fs)), int(op.min_symbols))
    stage = gpu.carrier_rows(rows, op.order, op.offset, W, op.gate, op.bw, op.relock, op.acquire, incap=i.cap)
    return Form(lambda x, flush: None if x is None and not flush else stage.push(x, flush),
                In(SYMBOLS, stage.cap, i.Fs, 1))

def _demap(op, i, gpu, rows):
    if i.kind != SYMBOLS:
        return None
    labels = op.labels().astype(bool)
    bps = labels.shape[1]
    maxlog = _effort.choice("maxlog", op.maxlog)
    points = np.asarray(op.points)
    return Form(lambda x, flush: None if x is None else gpu.demap_rows(x, points, labels, maxlog),
                In(SOFT, i.cap*bps, i.Fs*bps, 1))

def _trellis(code):
    """(pred, masks, inputs, puncture, invert) of a convolutional code the device decodes, or None"""
    dec = code.decoder
    if getattr(dec, "prev", None) is None or getattr(dec, "patterns", None) is None or not getattr(dec, "stream", True):
        return None
    prev = np.asarray(dec.prev)
    if prev.ndim != 2 or prev.shape[1] != 2 or len(prev) > 256 or hasattr(dec, "app"):
        return None
    masks = (dec.patterns.astype(np.int64) @ (1 << np.arange(dec.den)))[dec._pat]
    puncture = np.ones((dec.den, 1), bool) if dec.puncture is None else dec.puncture
    return prev, masks, dec.prev_in, puncture, None if dec.invert is None else np.asarray(dec.invert)

def _puncture(op, i, gpu, rows):
    t = _trellis(op.code) if i.kind == SOFT else None
    if t is None:
        return None
    rotations = None if op.rotations == [None] else op.rotations
    stage = gpu.puncture_rows(rows, *t, rotations, period=op.period, window=op.window, max_windows=op.max_windows,
                              decisive=op.DECISIVE, equivalent=op.EQUIVALENT, incap=i.cap,
                              outcap=i.cap + 2*op.period + 64)
    return Form(lambda x, flush: None if x is None and not flush else stage.push(x, flush),
                In(SOFT, stage.cap, i.Fs, 1), stage.backlog)

def _viterbi(op, i, gpu, rows):
    t = _trellis(op) if i.kind == SOFT else None
    if t is None:
        return None
    stage = gpu.viterbi_rows(rows, *t, incap=i.cap)
    return Form(lambda x, flush: None if x is None and not flush else stage.push(x, flush),
                In(BITS, stage.cap, i.Fs*op.decoder.num/op.decoder.den, 1))

def _bits(stage, i, cap=None):
    return Form(lambda x, flush: None if x is None and not flush else stage.push(x, flush),
                In(BITS, stage.cap if cap is None else cap, i.Fs, 1))

def _align(op, i, gpu, rows):
    if i.kind != BITS or op.check is not None or op.publish or op.stride != 1:
        return None
    if not (op.acquire <= 64 and op.length <= 16 and op.unit <= 16 and op.misses <= op.acquire):
        return None
    return _bits(gpu.align_rows(rows, op._allowed, op.period, op.unit, op.acquire, op.threshold, op.misses, op.polarity,
                                op.start == "pattern", incap=i.cap), i)

def _forney(op, i, gpu, rows):
    d = op.decoder
    if i.kind != BITS or type(d).__name__ != "forney" or d.trim:
        return None
    return _bits(gpu.forney_rows(rows, d._undo, d.symbol, incap=i.cap), i)

def _rs(op, i, gpu, rows):
    d = op.decoder
    if i.kind != BITS or type(d).__name__ != "rs" or d.m != 8 or len(d.puncture) \
            or not (d.den - d.num <= 64 and d.den <= 255):
        return None
    return _bits(gpu.rs_rows(rows, d.gf.exp, d.gf.log, d.den, d.num, d.fcr, d.prim, incap=i.cap,
                            from_dual=d._from_dual, to_dual=d._to_dual), i)

def _delimit(op, i, gpu, rows):
    if i.kind != BITS or op.length is None or not (len(op.word) <= 64 and op._total() >= len(op.word)):
        return None
    return _bits(gpu.delimit_rows(rows, op.word, op.length, op.errors, op.polarity, op.keep, incap=i.cap), i)

def _marker(op, i, gpu, rows):
    if i.kind != BITS or op.restore or op.length is None:
        return None
    return _bits(gpu.gather_rows(rows, op.n + op.length, np.arange(op.n, op.n + op.length), incap=i.cap), i)

def _interleave(op, i, gpu, rows):
    if i.kind != BITS or op.decoder is None:
        return None
    block = op._block(False)
    index = permutation_of(op.decoder, block)
    return None if index is None else _bits(gpu.gather_rows(rows, block, index, incap=i.cap), i)

def _descramble(op, i, gpu, rows):
    if i.kind != BITS or op.recover is not None:
        return None
    n = op.length or (8*op.frame["bytes"] if op.frame is not None else op.period)
    if not n:
        return None
    zero = np.asarray(Data(np.zeros(n, bool), flush=True)/op).astype(bool)
    one = np.asarray(Data(np.ones(n, bool), flush=True)/op).astype(bool)
    return _bits(gpu.scramble_rows(rows, zero, zero ^ one, incap=i.cap), i)

# (the operator's class, how a step applies it, its form)
FORMS = ((OerderMeyr, "+", _timing), (MPower, "+", _carrier), (Puncture, "+", _puncture), (Align, "+", _align),
         (Delimiter, "+", _delimit), (Marker, "/", _marker), (FIR, "+", _fir), (Constellation, "/", _demap), (Convolutional, "/", _viterbi), (Additive, "/", _descramble))

def form(how, op, i, gpu, rows):
    """The device's form of operator `op` (applied by `how`) on `i`, or None"""
    for cls, applied, make in FORMS:
        if type(op) is cls or (cls in (FIR, Convolutional, Additive) and isinstance(op, cls)):
            return make(op, i, gpu, rows) if how == applied else None
    if how == "/" and isinstance(op, Coding) and getattr(op, "decoder", None) is not None:
        if isinstance(op, Interleaver):
            if type(op.decoder).__name__ == "forney":
                return _forney(op, i, gpu, rows)
            return _interleave(op, i, gpu, rows)
        return _rs(op, i, gpu, rows)
    return None
