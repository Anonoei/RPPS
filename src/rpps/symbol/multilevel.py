"""Multilevel coding with multistage decoding: a constellation's bit levels coded by different codes"""
import numpy as np

from .modulation import Modulation
from .constellation import Constellation, _MIN_VAR
from ..base import Mod, Digital, dtype
from ..base.types import Category, Rep
from ..base.rpps import align, align_weighted, FRAME
from ..base.control import of, anchor
from ..errors import ConfigError
from ..math import demap
from .. import _effort

class _Level:
    """One level: the label bits it fills, its block code (`words` codewords a frame) and bit interleaver (or none)"""
    def __init__(self, n, spec, cells, bps):
        from ..code import serial
        from ..code.coding import Coding
        def load(what, ref, args):
            if ref is None or isinstance(ref, Coding):
                return ref
            return serial.load(ref if what is None or ref.startswith(what) else f"{what}{ref}", **(args or {}))
        unknown = sorted(set(spec) - {"bits", "code", "args", "interleave", "interleave_args", "comment"})
        if unknown:
            raise ConfigError(f"multilevel level {n}: unknown keys {unknown}")
        self.bits = [int(b) for b in spec.get("bits", ())]
        if not self.bits or any(not 0 <= b < bps for b in self.bits):
            raise ConfigError(f"multilevel level {n}: \"bits\", the label bits it fills (0..{bps - 1}, 0 sent first)")
        if spec.get("code") is None:
            raise ConfigError(f"multilevel level {n}: needs a \"code\" (a block code)")
        self.code = load(None, spec["code"], spec.get("args"))
        self.interleave = load("interleave/", spec.get("interleave"), spec.get("interleave_args"))
        if getattr(self.code, "folder", None) != "block":
            raise ConfigError(f"multilevel level {n}: a block code, not {self.code} (a terminated convolutional code is "
                              "one: type \"uep\")")
        enc, dec = self.code.encoder, self.code.decoder
        self.k, self.n = dec.num*getattr(dec, "unit", 1), dec.den*getattr(enc, "unit", 1)
        self.coded = cells*len(self.bits) # Bits a frame
        if self.coded % self.n:
            raise ConfigError(f"multilevel level {n}: a frame holds {self.coded} bits, not whole codewords of {self.n}")
        self.words = self.coded//self.n
        if self.interleave is not None:
            block = getattr(self.interleave.encoder, "block_bits", None)
            if block is None or self.coded % block:
                raise ConfigError(f"multilevel level {n}: its interleaver is a block one whose block divides {self.coded}")
        parts = getattr(dec, "parts_bits", None) or [self.k]
        self.parts = list(parts)

    def encode(self, msg):
        """Messages of whole frames (F, words*k) to the level's coded bits as mapped (F, coded)"""
        v = np.asarray(self.code.encoder.encode(msg.reshape(-1))).astype(np.uint8)
        if self.interleave is not None:
            v = self.interleave.encoder.encode(v)
        return v.reshape(len(msg), self.coded)

    def decode(self, llr):
        """LLRs as mapped (F, coded) to (messages (F, words*k), errors per codeword (F, words) or None)"""
        from ..code.coding import Decision
        v = llr.reshape(-1)
        if self.interleave is not None:
            v = self.interleave.decoder.decode(v)
        if self.code.decision != Decision.SOFT:
            v = v < 0
        msg, errors = self.code.decoder.decode(v, status=True)
        errors = None if errors is None else np.asarray(errors).reshape(len(llr), -1)
        return np.asarray(msg).astype(np.uint8).reshape(len(llr), self.words*self.k), errors

class Multilevel(Modulation):
    """Multilevel coded modulation: data bits <-> symbols, each of a constellation's bit levels coded by its own code

        mlc = rp.symbol.load_multilevel("drm/64qam", n_b=100, rates_b=["1/4", "1/2", "3/4"])
        syms = bits * mlc                      # `mlc.data_bits` bits a frame of `mlc.cells` symbols
        bits = syms / mlc

    A level fills some of the label's bits in every symbol of a frame, in order: its coded bits (after its interleaver) go
    "bits"[0], "bits"[1], ... of the first symbol, then of the next. Levels that are harder to receive get stronger codes.

    Decoding is multistage: the levels in `order`, each demapped over the points that agree with the levels decided before
    (the others summed over), decoded, and its decision encoded again for the next. `iterations` passes after the first
    decode every level again knowing all the others (stopping once nothing changes). The noise variance is estimated once
    a frame, over the whole constellation, and the symbols' reliability weights (`data.weights`) count in every stage.

    The data of a frame is taken part by part: a code of unequal protection (type "uep") has several message parts, and
    the frame's bits are every level's first part (level by level), then every level's second part.

    One transform from data bits, because the code and the mapping cannot be decoded apart (as `rp.wave.CPM`). Decoding
    gives hard data bits; where a level's decoder reports failures, `failed` marks that codeword's bits.

    constellation: a Constellation or a definition's name. cells: symbols a frame. levels: [{"bits": [..], "code": a block
    code's reference or object, "args": {..}, "interleave": an interleaver's, "interleave_args": {..}}], together filling
    every label bit once. maxlog: max-log demapping (default: the effort level's)
    """
    name = "Multilevel"
    SCOPE = FRAME
    CONTROLS = {"name": "restart"} # (a profile's header naming another definition)
    ENCODE_GIVES, DECODE_GIVES = Rep.SYMBOLS, Rep.DATA
    maxlog = False
    _restart = False

    def __init__(self, constellation, cells, levels, iterations=0, order=None, maxlog=None):
        super().__init__()
        if isinstance(constellation, str):
            from .serial import load
            constellation = load(constellation)
        if not isinstance(constellation, Constellation):
            raise ConfigError(f"multilevel: a constellation, not {constellation}")
        self.constellation, self.cells = constellation, int(cells)
        if self.cells < 1:
            raise ConfigError(f"multilevel: a frame of {cells} symbols")
        bps = constellation.bits_per_symbol
        self.levels = [_Level(i, dict(s), self.cells, bps) for i, s in enumerate(levels)]
        filled = sorted(b for lv in self.levels for b in lv.bits)
        if filled != list(range(bps)):
            raise ConfigError(f"multilevel: the levels fill each of the {bps} label bits once, not {filled}")
        self.order = list(range(len(self.levels))) if order is None else [int(i) for i in order]
        if sorted(self.order) != list(range(len(self.levels))):
            raise ConfigError("multilevel: order lists each level once")
        self.iterations = int(iterations)
        if maxlog is not None:
            self.maxlog = bool(maxlog)
        # The frame's data, part by part across the levels: where each level's message bits are in it
        where = [np.empty(lv.words*lv.k, dtype=np.int64) for lv in self.levels]
        at = 0
        for j in range(max(len(lv.parts) for lv in self.levels)):
            for lv, w in zip(self.levels, where):
                if j < len(lv.parts):
                    a, n = sum(lv.parts[:j]), lv.parts[j]
                    for c in range(lv.words):
                        w[c*lv.k + a:c*lv.k + a + n] = np.arange(at, at + n)
                        at += n
        self._where = where
        self.data_bits = at

    def __str__(self):
        return f"Multilevel:{self.constellation.name}:{self.data_bits}/{self.cells}"

    def takes(self, encode):
        # Data bits: as a code step takes them, after a scrambler's (whose output counts as channel bits)
        return {Rep.DATA, Rep.CHANNEL} if encode else {Rep.SYMBOLS}

    def pos_rate(self, decode):
        return self.data_bits/self.cells if decode else self.cells/self.data_bits

    def mark_frame(self):
        """A frame starts here: a block never spans two"""
        self._restart = True

    def _frame_start(self, data, ctx, enc):
        if not self._restart:
            return
        self._restart = False
        held = ctx.pop((self, enc), None)
        ctx.pop((self, enc, "weights"), None)
        if held is not None and len(held):
            of(data.meta.stream).reports.append({"what": "cut short", "step": self.name, "items": int(len(held)),
                                                 "at": int(data.meta.pos)})
        anchor(data.meta, self, data.meta.pos, 0)

    def encode(self, data):
        """Data bits to symbols. A partial last frame is held, or padded with zeros when flushed"""
        ctx = dict(data.ctx)
        self._frame_start(data, ctx, True)
        bits = align(ctx, (self, True), np.asarray(data.bits(), dtype=np.uint8), self.data_bits, pad=True)
        bits = bits.reshape(-1, self.data_bits)
        F = len(bits)
        syms = np.zeros(0, dtype=np.complex64)
        if F:
            label = np.zeros((F, self.cells, self.constellation.bits_per_symbol), dtype=np.uint8)
            for lv, w in zip(self.levels, self._where):
                label[:, :, lv.bits] = lv.encode(bits[:, w]).reshape(F, self.cells, len(lv.bits))
            syms = self.constellation.modulate(label.reshape(-1))
        return data.derive(syms, Category.SYMBOL, dtype.SYMBOLS, Mod, ctx, rep=Rep.SYMBOLS)

    def decode(self, data):
        """Symbols to data bits, a frame at a time; a partial last frame is held, or dropped when flushed"""
        ctx = dict(data.ctx)
        self._frame_start(data, ctx, False)
        y, w = align_weighted(ctx, (self, False), data, self.cells, pad=False, log=self.log)
        y = np.asarray(y, dtype=np.complex128).reshape(-1, self.cells)
        F = len(y)
        bits = np.zeros((F, self.data_bits), dtype=bool)
        failed = np.zeros((F, self.data_bits), dtype=bool)
        errors = None
        if F:
            if w is not None:
                w = demap.weights_of(np, np.asarray(w).reshape(F, self.cells, *np.shape(w)[1:]), (F, self.cells))
            msgs, errs = self._stages(y, w)
            for lv, at, m, e in zip(self.levels, self._where, msgs, errs):
                bits[:, at] = m
                if e is not None:
                    failed[:, at] = np.repeat(e < 0, lv.k, axis=1)
            if all(e is not None for e in errs):
                errors = np.concatenate(errs, axis=1).reshape(-1)
        out = data.derive(bits.reshape(-1), Category.SYMBOL, dtype.BITS, Digital, ctx, rep=Rep.DATA)
        out.failed = failed.reshape(-1) if failed.any() else None
        out.errors = errors
        return out

    def _noise(self, y, w):
        """Complex noise variance E|n|^2 of each frame (F,), of a dimension of weight 1"""
        s = demap.em_stride(self.cells)
        ys, ws = y[:, ::s], None if w is None else w[:, ::s]
        d2, dmin = demap.distances(np, ys, self.constellation.points, ws)
        dims = None if ws is None else (ws > 0).sum(axis=(1, 2)).astype(np.float64)
        return 2*demap.noise_variance(np, d2, dmin, 8, _MIN_VAR, dims=dims)

    def _stages(self, y, w):
        """Multistage decoding of frames of symbols: (each level's messages, each level's errors)"""
        F, n = y.shape
        c = self.constellation
        points, labels = c.points, c.labels().astype(bool)
        nv = self._noise(y, w)
        maxlog = _effort.choice("maxlog", self.maxlog)
        decided = np.zeros((F, n, c.bits_per_symbol), dtype=bool)
        done = set()
        msgs, errs = [None]*len(self.levels), [None]*len(self.levels)
        for it in range(1 + self.iterations):
            changed = False
            for i in self.order:
                lv = self.levels[i]
                known = sorted(b for j in done if j != i for b in self.levels[j].bits)
                llr = self._llrs(y, w, nv, points, labels, lv.bits, known, decided, maxlog)
                msg, e = lv.decode(llr.reshape(F, lv.coded))
                changed = changed or msgs[i] is None or not np.array_equal(msg, msgs[i])
                msgs[i], errs[i] = msg, e
                if self.iterations or len(done) + 1 < len(self.levels): # (the last level of one pass feeds nothing)
                    decided[:, :, lv.bits] = lv.encode(msg).reshape(F, n, len(lv.bits))
                done.add(i)
            if it and not changed:
                break
        return msgs, errs

    @staticmethod
    def _llrs(y, w, nv, points, labels, bits, known, decided, maxlog):
        """LLRs (F, n, len(bits)) of the label bits `bits`, given the decided bits `known`: for each value they take, the
        symbols that have it are demapped over the points that carry it"""
        F, n = y.shape
        def rows(y, w, nv, pts, lab):
            return demap.llr_rows(np, y, pts, lab, demap.mask_matrix(lab), nv, maxlog, floor=_MIN_VAR, weights=w)
        if not known:
            return rows(y, w, nv, points, labels[:, bits]).reshape(F, n, len(bits))
        weight = 1 << np.arange(len(known))
        of_point = labels[:, known] @ weight
        of_symbol = decided[:, :, known] @ weight
        out = np.zeros((F, n, len(bits)), dtype=np.float32)
        for f in range(F):
            for v in np.unique(of_symbol[f]):
                at = np.nonzero(of_symbol[f] == v)[0]
                sub = of_point == v
                llr = rows(y[f, at][None], None if w is None else w[f, at][None], nv[f:f + 1], points[sub],
                           labels[sub][:, bits])
                out[f, at] = llr.reshape(len(at), len(bits))
        return out

    @staticmethod
    def load(name, obj):
        """{"constellation": name (or {"name": .., "params": {..}}), "cells": N, "levels": [...], "iterations": 0,
        "order": [...]}: the arguments of `Multilevel`"""
        from .serial import load
        unknown = sorted(set(obj) - set(_config_keys()) - {"constellation", "cells", "levels", "iterations", "order"})
        if unknown:
            raise ConfigError(f"multilevel {name}: unknown keys {unknown}")
        for k in ("constellation", "cells", "levels"):
            if k not in obj:
                raise ConfigError(f"multilevel {name}: needs {k!r}")
        c = obj["constellation"]
        c = load(c) if isinstance(c, str) else load(c["name"], **c.get("params", {}))
        m = Multilevel(c, obj["cells"], obj["levels"], obj.get("iterations", 0), obj.get("order"))
        m.name = name
        return m

def _config_keys():
    from .._config import DEFINITION_KEYS
    return DEFINITION_KEYS
