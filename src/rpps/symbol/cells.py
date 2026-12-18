"""Operators that move whole symbols (cells) about: cell and time interleaving, and a rotated constellation's cyclic delay

Both are symbols -> symbols, work on whole blocks, and carry the symbols' reliability weights (Data.weights) with them.
"""
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import _strings
from ..base import Mod, dtype
from ..base.control import anchor, of
from ..base.rpps import FRAME, STREAM, align_weighted
from ..base.types import Category, Rep
from ..errors import ConfigError
from .modulation import Modulation

_s = _strings.of(__name__)

class _Cells(Modulation):
    """Symbols in, symbols out, `width` at a time; a frame start (`mark_frame`) drops what the frame before left of a
    block"""
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    SCOPE = FRAME
    ENCODE_GIVES, DECODE_GIVES = Rep.SYMBOLS, Rep.SYMBOLS
    _restart = False
    restarts = True # What it carries begins again at a frame start
    CONTROLS = {"frame": "live"}

    def control(self, frame=None):
        """A profile's change: a frame starts here (`mark_frame`)"""
        if frame is not None:
            self.mark_frame()

    def takes(self, encode):
        return {Rep.SYMBOLS}

    def pos_rate(self, decode):
        return 1.0

    def mark_frame(self):
        """A frame starts here: a block never spans two"""
        self._restart = True

    def encode(self, data):
        return self._run(data, True)

    def decode(self, data):
        return self._run(data, False)

    def _run(self, data, enc):
        ctx = dict(data.ctx)
        if self._restart:
            self._restart = False
            held = ctx.pop((self, enc), None)
            ctx.pop((self, enc, "weights"), None)
            if self.restarts:
                ctx.pop((self, enc, "state"), None)
            if held is not None and len(held):
                of(data.meta.stream).reports.append({"what": "cut short", "step": self.name, "items": int(len(held)),
                                                     "at": int(data.meta.pos)})
            anchor(data.meta, self, data.meta.pos, 0)
        x, w = align_weighted(ctx, (self, enc), data, self.width, pad=enc, log=self.log)
        y, w = self._move(x, w, ctx, enc)
        out = data.derive(np.asarray(y, dtype=np.complex64), Category.SYMBOL, dtype.SYMBOLS, Mod, ctx, rep=Rep.SYMBOLS)
        out.weights = w
        return out

    def _move(self, x, w, ctx, enc):
        """(symbols, weights or None) of whole blocks"""
        raise NotImplementedError()

class Interleave(_Cells):
    """An interleaver definition (config/interleave) on symbols: a cell interleaver, a time interleaver

        cells = symbols * rp.symbol.Interleave("block/dvbt2_cell", ncells=8100, blocks=3)     # then
        symbols = cells / rp.symbol.Interleave("block/dvbt2_cell", ncells=8100, blocks=3)     # undoes it

    One item of the definition is `symbol` cells (1). A block interleaver works block by block; a shifted one counts its
    blocks, beginning again at a frame start (`mark_frame`); a convolutional one ("forney", with its delays) carries its
    delay lines along the stream, and the first cells it gives deinterleaving, its start-up, are zeros, erased in the
    weights once the data has any. Several in turn make a longer one (a block permutation, then delays).
    code: the definition's reference ("block/..", "interleave/block/.."), or a loaded `rp.code.Interleaver`; args: its
    parameters
    """
    name = "Interleave"

    def __init__(self, code, **args):
        super().__init__()
        from ..code import serial
        from ..code.coding import Interleaver
        if isinstance(code, str):
            ref = code if code.startswith("interleave/") else f"interleave/{code}"
            code = serial.load(ref, **args)
        elif args:
            raise ConfigError(_s.symbol_interleave_arguments_are_a_definition())
        if not isinstance(code, Interleaver):
            raise ConfigError(_s.symbol_interleave_an_interleaver_definition_not(code=code))
        self.impl = code.encoder
        self.ref = str(code.name)
        block = getattr(self.impl, "block_bits", None)
        self.carries = block is None
        self.convolutional = hasattr(self.impl, "I")
        self.width = self.impl.I if self.convolutional else (block or self.impl.width)
        self.restarts = getattr(self.impl, "restarts", False)
        self.SCOPE = STREAM if self.carries else FRAME # (delay lines, or a block count)

    def __str__(self):
        return f"Interleave:{self.ref}"

    def _apply(self, x, state, enc):
        call = self.impl.encode if enc else self.impl.decode
        if self.convolutional:
            return call(x, symbols=True, state=state)
        return call(x, state=state) if self.carries else call(x)

    def _move(self, x, w, ctx, enc):
        if not len(x):
            return x, w
        key = (self, enc, "state")
        old = ctx.get(key) or {"cells": {}, "weights": ({}, {}), "weighed": 0}
        st = {"cells": dict(old["cells"]), "weights": tuple(dict(s) for s in old["weights"]), "weighed": old["weighed"]}
        y = self._apply(x, st["cells"], enc)
        out = None
        if w is not None:
            st["weighed"] = max(st["weighed"], np.ndim(w)) # 1: one a symbol seen, 2: one a dimension
        if self.carries or w is not None:
            # A carrying interleaver's weights go through delay lines of their own, kept from the first block on, so
            # they stay beside their symbols when weights first appear later
            full = np.ones((len(x), 2), dtype=np.float32)
            if w is not None:
                full[:] = w if np.ndim(w) == 2 else np.asarray(w)[:, None]
            cols = [self._apply(full[:, c], st["weights"][c], enc) for c in range(2)]
            if st["weighed"]:
                out = np.stack(cols, axis=1) if st["weighed"] == 2 else cols[0]
        if self.carries:
            ctx[key] = st
        return y, out

class Take(_Cells):
    """Some cells of every block: of each `every` units of `unit` cells, units `first` to `first + count - 1` (a layer's
    segments of every OFDM symbol)

        layer = cells / rp.symbol.Take(13, first=1, count=12, unit=96)

    With their weights. Encoding puts them back in their place, the other cells zeros. `first` and `count` can be
    controlled (a header says where a layer is): a frame start."""
    name = "Take"
    CONTROLS = {"first": "live", "count": "live"}

    def __init__(self, every, first=0, count=None, unit=1):
        super().__init__()
        self.every, self.unit = int(every), int(unit)
        self.first, self.count = int(first), int(self.every - first if count is None else count)
        self._check(self.first, self.count)
        self.width = self.every*self.unit

    def __str__(self):
        return f"Take:{self.first}+{self.count}/{self.every}"

    def _check(self, first, count):
        if self.unit < 1 or first < 0 or count < 1 or first + count > self.every:
            raise ConfigError(_s.take_units_to_of_of_cells(first=first, first_count=first + count - 1, every=self.every, unit=self.unit))

    def control(self, first=None, count=None):
        first = self.first if first is None else int(first)
        count = self.count if count is None else int(count)
        self._check(first, count)
        self.first, self.count = first, count
        self.mark_frame()

    def pos_rate(self, decode):
        return self.count/self.every if decode else self.every/self.count

    def encode(self, data):
        self.width = self.count*self.unit
        return super().encode(data)

    def decode(self, data):
        self.width = self.every*self.unit
        return super().decode(data)

    def _move(self, x, w, ctx, enc):
        a, n = self.first*self.unit, self.count*self.unit
        total = self.every*self.unit
        if enc:
            y = np.zeros((len(x)//n, total), np.complex64)
            y[:, a:a + n] = x.reshape(-1, n)
            if w is not None:
                full = np.zeros((len(y), total, *w.shape[1:]), np.float32)
                full[:, a:a + n] = w.reshape(-1, n, *w.shape[1:])
                w = full.reshape(-1, *w.shape[1:])
            return y.reshape(-1), w
        at = (np.arange(len(x)//total)[:, None]*total + np.arange(a, a + n)).reshape(-1)
        return x[at], None if w is None else w[at]

class FrameOrder(_Cells):
    """A frame's data cells in the order a resource map's `frame_rank` gives (rpps.symbol.resource): the cells `Carriers`
    gives symbol after symbol, put in the order a standard counts them (a control region's groups, time first)

        ordered = symbols / rp.symbol.FrameOrder("lte/control", **params)

    Frames are what the map's first frame of its cycle holds. Each is published as `{"cells": n}` from its first cell, for
    the steps that need to know how many there are (an interleaver's length). `say` names parameters of the map to publish
    with it (a PDSCH's bits a symbol, which a frame's size in bits follows). A map with no `frame_rank` leaves the cells as
    they come, and the step still counts them. Encoding puts them back symbol after symbol, for `Carriers`; weights go with
    their symbols"""
    BATCH = "moves" # (rpps.profile.batch)
    SAYS_BY_LENGTH = True # what it publishes depends on how much it is given, not on what (rpps.profile.compiled)
    name = "FrameOrder"

    def __init__(self, map, say=(), **params):
        super().__init__()
        from .resource import load_map
        self.map = load_map(map, **params)
        absent = [k for k in say if k not in self.map.params]
        if absent:
            raise ConfigError(_s.frameorder_map_has_no_parameter_to(map_name=self.map.name, absent=absent, sorted_map_params=sorted(self.map.params)))
        self.says = {k: self.map.params[k] for k in say}
        if not self.map.frame:
            raise ConfigError(_s.frameorder_map_has_no_frames(map_name=self.map.name))
        order = self.map.frame_order()
        if order is None: # (no group has a frame_rank: the cells stay as they come, and the step still counts them)
            order = np.arange(self.map.data_cells(0, self.map.frame))
        self.order, self.width = order, max(len(order), 1) # (a map with no cells in its frame, no allocation: nothing comes)

    def __str__(self):
        return f"FrameOrder:{self.map.name}"

    def encode(self, data):
        if not len(self.order):
            return data.derive(np.zeros(0, np.complex64), Category.SYMBOL, dtype.SYMBOLS, Mod, dict(data.ctx), rep=Rep.SYMBOLS)
        return super().encode(data)

    def decode(self, data):
        from ..base.control import publish
        if not len(self.order):
            return data.derive(np.zeros(0, np.complex64), Category.SYMBOL, dtype.SYMBOLS, Mod, dict(data.ctx), rep=Rep.SYMBOLS)
        held = len(data.ctx.get((self, False), ()))
        out = super().decode(data)
        for j in range(len(out)//self.width):
            publish(data.meta, self, {"cells": self.width, **self.says}, at=data.meta.pos - held + j*self.width, out=j*self.width)
        return out

    def _move(self, x, w, ctx, enc):
        n = len(x)//self.width*self.width
        order = np.argsort(self.order) if enc else self.order
        at = (np.arange(n).reshape(-1, self.width)[:, order]).reshape(-1)
        return x[at], None if w is None else w[at]

class QDelay(_Cells):
    """The cyclic Q delay of a rotated constellation: in each block of `length` symbols, Q goes `delay` symbols later

        tx: out[q] = I[q] + j Q[q - delay]          rx: out[q] = I[q] + j Q[q + delay]       (indices modulo length)

    With the constellation turned so that either of I and Q alone tells the points apart, a symbol lost to a fade leaves
    each point half known instead of one unknown. Decoding gives each symbol back both halves, and, from weights, a weight
    per dimension (Data.weights becomes (n, 2): each half keeps the reliability of the symbol that carried it; 0 erases),
    which the demapper uses in two dimensions. The rotation itself is the constellation's
    (`rp.symbol.load("qam/dvbt2_16qam", rotated=True)`).
    """
    name = "QDelay"
    CONTROLS = {"frame": "live", "length": "restart", "delay": "restart"}

    def __init__(self, length, delay=1):
        super().__init__()
        self.length, self.delay = int(length), int(delay)
        if self.length < 1:
            raise ConfigError(_s.qdelay_a_block_of_symbols(length=length))
        self.width = self.length

    def __str__(self):
        return f"QDelay:{self.length}:{self.delay}"

    def _move(self, x, w, ctx, enc):
        k = self.delay if enc else -self.delay
        y = np.asarray(x, dtype=np.complex64).reshape(-1, self.length).copy()
        y.imag = np.roll(y.imag, k, axis=1)
        if w is not None:
            w = np.asarray(w, dtype=np.float32)
            w = np.repeat(w[:, None], 2, axis=1) if w.ndim == 1 else w.copy()
            w = w.reshape(-1, self.length, 2)
            w[:, :, 1] = np.roll(w[:, :, 1], k, axis=1)
            w = w.reshape(-1, 2)
        return y.reshape(-1), w
