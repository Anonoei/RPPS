"""N trellis encoders taking the symbols in turn (trellis code interleaving), and their decoders side by side

    tcm = rp.code.Commutator(rp.code.load("block/trellis/atsc_8vsb"), ways=12, period=828, advance=4, unit=4)
    amplitudes = bits * tcm          # transmit: the bytes dealt to 12 encoders, their symbols interleaved
    bits = soft / tcm                # receive: 12 Viterbi decoders, each on its own symbols

A long error burst then reaches each decoder as scattered errors, and each trellis step is `ways` symbols long in time.

**Which encoder sends symbol t** (symbols counted from the start of the stream): t modulo `ways`, moved on by `advance` at
every `period` symbols (a segment boundary the multiplexer skips over): way(t) = (t % ways + advance*(t // period)) % ways.
`period` is a multiple of `ways`, so every encoder gets as many symbols in each period.

**Which bits it sends**: each encoder takes its input `unit` steps at a time (a byte of 2-bit steps: unit 4), and the units
of the input stream are dealt in the order their first symbols are sent: unit number b goes to the encoder that is first
to start a new unit after b units have started. A unit stays with its encoder across period boundaries.

The pattern comes round after `cycle` symbols (the fewest whole periods after which both the encoders' turn and their
units are back where they started): bits go in, and come out, a cycle at a time, so a cycle starts where the stream does
(a framing step before it gives whole frames that hold whole cycles). A stream's last, unfinished cycle is padded with
zeros on transmit and dropped on receive.

The decoder keeps its encoders' states running from cycle to cycle, so it decodes in windows: each cycle's steps with
`depth` steps before and after them (the paths have merged well before that), all encoders of all the cycles in hand in
one batch (`decode_batch`, the C++ kernel). A cycle therefore comes out once the next is in (a flush ends it). Windows
are the cycle's, so the output does not depend on how the stream is cut. Input: what the code decodes, amplitudes for a
code with `symbols` (their real part), else LLRs or hard bits.
"""
import copy

import numpy as np

from .. import _config
from ..base import Digital, Mod, dtype
from ..base.rpps import Pipe, align, FLUSH
from ..base.types import Category, Rep
from ..errors import ConfigError

class Commutator(Pipe):
    CATEGORY = Category.CODE

    def __init__(self, code, ways, period=None, advance=0, unit=1, depth=64):
        """code: a trellis code given as a state machine (rp.code.load, or its name: "block/trellis/..."), without tail
        or length. ways: encoders. period: symbols between `advance`s (None: no advance). unit: steps an encoder takes of
        the input at a time. depth: steps the decoders look back and ahead beyond a cycle"""
        if isinstance(code, str):
            from .serial import load
            code = load(code)
        fsm = getattr(code, "decoder", code)
        if not hasattr(fsm, "encode_ways"):
            raise ConfigError(f"Commutator: {type(fsm).__name__} is not a state machine code (type \"fsm\")")
        if fsm.tail or fsm.length is not None:
            raise ConfigError("Commutator: the encoders run on: a code without `tail` and `length`")
        ways, advance, unit = int(ways), int(advance), int(unit)
        period = ways if period is None else int(period)
        if ways < 1 or unit < 1 or depth < 0 or period < 1 or period % ways:
            raise ConfigError(f"Commutator: ways and unit at least 1, a period that is a multiple of ways (got {ways}, "
                              f"{unit}, {period})")
        self.fsm, self.ways, self.period, self.advance, self.unit, self.depth = fsm, ways, period, advance, unit, int(depth)
        each = period//ways # Steps an encoder takes a period
        periods = int(np.lcm(ways//np.gcd(ways, advance % ways or ways), unit//np.gcd(unit, each)))
        self.cycle = periods*period      # Symbols (trellis steps) a pattern cycle
        self.steps = self.cycle//ways    # of them each encoder's
        if self.depth > self.steps:
            raise ConfigError(f"Commutator: depth {depth} is longer than an encoder's {self.steps} steps of a cycle")
        t = np.arange(self.cycle)
        way = (t % ways + advance*(t//period)) % ways
        order = np.argsort(way, kind="stable")             # The steps of encoder 0 in time order, then of encoder 1...
        self.position = order.reshape(ways, self.steps)    # position[w, j]: the symbol that is encoder w's j-th step
        first = self.position[:, ::unit]                   # (ways, units): where each unit starts
        number = np.empty(first.size, np.int64)
        number[np.argsort(first.reshape(-1))] = np.arange(first.size) # The input's unit order
        bits = unit*fsm.k
        # gather[w, i]: which bit of a cycle's input is bit i of encoder w's stream
        self.gather = (number.reshape(first.shape)[:, :, None]*bits + np.arange(bits)).reshape(ways, -1)
        self.bits = self.cycle*fsm.k                       # Input bits a cycle
        self.items = self.cycle*fsm.per                    # Sent items (amplitudes, or bits) a cycle
        self._free = copy.copy(fsm)                        # The windows after a stream's first start in any state
        self._free.start = self._free.end = None

    def __str__(self):
        return f"Commutator({self.ways} x {type(self.fsm).__name__})"

    def takes(self, encode):
        if encode:
            return {Rep.DATA, Rep.CHANNEL}
        return {Rep.SYMBOLS} if self.fsm.levels is not None else {Rep.CHANNEL, Rep.DATA}

    def pos_rate(self, decode):
        r = self.bits/self.items
        return r if decode else 1/r

    # ---- transmit

    def encode(self, data):
        ctx = dict(data.ctx)
        x = align(ctx, (self, "tx"), np.asarray(data.bits()).astype(bool), self.bits, pad=True)
        n = len(x)//self.bits
        states = ctx.get((self, "state"))
        if states is None:
            states = np.full(self.ways, self.fsm.start or 0)
        per = self.fsm.per
        out = []
        for c in x.reshape(n, self.bits):
            sent, states = self.fsm.encode_ways(c[self.gather], states)
            y = np.empty((self.cycle, per), sent.dtype)
            y[self.position] = sent.reshape(self.ways, self.steps, per)
            out.append(y.reshape(-1))
        ctx[(self, "state")] = states
        if self.fsm.levels is None:
            y = np.concatenate(out) if out else np.zeros(0, bool)
            return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.CHANNEL)
        y = np.concatenate(out) if out else np.zeros(0)
        return data.derive(y.astype(np.complex64), self.CATEGORY, dtype.SYMBOLS, Mod, ctx, rep=Rep.SYMBOLS)

    # ---- receive

    def decode(self, data):
        ctx = dict(data.ctx)
        per, W, J = self.fsm.per, self.ways, self.steps
        if self.fsm.levels is not None:
            x = np.asarray(data.data)
            x = x if self.fsm.dims == 2 else x.real.astype(np.float64)
        else:
            x = data.get_soft() if isinstance(data, Mod) and data.is_soft else 1.0 - 2.0*np.asarray(data.bits(), np.float64)
        x = align(ctx, (self, "rx"), x, self.items, pad=False)
        n = len(x)//self.items
        # held: the encoders' own streams from `back` steps before the next cycle to decode
        held, back = ctx.get((self, "held"), (np.zeros((W, 0), x.dtype), 0))
        if n:
            c = x.reshape(n, self.cycle, per)[:, self.position] # (n, ways, steps, per)
            held = np.concatenate((held, c.transpose(1, 0, 2, 3).reshape(W, -1)), axis=1)
        first = not ctx.get((self, "begun"), False)
        flush = bool(ctx.get(FLUSH))
        D = self.depth
        have = held.shape[1]//per - back # Steps in from the next cycle's first
        ready = have//J if flush else max(have - D, 0)//J
        out = np.empty((ready, self.bits), bool)
        windows = {} # (steps before, steps after) -> cycles: windows of one length decode in one batch
        for i in range(ready):
            before = back if i == 0 else D
            after = min(D, have - (i + 1)*J)
            windows.setdefault((before, after, first and i == 0), []).append(i)
        for (before, after, start), cycles in windows.items():
            rows = np.concatenate([held[:, (back + i*J - before)*per:(back + (i + 1)*J + after)*per] for i in cycles])
            fsm = self.fsm if start else self._free
            soft = None if fsm.levels is not None else True
            u = fsm.decode_batch(rows, soft)[:, before*fsm.k:(before + J)*fsm.k]
            u = u.reshape(len(cycles), W, -1)
            got = np.empty((len(cycles), self.bits), bool)
            got[:, self.gather] = u
            out[cycles] = got
        if ready:
            keep = min(D, back + ready*J)
            held = held[:, (back + ready*J - keep)*per:]
            back = keep
            ctx[(self, "begun")] = True
        ctx[(self, "held")] = (held, back)
        if flush:
            ctx.pop((self, "held"), None)
            ctx.pop((self, "begun"), None)
        return data.derive(out.reshape(-1), self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.DATA)
