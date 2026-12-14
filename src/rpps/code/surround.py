"""A transmission's known bits before its first frame and after its last: a preamble and an end-of-transmission word

    sent = bits * rp.code.Surround(lead, tail)    # transmit: the lead, the bits, and the tail at the stream's end (flush)
    bits = sent / rp.code.Surround(lead, tail)    # receive: the lead's bits taken off the start, the tail's off the end

M17 starts each transmission with 192 symbols of +3, -3 and ends it with its EOT word 24 times; a radio's preamble lets
the receiver settle, and its end word says the carrier is going. They sit among channel bits, before the symbols are
mapped, outside any frame (not scrambled, not interleaved). In a profile it is a transmit-only step: the receiver's
frame sync finds the frames between them, so on receive it does nothing:

    {"code": "surround", "lead": {"word": "0x77", "bits": 8, "repeat": 48},
                         "tail": {"sequence": "m17_eot", "repeat": 24}}

Each of `lead` and `tail` is a word (`word` + `bits`, or a `sequence` of type word) sent `repeat` times (default 1).
"""
import numpy as np

from ..base import Mod, Digital, dtype
from ..base.rpps import Pipe
from ..base.types import Category, Rep


class Surround(Pipe):
    CATEGORY = Category.CODE

    def __init__(self, lead=None, tail=None):
        self.lead = np.zeros(0, bool) if lead is None else np.asarray(lead).astype(bool).reshape(-1)
        self.tail = np.zeros(0, bool) if tail is None else np.asarray(tail).astype(bool).reshape(-1)

    def __str__(self):
        return f"Surround({len(self.lead)}, {len(self.tail)})"

    def takes(self, encode):
        return {Rep.CHANNEL}

    def pos_rate(self, decode):
        return 1.0

    def encode(self, data):
        ctx = dict(data.ctx)
        key = (self, "tx")
        x = np.asarray(data.bits()).astype(bool).reshape(-1)
        if not ctx.get(key):
            ctx[key] = True
            x = np.concatenate((self.lead, x))
        if data.flush:
            x = np.concatenate((x, self.tail))
        return data.derive(x, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.CHANNEL)

    def decode(self, data):
        ctx = dict(data.ctx)
        soft = isinstance(data, Mod) and data.is_soft
        x = np.asarray(data.data, dtype=np.float64) if soft else np.asarray(data.bits()).astype(bool)
        x = x.reshape(-1)
        skip = ctx.get((self, "skip"), len(self.lead))
        cut = min(skip, len(x))
        ctx[(self, "skip")] = skip - cut
        held = ctx.get((self, "held"))
        x = x[cut:] if held is None else np.concatenate((held, x[cut:]))
        n = len(self.tail)
        y, ctx[(self, "held")] = (x[:max(0, len(x) - n)], x[max(0, len(x) - n):])
        if data.flush:
            ctx[(self, "held")] = None
        if soft:
            return data.derive(y.astype(dtype.LLR.dtype), self.CATEGORY, dtype.LLR, Mod, ctx, rep=Rep.CHANNEL)
        return data.derive(y, self.CATEGORY, dtype.BITS, Digital, ctx, rep=Rep.CHANNEL)
