import numpy as np

from .. import _strings
from ..base import Mod, dtype
from ..base.rpps import align
from ..base.types import Category, Rep
from ..sequence.code import Code
from .despread import correlate
from .modulation import Modulation

_s = _strings.of(__name__)

class Spread(Modulation):
    """Direct-sequence spreading as an operator: symbols to chips and back, one sample per chip (shape and upsample them
    with the waveform stages)

        chips = syms * Spread(code)                 # one sequence (Barker, GPS C/A): every symbol times the sequence
        syms = chips / Spread(code)                 # correlate each code period

    A symbol needs a code period of chips; a partial period is held until the rest arrives. A set of sequences, one of
    which the bits pick, is `Keying`.
    """
    name = "Spread"

    def __init__(self, code: Code):
        super().__init__()
        if code.count > 1:
            raise ValueError(_s.spread_takes_one_sequence_is_a(code_name=code.name, code_count=code.count))
        self.code = code

    def __str__(self):
        return f"Spread:{self.code.name}"

    def takes(self, encode):
        """Symbols to encode, chips (symbols) to decode"""
        return {Rep.SYMBOLS}

    def pos_rate(self, decode):
        """Output items per input item (rpps.profile positions): chips per symbol, or the other way round"""
        r = 1/self.code.length
        return r if decode else 1/r

    @property
    def chips_per_symbol(self):
        return self.code.length

    def _meta(self, data, factor):
        """Rates after changing the symbol rate by `factor`: chips are one sample each"""
        m = data.meta.fork()
        m.op.Fs = data.Fs*factor
        m.op.sps = 1
        return m.fork()

    def encode(self, data):
        x = np.asarray(data.data)
        chips = self.code.spread(x).astype(np.complex64)
        return data.derive(chips, Category.SYMBOL, dtype.SYMBOLS, Mod, dict(data.ctx), self._meta(data, self.code.length))

    def decode(self, data):
        ctx = dict(data.ctx)
        N = self.code.length
        x = align(ctx, (self, False), np.asarray(data.data), N, pad=False, log=self.log)
        syms = correlate(x, self.code, 1)[:, 0] if len(x) else np.zeros(0, dtype=np.complex64)
        return data.derive(syms.astype(np.complex64), Category.SYMBOL, dtype.SYMBOLS, Mod, ctx, self._meta(data, 1/N))
