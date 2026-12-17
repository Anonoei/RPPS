import numpy as np

from .modulation import Modulation
from ..base import Mod, dtype
from ..base.types import Category, Rep
from .. import _strings
_s = _strings.of(__name__)

class Turn(Modulation):
    """Symbols turned by a phase that repeats: symbol k by `degrees[k % len(degrees)]`

        syms = bits * constellation * Turn([45, 0])        # even symbols a quarter-quadrant on
        bits = syms / Turn([45, 0]) / constellation

    A constellation that alternates between two sets of points (pi/4-QPSK sent as the points on the axes and, the next symbol,
    those at 45 degrees) is the plain constellation and this: the standard's absolute labelling is kept, with no phase
    change coded (`Differential` is the one that codes it). Receiving turns each symbol back by the same angle, so the
    symbols the constellation then reads are on its own points; the weights and magnitudes pass through.

    Which symbol is the first is the stream's: the count starts at the stream's first symbol and goes on across blocks (the
    stream's state), so the symbol the pattern starts at has to be the first the step sees: a profile whose
    stream starts earlier (a ramp, a lead-in) says so with `offset`, symbols before the pattern starts (the count
    starts at -offset). A negative count counts like a positive one, round the pattern.
    """
    name = "Turn"

    def __init__(self, degrees, offset=0):
        deg = [degrees] if isinstance(degrees, (int, float)) else list(degrees)
        if not deg or not all(isinstance(d, (int, float, np.integer, np.floating)) for d in deg):
            raise ValueError(_s.turn_degrees_are_one_number_or(degrees=degrees))
        self.degrees = [float(d) for d in deg]
        self.offset = int(offset)
        self._rot = np.exp(1j*np.deg2rad(self.degrees))

    def takes(self, encode):
        return {Rep.SYMBOLS}

    def pos_rate(self, decode):
        return 1.0

    def _turned(self, data, sign):
        ctx = dict(data.ctx)
        x = np.asarray(data.data)
        key = (self, "pos")
        k0 = ctx.get(key, -self.offset)
        if len(x):
            r = self._rot[(k0 + np.arange(len(x))) % len(self._rot)]
            y = (x.astype(np.complex128)*(r if sign > 0 else np.conj(r))).astype(np.complex64)
        else:
            y = x.astype(np.complex64)
        ctx[key] = k0 + len(x)
        return data.derive(y, Category.SYMBOL, dtype.SYMBOLS, Mod, ctx)

    def encode(self, data):
        return self._turned(data, +1)

    def decode(self, data):
        return self._turned(data, -1)
