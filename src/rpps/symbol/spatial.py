"""Joint detection of spatially multiplexed layers: the demapper that searches every combination of symbols"""
import numpy as np

from .. import _strings
from ..base import Mod, dtype
from ..base.rpps import align
from ..base.types import Category, Rep
from ..errors import StreamError
from .layers import load_layers
from .modulation import Modulation

_s = _strings.of(__name__)

class SpatialDemap(Modulation):
    """Max-log maximum likelihood demapping of spatial multiplexing: received (n, R) -> the layers' bits as LLRs

        ports = bits * rp.symbol.SpatialDemap(qam, 2)                     # mapped and split into 2 layers: (m, 2)
        llr = rx / rp.symbol.SpatialDemap(qam, 2, noise=sigma2)           # rx (n, R) with rx.csi (n, R, 2)

    Each item's LLR of a bit is (min over the combinations with the bit 1 - min over those with 0) of |y - H s|^2, over
    `noise`. Every combination of the layers' points is tried, so for small sizes: points^layers at most `LIMIT`. It
    needs no inverse of H: receive channels may be fewer than layers, and full receive diversity remains (a linear
    equalizer, `rp.sync.SpatialEqualizer`, has the order R - L + 1).

    constellation: the layers' points. layers: how many, or a layer map (`rp.symbol.load_layers`): the bits come out in
    the order of the symbols before layer mapping. noise: E|n|^2 on one receive channel (None: 1, an unscaled metric:
    hard decisions and min-sum or Viterbi decoding do not depend on it)."""
    name = "SpatialDemap"
    LIMIT = 1 << 16
    CHUNK = 1 << 16 # Metrics at a time (in cache)

    def __init__(self, constellation, layers=2, noise=None):
        super().__init__()
        self.constellation = constellation
        self.map = load_layers("round_robin", layers=layers) if isinstance(layers, int) else load_layers(layers)
        self.noise = 1.0 if noise is None else float(noise)
        M, L = len(constellation.points), self.map.layers
        if M**L > self.LIMIT:
            raise ValueError(_s.spatialdemap_combinations_more_than_use_rp(m=M, l=L, limit=self.LIMIT))
        self.bps = constellation.bits_per_symbol
        self._table = None

    def __str__(self):
        return f"SpatialDemap({self.constellation.name}, {self.map.layers})"

    def takes(self, encode):
        return {Rep.CHANNEL, Rep.DATA} if encode else {Rep.SYMBOLS}

    def pos_rate(self, decode):
        r = self.map.layers*self.bps
        return float(r) if decode else 1/r

    def encode(self, data):
        ctx = dict(data.ctx)
        m = self.map
        bits = align(ctx, (self, True), data.bits(), m.period*self.bps, pad=True)
        syms = self.constellation.modulate(bits) if len(bits) else np.zeros(0, np.complex64)
        y = m.split(syms)
        return data.derive(y[:, 0] if m.layers == 1 else y, Category.SYMBOL, dtype.SYMBOLS, Mod, ctx)

    def _combinations(self):
        """(points of each combination (C, L), the first layer's slowest; each point's bits (M, bps))"""
        if self._table is None:
            M, L = len(self.constellation.points), self.map.layers
            index = np.stack(np.unravel_index(np.arange(M**L), (M,)*L), axis=1)
            self._table = (np.asarray(self.constellation.points, np.complex64)[index],
                           self.constellation.labels().astype(bool))
        return self._table

    def decode(self, data):
        m, bps = self.map, self.bps
        L = m.layers
        ctx = dict(data.ctx)
        x = np.asarray(data.data)
        if data.csi is None and len(x):
            raise StreamError(_s.spatial_needs_the_channel_of_each_item(value=self))
        held = ctx.pop((self, False), None)
        y = x[:, None] if x.ndim == 1 else x
        H = data.csi if len(x) else np.zeros((0, y.shape[1], L), np.complex64)
        if held is not None:
            y, H = np.concatenate((held[0], y)), np.concatenate((held[1], H))
        n = len(y)//m.rows*m.rows
        if n < len(y) and not data.flush:
            ctx[(self, False)] = (y[n:], H[n:])
        y, H = y[:n], H[:n]
        if n and (H.ndim != 3 or H.shape[1:] != (y.shape[1], L)):
            raise StreamError(_s.the_channel_is_n_receive_layers(value=self, y_shape=y.shape[1], l=L, h_shape=H.shape))
        points, bits = self._combinations()
        M = len(self.constellation.points)
        llr = np.empty((n, L*bps), np.float32)
        step = max(1, self.CHUNK//len(points))
        for a in range(0, n, step):
            e = y[a:a + step, :, None] - H[a:a + step] @ points.T # (items, R, combinations)
            d = np.sum(e.real**2 + e.imag**2, axis=1).reshape((-1,) + (M,)*L)
            for l in range(L): # The best of each point of the layer, whatever the others send; then of each bit's points
                best = d.min(axis=tuple(j + 1 for j in range(L) if j != l)) if L > 1 else d
                for b in range(bps):
                    one = bits[:, b]
                    llr[a:a + step, l*bps + b] = (best[:, one].min(axis=1) - best[:, ~one].min(axis=1))/self.noise
        out = m.join(llr.reshape(n, L, bps)).reshape(-1) if n else llr.reshape(-1)
        return data.derive(out, Category.SYMBOL, dtype.LLR, Mod, ctx, rep=Rep.CHANNEL)
