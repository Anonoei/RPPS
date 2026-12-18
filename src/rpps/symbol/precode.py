"""DFT spreading (transform precoding) of OFDM data: SC-FDMA and DFT-s-OFDM, the uplinks of LTE and NR"""
import numpy as np

from .. import _strings
from ..base import Mod, dtype
from ..base.rpps import FLUSH, align_weighted
from ..base.types import Category, Rep
from ..errors import StreamError
from ..math.fft import fft, ifft
from .modulation import Modulation

_s = _strings.of(__name__)

class DFTSpread(Modulation):
    r"""Blocks of `size` data symbols <-> their unitary DFT, the values `Carriers` then puts on `size` carriers

        spread = rp.symbol.DFTSpread(48)                                    # the map's data cells a symbol
        wave = bits * qam * spread * carriers + rp.wave.OFDMTx(**carriers.map.timing())
        bits_back = wave + rp.wave.OFDMRx(**carriers.map.timing()) + eq / carriers / spread / qam

    Each OFDM symbol then carries one single-carrier block: the envelope varies less than OFDM's, which is why uplinks
    use it. Pilot cells are the map's and are not spread. In a profile, between the constellation and the carriers:
    {"symbol": "dft", "size": 48}. size: the data cells of an OFDM symbol (3GPP's M_sc).

    ## Reliability

    Despreading mixes every carrier into every symbol, so after zero forcing each symbol of a block has the mean of the
    carriers' noise variances: its weight is the harmonic mean of theirs (Data.weights, a carrier's |H|^2). A faded
    carrier therefore costs the whole block; there is no MMSE weighting here (it needs the noise variance). Channel
    estimates for several antennas (Data.csi) are not taken: combine before despreading.

    A flush pads a last part block with zeros."""
    BATCH = "moves"
    name = "DFTSpread"

    def __init__(self, size):
        super().__init__()
        self.size = int(size)
        if self.size < 1:
            raise ValueError(_s.dftspread_size_is_the_data_symbols())

    def __str__(self):
        return f"DFTSpread:{self.size}"

    def takes(self, encode):
        return {Rep.SYMBOLS}

    def pos_rate(self, decode):
        return 1.0

    def _run(self, data, way, transform, scale):
        ctx = dict(data.ctx)
        if data.csi is not None or ctx.get((self, way, "csi")) is not None:
            raise StreamError(_s.takes_no_channel_estimates_equalize_or(value=self))
        x, w = align_weighted(ctx, (self, way), data, self.size, pad=bool(ctx.get(FLUSH)), log=self.log)
        blocks = x.reshape(-1, self.size)
        y = (transform(blocks, axis=1)*scale).astype(np.complex64).reshape(-1) if len(blocks) else x[:0]
        out = data.derive(y, Category.SYMBOL, dtype.SYMBOLS, Mod, ctx)
        if w is not None:
            if w.ndim != 1:
                raise StreamError(_s.one_weight_a_symbol(value=self))
            inv = 1/np.maximum(w.reshape(-1, self.size), 1e-12)
            out.weights = np.repeat(1/inv.mean(axis=1), self.size).astype(np.float32)
        return out

    def encode(self, data):
        return self._run(data, True, fft, 1/np.sqrt(self.size))

    def decode(self, data):
        return self._run(data, False, ifft, np.sqrt(self.size))
