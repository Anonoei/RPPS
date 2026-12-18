import numpy as np

from .. import _strings
from ..base import Mod, dtype
from ..base.control import anchor
from ..base.rpps import FLUSH, align_csi, align_weighted
from ..base.types import Category, Rep
from ..errors import StreamError
from .modulation import Modulation
from .resource import DATA, load_map

_s = _strings.of(__name__)

class Carriers(Modulation):
    """OFDM carrier allocation, the symbol-transform part of OFDM: data symbols <-> the carrier values of each OFDM symbol

        carriers = rp.symbol.Carriers("wifi/legacy_20")                     # a resource map (config/ofdm)
        wave = bits * qam * carriers + rp.wave.OFDMTx(**carriers.map.timing())   # transmit
        syms = wave + rp.wave.OFDMRx(**carriers.map.timing()) + rp.sync.PilotEqualizer(carriers.map) / carriers   # receive

    map: a resource map (`rp.symbol.ResourceMap`, `rpps.symbol.resource`): a definition's name, its dict, or the object.
    It says which cells are data, which are known and what they hold. Encoding puts the data symbols on the data cells,
    symbol by symbol, with the known values on theirs and zero on the rest: n_fft values per OFDM symbol, in FFT bin
    order. Symbols without data cells (a preamble, a null symbol) go out before the data symbol that follows them. A flush
    pads the last data symbol and, where the map has frames, completes the frame. Decoding takes the n_fft values back to
    the data symbols, with their weights (Data.weights). Equalizing them is sync's job (`rp.sync.PilotEqualizer`), and the
    FFT and cyclic prefix are the wave transform's (`rp.wave.OFDMTx`, `OFDMRx`).

    A map with "differential" cells carries changes, not points: transmitting, a data cell is the reference cell's phase
    times the data symbol (the same carrier of the symbol before, "time"; the active carrier before in the symbol,
    "frequency"); receiving, the cell times the reference's conjugate (the noncoherent detector, as
    `rp.symbol.Differential`, each symbol weighted by what arrived of both): no channel estimate is needed. The reference
    of a first data cell is a known cell (a phase reference symbol, a pilot carrier) of unit amplitude.

    Symbol 0 is the first the stream gives (frame sync starts a stream, or a burst, on a frame's first symbol)."""
    BATCH = "moves" # (rpps.profile.batch)
    name = "Carriers"
    CONTROLS = {"map": "restart"} # A header naming another map: built again, the new map's symbol 0 from there

    def __init__(self, map, **params):
        super().__init__()
        self.map = load_map(map, **params)
        total = self.map.data_cells()
        self._rate = total/(self.map.cycle_end*self.map.n_fft) # data symbols per carrier value, a cycle's mean

    def __str__(self):
        return f"Carriers:{self.map.name}"

    def takes(self, encode):
        return {Rep.SYMBOLS}

    def pos_rate(self, decode):
        if not self._rate:
            return 1.0
        return self._rate if decode else 1/self._rate

    @property
    def n_fft(self):
        return self.map.n_fft

    @property
    def data_per_symbol(self):
        return self.map.data_per_symbol

    def batch_at(self, before, n):
        """For rpps.profile.batch: where a frame of n items falls in the map's cycle after `before` frames like it, and
        the stream's state there (receiving)"""
        l = before*(n//self.map.n_fft) % self.map.cycle_end
        return l, {(self, "rx"): (l, None, 0, None)}

    # ---- transmit

    def _grid(self, l, syms, prev):
        """Symbol l's n_fft values with the data symbols `syms` on its data cells; prev: the symbol before's (differential)"""
        m = self.map
        c = m.symbol(l)
        y = c.values.copy()
        unit = lambda r: r/np.maximum(np.abs(r), 1e-12)
        if m.differential == "time":
            ref = np.zeros(len(y), complex) if prev is None else prev[m.bins]
            y[c.data] = unit(ref[c.data])*syms
        elif m.differential == "frequency":
            y[c.data] = syms
            used = np.flatnonzero(c.roles != 4) # (null cells are not references)
            data = c.roles == DATA
            for a, b in zip(used, used[1:]):
                if data[b]:
                    y[b] *= unit(y[a])
        else:
            y[c.data] = syms
        copied = m.copies(l)
        if copied is not None:
            y[copied[0]] = y[copied[1]]
        g = np.zeros(m.n_fft, np.complex64)
        g[m.bins] = y if m.turn is None else y*m.turn
        return g if m.scale == 1 else g*np.complex64(m.scale)

    def encode(self, data):
        """Data symbols -> n_fft carrier values per OFDM symbol. A partial last OFDM symbol is held, or padded when flushed"""
        ctx = dict(data.ctx)
        key = (self, True)
        x = np.asarray(data.data)
        held = ctx.pop(key, None)
        if held is not None:
            x = np.concatenate((held, x))
        flush = bool(ctx.get(FLUSH))
        m = self.map
        l, prev = ctx.get((self, "tx"), (0, None))
        out, i = [], 0
        while i < len(x):
            # The next symbol with data, and those before it that have none
            n, ahead = 0, 0
            while True:
                n = len(m.symbol(l + ahead).data)
                if n:
                    break
                ahead += 1
                if ahead > m.cycle_end:
                    raise ValueError(_s.no_symbol_of_the_map_carries(value=self))
            if len(x) - i < n and not flush:
                break
            for j in range(ahead + 1):
                c = m.symbol(l)
                syms = x[i:i + len(c.data)]
                i += len(syms)
                if len(syms) < len(c.data):
                    syms = np.concatenate((syms, np.zeros(len(c.data) - len(syms), x.dtype)))
                prev = self._grid(l, syms, prev)
                out.append(prev)
                l += 1
        if flush:
            while m.frame and l % m.frame: # The frame's other symbols
                prev = self._grid(l, np.zeros(len(m.symbol(l).data), np.complex64), prev)
                out.append(prev)
                l += 1
            ctx.pop((self, "tx"), None)
        else:
            if i < len(x):
                ctx[key] = x[i:]
            ctx[(self, "tx")] = (l, prev)
        grid = np.concatenate(out) if out else np.zeros(0, np.complex64)
        return data.derive(grid, Category.SYMBOL, dtype.SYMBOLS, Mod, ctx)

    # ---- receive

    def decode(self, data):
        """n_fft carrier values per OFDM symbol (equalized) -> the data symbols. A block of several channels (n, R), with
        its channel estimates (Data.csi), gives the data cells of each, for the multi-antenna detectors"""
        ctx = dict(data.ctx)
        m = self.map
        csi = None
        if data.csi is not None or ctx.get((self, False, "csi")) is not None:
            if m.differential:
                raise StreamError(_s.differential_cells_take_no_channel_estimates(value=self))
            if data.weights is not None:
                raise StreamError(_s.weights_and_channel_estimates_together(value=self))
            x, csi = align_csi(ctx, (self, False), data, m.n_fft, pad=False, log=self.log)
            w = None
        else:
            x, w = align_weighted(ctx, (self, False), data, m.n_fft, pad=False, log=self.log)
        grid = x.reshape(-1, m.n_fft, *x.shape[1:])
        if csi is not None:
            csi = csi.reshape(len(grid), m.n_fft, *csi.shape[1:])
        if w is not None:
            w = w.reshape(len(grid), m.n_fft, *w.shape[1:])
        l, prev, base, count = ctx.get((self, "rx"), (0, None, data.meta.pos, None))
        out, weights, known, made = [], [], [], 0
        opening = not m.frame # A map with an opening of its own (a burst's training), not one of frames: where sizes
        # keep changing (scattered pilots in frames) a position ahead would be extrapolated from whichever symbol a block
        # ended on, so the step's average rate stands
        for j, row in enumerate(grid):
            c = m.symbol(l + j)
            b = m.bins[c.data]
            if opening and len(b) != count: # Where symbols of another size begin: positions carry through exactly
                count = len(b)              # (training symbols give nothing, then data symbols so many)
                anchor(data.meta, self, base + (l + j)*m.n_fft, made, count/m.n_fft)
            made += len(b)
            if m.differential == "time":
                ref = np.zeros(len(b), complex) if prev is None else prev[b]
                out.append(row[b]*np.conj(ref))
                prev = row
            elif m.differential == "frequency":
                used = np.flatnonzero(c.roles != 4)
                before = used[np.maximum(np.searchsorted(used, c.data) - 1, 0)]
                out.append(row[b]*np.conj(row[m.bins[before]]))
            else:
                out.append(row[b])
            if csi is not None:
                known.append(csi[j][b])
            if w is not None:
                weights.append(w[j][b])
        ctx[(self, "rx")] = (l + len(grid), None if prev is None else np.array(prev), base, count)
        y = np.concatenate(out).astype(np.complex64) if out else np.zeros((0, *x.shape[1:]), np.complex64)
        res = data.derive(y, Category.SYMBOL, dtype.SYMBOLS, Mod, ctx)
        if csi is not None:
            res.csi = np.concatenate(known) if known else csi.reshape(-1, *csi.shape[2:])[:0]
        res.weights = None if w is None else (np.concatenate(weights) if weights else w.reshape(-1, *w.shape[2:])[:0])
        return res
