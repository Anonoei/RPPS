import numpy as np

from .code_type import CodeType, register
from .permutation import permutation
from ...errors import ConfigError
from ...base.device import bits_of, BITS
from .. import settings

PACKED = 62 # Bits a symbol is packed into one integer up to; a wider one (an interleaving unit) moves as a row of bits

@register("forney")
class forney(CodeType):
    """Forney convolutional interleaver: I branches, branch j delays by j*M symbols (deinterleaver: (I-1-j)*M)

    "delays": any delay per branch instead of "I" and "M": branch j (of len(delays)) delays by delays[j] of its own
    symbols, and the deinterleaver by max(delays) - delays[j], so together every symbol is max(delays) * I symbols late.
    A list, or {"each": "(11 - i)*17", "n": 12}

    "trim": the deinterleaver drops its start-up (`delay` symbols, which carry no data), so what comes out begins with
    the first symbol the interleaver took: codewords after it need no further alignment. Or a number of symbols to drop
    (a transmitter's delay adjustment, or the start-up with what a frame boundary is short of).
    "fill": "random" starts the interleaver's delay lines with pseudo-random symbols (the same every time), as a
    transmitter that has been running has them, rather than zeros: where a whole frame's cells come from the delay lines,
    equal cells are a spike in an OFDM symbol, not a signal. The deinterleaver is unchanged.
    Works on symbols of `symbol` bits (8: bytes; any width: an interleaving unit of 126). The first symbol must sit on branch 0 (a packet sync byte).
    The deinterleaver has a start-up of `delay` symbols ((I-1)*I*M) before it carries data.
    LLRs go through as LLRs (each symbol's bits kept together; the start-up gives 0: unknown), so the Reed-Solomon decoder
    after it gets the soft values a soft-output inner decoder gives, for its erasures.
    """
    soft = True
    remember = False # (LLRs moved about: nothing to keep a search from doing again)
    @classmethod
    def from_config(cls, log, obj):
        if "delays" in obj:
            if "I" in obj or "M" in obj:
                raise ValueError("forney: \"delays\" (one per branch), or \"I\" and \"M\", not both")
            return cls(log, symbol=obj.get("symbol", 8), delays=obj["delays"], trim=obj.get("trim", False), fill=obj.get("fill"))
        if not ("I" in obj and "M" in obj):
            raise ConfigError("forney: needs 'delays' (one per branch), or 'I' and 'M'")
        return cls(log, obj["I"], obj["M"], obj.get("symbol", 8), trim=obj.get("trim", False), fill=obj.get("fill"))

    def __init__(self, log, I=12, M=17, symbol=8, delays=None, trim=False, fill=None):
        super().__init__(log, None, 1, 1)
        if fill not in (None, "random"):
            raise ValueError(f"forney: fill is \"random\" or left out (zeros), not {fill!r}")
        self.fill = fill
        if delays is None:
            self.M = M
            delays = [j*M for j in range(I)]
        else: # (any delays: no one increment, so no M)
            delays = [int(d) for d in delays]
            if not delays or min(delays) < 0:
                raise ValueError(f"forney: delays of 0 or more, one per branch, not {delays}")
            I = len(delays)
        self.I, self.symbol = I, symbol
        self.width = I*symbol                # Bits (items of a row) taken together: whole rows of I symbols
        self.delays = delays
        top = max(delays)
        self._undo = [top - d for d in delays] # The deinterleaver's
        self.delay = top*I # Symbols of start-up delay of interleaver + deinterleaver together
        self.trim = self.delay if trim is True else int(trim) # Symbols the deinterleaver drops at its start
        if self.trim < 0:
            raise ValueError(f"forney: trim is true or a number of symbols, 0 or more, not {trim!r}")

    def _to_symbols(self, bits):
        bits = np.asarray(bits).astype(np.uint8)
        bits = bits[:len(bits)//self.symbol*self.symbol]
        return (bits.reshape(-1, self.symbol) * (1 << np.arange(self.symbol-1, -1, -1))).sum(axis=1)

    def _to_bits(self, sym):
        return ((np.asarray(sym)[:, None] >> np.arange(self.symbol-1, -1, -1)) & 1).astype(bool).reshape(-1)

    def _line(self, shape, sym, rev, seed):
        """A delay line before anything has gone in: zeros, or (the interleaver's, with `fill`) pseudo-random symbols"""
        if self.fill is None or rev:
            return np.zeros(shape, dtype=sym.dtype)
        # (a row of a symbol's bits, or the symbol as a number)
        top = 2 if sym.ndim > 1 or self.symbol == 1 else 1 << self.symbol
        return np.random.default_rng(seed).integers(0, top, shape).astype(sym.dtype)

    def _run(self, sym, rev, state=None):
        """state: a dict holding each branch's delay line between calls (sym must then start on branch 0, hold whole rows of I)"""
        out = np.zeros_like(sym)
        if self.I >= settings.interleave.GROUPED and len(sym) % self.I == 0:
            return self._run_grouped(sym, out, rev, state)
        for j in range(self.I):
            x = sym[j::self.I]
            d = self._undo[j] if rev else self.delays[j]
            if state is None: # (nothing carried over: the delay's zeros are `out`'s own, the rest is copied once)
                if d < len(x):
                    out[j + d*self.I::self.I] = x[:len(x) - d]
                continue
            line = state.get((rev, j))
            if line is None:
                line = self._line((d,) + sym.shape[1:], sym, rev, j) # (rows of LLRs: a symbol's bits)
            both = np.concatenate((line, x))
            out[j::self.I] = both[:len(x)]
            state[(rev, j)] = both[len(x):]
        return out

    def _run_grouped(self, sym, out, rev, state):
        """Many branches with few delays (a time interleaver of a whole frame): the branches of one delay moved together,
        row by row of I symbols"""
        rows = sym.reshape((-1, self.I) + sym.shape[1:])
        done = out.reshape(rows.shape)
        delays = np.asarray(self._undo if rev else self.delays)
        for d in np.unique(delays):
            cols = np.flatnonzero(delays == d)
            x = rows[:, cols]
            line = state.get((rev, "rows", int(d))) if state is not None else None
            if line is None:
                line = self._line((d,) + x.shape[1:], sym, rev, int(d))
            both = np.concatenate((line, x))
            done[:, cols] = both[:len(x)]
            if state is not None:
                state[(rev, "rows", int(d))] = both[len(x):]
        return out

    def _apply(self, bits, symbols, state, rev):
        x = np.asarray(bits)
        if not symbols and (x.dtype.kind == "f" or self.symbol > PACKED): # A symbol's bits (LLRs) as one row, moved together
            rows = x[:len(x)//self.symbol*self.symbol].reshape(-1, self.symbol)
            return self._run(rows, rev=rev, state=state).reshape(-1)
        sym = x if symbols else self._to_symbols(x)
        out = self._run(sym, rev=rev, state=state)
        return out if symbols else self._to_bits(out)

    def encode(self, bits, symbols=False, state=None):
        if state is None and self.fill is not None:
            state = {} # (the delay lines to start from)
        return self._apply(bits, symbols, state, False)

    def _decode(self, bits, symbols=False, state=None):
        out = self._apply(bits, symbols, state, True)
        if self.trim: # The start-up, over as many calls as it takes
            left = self.trim if state is None else state.get("trim", self.trim)
            per = 1 if symbols else self.symbol
            cut = min(left, len(out)//per)
            if state is not None:
                state["trim"] = left - cut
            out = out[cut*per:]
        return out, None

    def rows_form(self, i, rows, gpu=None):
        """rpps.base.rows, a GPU's"""
        if gpu is None:
            return None
        if i.kind != BITS or self.trim:
            return None
        return bits_of(gpu.forney_rows(rows, self._undo, self.symbol, incap=i.cap), i)


@register("block")
class block_interleaver(CodeType):
    """Block interleaver: a permutation of each block of `n` items of `symbol` bits (dibits: symbol=2)

    perm: the permutation, as a list or {"each": "<expression of i>", "n": N} in the definition, or by rule
        {"kind": "lfsr" | "congruential" | "bit_reversed" | "polynomial" | "twist" | "concat", ...}
        (rpps.code.types.permutation).
        map "from" (default): item i of the interleaved block is item perm[i] of the input
        map "to": item i of the input goes to position perm[i]
    Or the row-column form (LTE sub-block interleaver, 36.212 5.1.4.2.1):
        cols, col_perm (default: in order), length n (rows = ceil(n/cols)): written row by row with the filler
        (rows*cols - n dummies) at the front, columns permuted, read column by column; dummies are dropped
    shift: a cyclic shift per block, added to the permutation modulo n: block r uses (perm[i] + shift[r % period]) % n.
        A list, or a permutation by rule. "period" (default: all of them): blocks after which r starts again; a frame
        start (`mark_frame`, a control) starts it again too (`block_shifted`).
    pad: bits sent after each interleaved block, which the decoder drops unread (a list of 0s and 1s, or {"each": "1",
        "n": 84}: a word filled up to a size the frame wants), so a block is longer sent than interleaved (`block_padded`;
        not with shift)
    encode() interleaves, decode() undoes it, on bits, symbols or soft values (any dtype), whole blocks at a time.
    of_symbols: true, the units are of constellation symbols (`symbol` of them), and the step takes symbols too
    used: units a block is given to interleave, the rest of it empty (zeros, in the last places before the
        permutation): a transmitter whose block is partly unused. The decoder gives the used ones back (`block_filled`)
    """
    soft = True # LLRs go through as LLRs, for the decoder after it
    remember = False # (nothing to keep a search from doing again)
    @classmethod
    def from_config(cls, log, obj):
        sym = obj.get("symbol", 1)
        of_symbols = obj.get("of_symbols", False)
        if "perm" not in obj and not ("length" in obj and "cols" in obj):
            raise ConfigError("block interleaver: needs 'perm', or 'length' and 'cols'")
        if "perm" in obj:
            perm, mapping = obj["perm"], obj.get("map", "from")
        else:
            perm, mapping = rowcol(obj["length"], obj["cols"], obj.get("col_perm"), obj.get("fill", "front"), obj.get("row_perm")), "from"
        if "shift" in obj:
            if "pad" in obj:
                raise ValueError("block interleaver: \"pad\" or \"shift\", not both")
            return block_shifted(log, perm, obj["shift"], mapping, sym, obj.get("period"))
        if "pad" in obj:
            return block_padded(log, perm, obj["pad"], mapping, sym)
        code = block_filled(log, perm, obj["used"], mapping, sym) if "used" in obj else cls(log, perm, mapping, sym)
        code.of_symbols = bool(of_symbols)
        return code

    of_symbols = False

    def __init__(self, log, perm, mapping="from", symbol=1):
        perm = permutation(perm)
        n = len(perm)
        if mapping not in ("from", "to"):
            raise ValueError(f"map {mapping!r}: 'from' or 'to'")
        src = perm if mapping == "from" else np.argsort(perm)
        super().__init__(log, None, n*symbol, n*symbol)
        self.n, self.symbol = n, symbol
        self.src = src                       # Output item i = input item src[i]
        self.dst = np.argsort(src)           # Input item j lands at dst[j]
        self.block_bits = n*symbol

    def _apply(self, x, index):
        x = np.asarray(x)
        per = self.block_bits
        x = x[:len(x)//per*per].reshape(-1, self.n, self.symbol)
        return x[:, index, :].reshape(-1)

    def encode(self, bits):
        return self._apply(bits, self.src)

    def _decode(self, bits):
        return self._apply(bits, self.dst), None

    def deinterleave(self, items):
        """The items of whole blocks as sent, put back as they were given"""
        return self._decode(items)[0]

class block_padded(block_interleaver):
    """A block interleaver with fixed bits after each block as sent: `block_bits` go in, `coded_bits` come out, and the
    decoder drops the extra ones (rpps.code.Interleaver)"""
    def __init__(self, log, perm, pad, mapping="from", symbol=1):
        super().__init__(log, perm, mapping, symbol)
        pad = np.asarray(pad)
        if pad.ndim != 1 or not len(pad) or not np.isin(pad, (0, 1)).all():
            raise ValueError("block interleaver: \"pad\" is a list of bits, 0s and 1s")
        self.tail = pad.astype(bool)
        self.coded_bits = self.block_bits + len(self.tail)
        self.den = self.coded_bits

    def encode(self, bits):
        y = super().encode(bits).reshape(-1, self.block_bits)
        tail = np.broadcast_to(self.tail, (len(y), len(self.tail))).astype(y.dtype)
        return np.concatenate((y, tail), axis=1).reshape(-1)

    def _decode(self, bits):
        x = np.asarray(bits)
        x = x[:len(x)//self.coded_bits*self.coded_bits].reshape(-1, self.coded_bits)[:, :self.block_bits]
        return super()._decode(x.reshape(-1))

class block_filled(block_interleaver):
    """A block interleaver of which only the first `used` units are given, the others sent empty: `block_bits` go in,
    `coded_bits` come out, and the decoder drops what the empty units held"""
    def __init__(self, log, perm, used, mapping="from", symbol=1):
        super().__init__(log, perm, mapping, symbol)
        if not 0 < int(used) <= self.n:
            raise ValueError(f"block interleaver: \"used\" is 1 to {self.n} units, not {used}")
        self.coded_bits = self.n*symbol
        self.block_bits = int(used)*symbol
        self.num, self.den = self.block_bits, self.coded_bits

    def _apply(self, x, index):
        x = np.asarray(x)
        x = x[:len(x)//self.coded_bits*self.coded_bits].reshape(-1, self.n, self.symbol)
        return x[:, index, :].reshape(-1)

    def encode(self, bits):
        x = np.asarray(bits)
        x = x[:len(x)//self.block_bits*self.block_bits].reshape(-1, self.block_bits)
        empty = np.zeros((len(x), self.coded_bits - self.block_bits), x.dtype)
        return self._apply(np.concatenate((x, empty), axis=1).reshape(-1), self.src)

    def _decode(self, bits):
        y = self._apply(bits, self.dst).reshape(-1, self.coded_bits)[:, :self.block_bits]
        return y.reshape(-1), None

class block_shifted(CodeType):
    """A block interleaver whose permutation moves from block to block: block r uses (perm[i] + shift[r % period]) % n,
    in the direction "map" says (a cell interleaver). The block count is the stream's: `state` (a dict) carries it
    between calls; without one the first block given is block 0. A frame start begins it again (rpps.code.Interleaver)
    """
    soft = True
    remember = False # (LLRs moved about: nothing to keep a search from doing again)
    restarts = True # A frame start clears its state

    def __init__(self, log, perm, shift, mapping="from", symbol=1, period=None):
        perm, shift = permutation(perm), np.asarray(permutation(shift) if isinstance(shift, dict) else shift, dtype=np.int64)
        n = len(perm)
        if mapping not in ("from", "to"):
            raise ValueError(f"map {mapping!r}: 'from' or 'to'")
        period = len(shift) if period is None else int(period)
        if not 0 < period <= len(shift):
            raise ValueError(f"block interleaver: period {period} with {len(shift)} shifts")
        super().__init__(log, None, n*symbol, n*symbol)
        self.n, self.symbol, self.period = n, symbol, period
        self.width = n*symbol
        self.perm, self.mapping, self.shift = perm, mapping, shift[:period] % n

    def _apply(self, x, state, rev):
        x = np.asarray(x)
        blocks = len(x)//self.width
        x = x[:blocks*self.width].reshape(blocks, self.n, self.symbol)
        first = 0 if state is None else state.get("block", 0)
        r = (first + np.arange(blocks)) % self.period
        p = (self.perm[None, :] + self.shift[r][:, None]) % self.n  # (blocks, n)
        if state is not None:
            state["block"] = int((first + blocks) % self.period)
        row = np.arange(blocks)[:, None]
        if (self.mapping == "to") != rev: # Item i goes to p[i]
            out = np.empty_like(x)
            out[row, p] = x
        else:                             # Item i comes from p[i]
            out = x[row, p]
        return out.reshape(-1)

    def encode(self, bits, state=None):
        return self._apply(bits, state, False)

    def _decode(self, bits, state=None):
        return self._apply(bits, state, True), None

def rowcol(length, cols, col_perm=None, fill="front", row_perm=None):
    """`from` permutation of a row-column interleaver: written by rows (dummies first, or last with fill="back"),
    columns permuted by col_perm (rows by row_perm), read by columns; dummy positions dropped"""
    rows = -(-length//cols)
    dummies = rows*cols - length
    y = np.full(rows*cols, -1)
    if fill == "front":
        y[dummies:] = np.arange(length)
    else:
        y[:length] = np.arange(length)
    mat = y.reshape(rows, cols)
    if row_perm is not None:
        mat = mat[np.asarray(row_perm)]
    order = np.arange(cols) if col_perm is None else np.asarray(col_perm)
    out = mat[:, order].T.reshape(-1)
    return out[out >= 0]
