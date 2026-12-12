"""Operations on rows of one length, a channel each (rows.wgsl): a FIR filter, and the search for periodic units"""
import numpy as np

from .core import DeviceArray, operation
from .stage import RowStage

MOST_TAPS = 257


class FirRows(RowStage):
    """Rows (a channel each) of samples filtered by `taps` over a stream, the samples before each block kept on the
    device: push(samples (rows, n); complex64, or a DeviceArray of them) gives the n outputs of each row, a DeviceArray
    (nothing submitted yet: it goes with what takes it)"""
    def __init__(self, core, rows, taps):
        super().__init__(core, rows)
        self.h = np.ascontiguousarray(taps, np.complex64)
        if not 1 < len(self.h) <= MOST_TAPS:
            raise ValueError(f"fir_stream: 2 to {MOST_TAPS} taps, not {len(self.h)}")
        self.past = self.state_of(8*(len(self.h) - 1), pair=True)

    @operation
    def push(self, x):
        before, clear, data, n = self.samples_in(x, "rows_x")
        if not n:
            raise ValueError("fir_stream: 1 sample or more a row")
        rows, taps, core = self.rows, len(self.h), self.core
        out = core.buffer("rows_fir", 8*rows*n)
        hb = core.constant(("rows_taps", self.h.tobytes()), lambda: self.h)
        u = core.uniform(rows, n, taps)
        past, after = self.past.flip()
        steps = [self.step("rows", "fir", {0: u, 1: data, 2: hb, 3: past, 4: out}, core.grid(rows*((n + 255)//256))),
                 self.step("rows", "keep", {0: u, 1: data, 3: past, 4: after}, core.groups(rows*(taps - 1)))]
        return DeviceArray(core, out, (rows, n), np.complex64, before + steps, clear)


class Rows:
    max_fir_taps = MOST_TAPS

    def fir_stream(self, rows, taps):
        """A FirRows"""
        return FirRows(self, rows, taps)

    @operation
    def periodic_search(self, bits, counts, allowed, span, unit, periods, need, polarity=True, windows=96):
        """Where units start periods in each row of bits: rpps.sync.Align's acquisition, a window of `periods` periods
        (and one more held) tried a period apart. bits (rows, cap) of 0 and 1; counts: each row's bits; allowed (L, 2^unit)
        bool: the unit values a pattern position takes, L <= 16; span: bits a period; need: periods that must start as
        expected; periods <= 64. Returns (window (rows,), -1 where none of `windows` reached it; offset; flipped; first,
        the pattern position of the window's first period; good periods)"""
        bits = np.ascontiguousarray(bits, np.uint32)
        rows, cap = bits.shape
        allowed = np.ascontiguousarray(allowed, np.uint32)
        L = len(allowed)
        flips = 2 if polarity else 1
        if not (0 < periods <= 64 and 0 < L <= 16 and allowed.shape[1] == 1 << unit and 0 < unit <= span):
            raise ValueError(f"periodic_search: {periods} periods of {L} pattern positions of {unit}-bit units are not for "
                             f"this kernel")
        if rows == 0:
            return tuple(np.zeros(0, t) for t in (np.int64, np.int64, bool, np.int64, np.int64))
        xb = self.upload("rows_bits", bits)
        nb = self.upload("rows_counts", np.ascontiguousarray(counts, np.uint32))
        ab = self.constant(("rows_allowed", allowed.tobytes(), L), lambda: allowed)
        out = self.buffer("rows_found", 20*rows)
        u = self.uniform(cap, span, unit, periods, L, flips, need, windows, rows)
        zero = self.constant(("rows_none", rows), lambda: np.zeros(rows, np.uint32))
        step = self.step("rows", "search", {0: u, 1: xb, 2: nb, 3: ab, 4: out, 5: zero}, self.grid(rows))
        got, = self.run([step], reads=[(out, np.uint32, 5*rows)])
        window, missed, flip, off, first = got.reshape(rows, 5).T.astype(np.int64)
        none = window >= windows
        none |= missed > periods
        return (np.where(none, -1, window), np.where(none, 0, off), (flip == 1) & ~none, np.where(none, 0, first),
                np.where(none, 0, periods - missed))
