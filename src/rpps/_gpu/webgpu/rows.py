"""Operations on rows of one length, a channel each (rows.wgsl): a FIR filter, and the search for periodic units"""
from typing import TYPE_CHECKING, Any

import numpy as np

from ... import _strings
from .core import DeviceArray, operation
from .stage import RowStage

_s = _strings.of(__name__)

MOST_TAPS = 257


class FirRows(RowStage):
    """Rows (a channel each) of samples filtered by `taps` over a stream, the samples before each block kept on the
    device: push(samples (rows, n); complex64, or a DeviceArray of them) gives the n outputs of each row, a DeviceArray
    (nothing submitted yet: it goes with what takes it)"""
    def __init__(self, core, rows, taps):
        super().__init__(core, rows)
        self.h = np.ascontiguousarray(taps, np.complex64)
        if not 1 < len(self.h) <= MOST_TAPS:
            raise ValueError(_s.fir_stream_2_to_taps_not(most_taps=MOST_TAPS, len_h=len(self.h)))
        self.past = self.state_of(8*(len(self.h) - 1), pair=True)

    @operation
    def push(self, x):
        before, clear, data, n = self.samples_in(x, "rows_x")
        if not n:
            raise ValueError(_s.fir_stream_1_sample_or_more())
        rows, taps, core = self.rows, len(self.h), self.core
        out = core.buffer("rows_fir", 8*rows*n)
        hb = core.constant(("rows_taps", self.h.tobytes()), lambda: self.h)
        u = core.uniform(rows, n, taps)
        past, after = self.past.flip()
        steps = [self.step("rows", "fir", {0: u, 1: data, 2: hb, 3: past, 4: out}, core.grid(rows*((n + 255)//256))),
                 self.step("rows", "keep", {0: u, 1: data, 3: past, 4: after}, core.groups(rows*(taps - 1)))]
        return DeviceArray(core, out, (rows, n), np.complex64, before + steps, clear)


class LagRows(RowStage):
    """Each sample of rows with the one `lag` before it over a stream, by `how`: "lagged" x conj(before);
    "discriminate" an FM discriminator's -gain arg of that; "delay_re" / "delay_im" that rail of the sample before beside
    the other of this one; "magnitude" |x| (no sample before). A result that is real has no imaginary part. Before the
    stream the samples are `start`. push(samples (rows, n); complex64, or a DeviceArray of them) gives a DeviceArray of
    their shape"""
    def __init__(self, core, rows, lag=1, gain=0.0, start=0, how="lagged"):
        super().__init__(core, rows)
        self.lag, self.gain, self.how = int(lag), float(gain), how
        self.past = self.state_of(8*self.lag, np.full(self.lag, start, np.complex64), pair=True)

    @operation
    def push(self, x):
        before, clear, data, n = self.samples_in(x, "lag_x")
        if not n:
            raise ValueError(_s.lag_stream_1_sample_or_more())
        rows, core = self.rows, self.core
        out = core.buffer("rows_lag", 8*rows*n)
        u = core.uniform(rows, n, self.lag, self.gain)
        past, after = self.past.flip()
        used = {0: u, 1: data, 4: out} if self.how == "magnitude" else {0: u, 1: data, 3: past, 4: out}
        steps = [self.step("rows", self.how, used, core.groups(rows*n)),
                 self.step("rows", "keep_lag", {0: u, 1: data, 3: past, 4: after}, core.groups(rows*self.lag))]
        return DeviceArray(core, out, (rows, n), np.complex64, before + steps, clear)


class Rows:
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    max_fir_taps = MOST_TAPS

    def fir_stream(self, rows, taps):
        """A FirRows"""
        return FirRows(self, rows, taps)

    def lag_stream(self, rows, lag=1, gain=0.0, start=0, how="lagged"):
        """A LagRows"""
        return LagRows(self, rows, lag, gain, start, how)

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
            raise ValueError(_s.periodic_search_periods_of_pattern_positions(periods=periods, l=L, unit=unit))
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
