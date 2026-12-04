"""Operations on rows of one length, a channel each (rows.wgsl): a FIR filter, and the search for periodic units"""
import numpy as np

from .core import DeviceArray, operation

MOST_TAPS = 257


class FirRows:
    """fir_rows over a stream, the samples before each block kept on the device: push(samples (rows, n)) gives the n
    outputs of each row, a DeviceArray (nothing submitted yet: it goes with what takes it)"""
    def __init__(self, core, rows, taps):
        self.core, self.rows = core, int(rows)
        self.h = np.ascontiguousarray(taps, np.complex64)
        if not 1 < len(self.h) <= MOST_TAPS:
            raise ValueError(f"fir_stream: 2 to {MOST_TAPS} taps, not {len(self.h)}")
        size = 8*self.rows*(len(self.h) - 1)
        self.past = [core._new(size), core._new(size)]
        for b in self.past:
            core.write(b, np.zeros(size//8, np.complex64))

    def push(self, x):
        return self.core._fir_stream(self, x)


class Rows:
    max_fir_taps = MOST_TAPS

    def _grid(self, groups):
        """Workgroups as a dispatch of (x, y)"""
        x = min(groups, self.max_groups)
        return (x, (groups + x - 1)//x)

    @operation
    def fir_rows(self, x, taps, history=None):
        """Rows (rows, n) of samples filtered by `taps` (the first n outputs of each), a DeviceArray. x: complex64, or a
        DeviceArray of them; history (rows, len(taps) - 1): the samples before each row (a stream's; None: zeros)"""
        x = self._rows(x) if isinstance(x, DeviceArray) else np.ascontiguousarray(x, np.complex64)
        rows, n = x.shape
        h = np.ascontiguousarray(taps, np.complex64)
        if not 0 < len(h) <= MOST_TAPS:
            raise ValueError(f"fir_rows: 1 to {MOST_TAPS} taps, not {len(h)}")
        device = isinstance(x, DeviceArray)
        out = self.buffer("rows_fir", 8*rows*n)
        if not rows*n:
            return DeviceArray(self, out, (rows, n), np.complex64, [])
        xb = x.buffer if device else self.upload("rows_x", x)
        past = np.zeros(1, np.complex64)
        if history is not None and len(h) > 1:
            past = np.ascontiguousarray(history, np.complex64)
            if past.shape != (rows, len(h) - 1):
                raise ValueError(f"fir_rows: history of shape {(rows, len(h) - 1)}, not {past.shape}")
        pb = self.upload("rows_past", past)
        hb = self.constant(("rows_taps", h.tobytes()), lambda: h)
        u = self.uniform(rows, n, len(h), int(history is not None and len(h) > 1))
        step = self.step("rows", "fir", {0: u, 1: xb, 2: hb, 3: pb, 4: out}, self._grid(rows*((n + 255)//256)))
        before, clear = (x.steps, x.clear) if device else ([], [])
        return DeviceArray(self, out, (rows, n), np.complex64, before + [step], clear)

    def fir_stream(self, rows, taps):
        """A FirRows"""
        return FirRows(self, rows, taps)

    @operation
    def _fir_stream(self, s, x):
        x = x if isinstance(x, DeviceArray) else np.ascontiguousarray(x, np.complex64)
        rows, n = x.shape
        if rows != s.rows or not n:
            raise ValueError(f"fir_stream: {s.rows} rows of 1 sample or more, not {(rows, n)}")
        device = isinstance(x, DeviceArray)
        xb = x.buffer if device else self.upload("rows_x", x)
        out = self.buffer("rows_fir", 8*rows*n)
        taps = len(s.h)
        hb = self.constant(("rows_taps", s.h.tobytes()), lambda: s.h)
        u = self.uniform(rows, n, taps, 1)
        past, after = s.past
        s.past = [after, past]
        steps = [self.step("rows", "fir", {0: u, 1: xb, 2: hb, 3: past, 4: out}, self._grid(rows*((n + 255)//256))),
                 self.step("rows", "keep", {0: u, 1: xb, 3: past, 4: after}, self._groups(rows*(taps - 1)))]
        before, clear = (x.steps, x.clear) if device else ([], [])
        return DeviceArray(self, out, (rows, n), np.complex64, before + steps, clear)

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
        step = self.step("rows", "search", {0: u, 1: xb, 2: nb, 3: ab, 4: out, 5: zero}, self._grid(rows))
        got, = self.run([step], reads=[(out, np.uint32, 5*rows)])
        window, missed, flip, off, first = got.reshape(rows, 5).T.astype(np.int64)
        none = window >= windows
        none |= missed > periods
        return (np.where(none, -1, window), np.where(none, 0, off), (flip == 1) & ~none, np.where(none, 0, first),
                np.where(none, 0, periods - missed))
