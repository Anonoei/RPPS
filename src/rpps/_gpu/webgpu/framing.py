"""What follows a decoder, over rows of bits on the device (framing.wgsl, rows.wgsl's search, rs.wgsl): each stage keeps
a row's leftovers and state there, so a stream of any block sizes gives what one call does. push(bits as Rows_ of a u32 a
bit, or None, flush) gives Rows_ of the same. The host stages are the reference: rpps.sync.Align and the forney,
Reed-Solomon and additive scrambler codes"""
import numpy as np

from .. import settings
from .core import DeviceArray, operation
from .loops import Rows_


class _BitRows:
    """A row's bits waiting in a buffer of F, a state of 8 words a row, and what comes out [rows, cap]"""
    def __init__(self, core, rows, incap, F, cap, history=0):
        self.core, self.rows, self.incap, self.F, self.cap = core, int(rows), int(incap), int(F), int(cap)
        if 4*self.rows*max(self.F, self.cap) > core.max_binding:
            raise ValueError(f"{type(self).__name__}: {rows} rows of {incap} bits are more than this device binds")
        new = core._new
        self.fifo = [new(4*self.rows*self.F), new(4*self.rows*self.F)]
        self.state, self.counts, self.out = new(32*self.rows), new(4*self.rows), new(4*self.rows*self.cap)
        self.none = new(4*self.rows)
        start = np.zeros((self.rows, 8), np.uint32)
        start[:, 0] = history # (zeros before the stream)
        core.write(self.state, start)

    def push(self, bits, flush=False):
        return self.core._bit_rows(self, bits, bool(flush))

    def states(self):
        s, = self.core.run([], reads=[(self.state, np.uint32, 8*self.rows)])
        return s.reshape(self.rows, 8).astype(np.int64)


class AlignRows(_BitRows):
    def __init__(self, core, rows, allowed, period, unit, acquire, threshold, misses, polarity, to_pattern, incap):
        allowed = np.ascontiguousarray(allowed, np.uint32)
        self.P, self.unit, self.J = int(period)*int(unit), int(unit), int(acquire)
        self.L, self.misses, self.flips = len(allowed), int(misses), 2 if polarity else 1
        self.to_pattern = bool(to_pattern)
        if not (0 < self.J <= 64 and 0 < self.L <= 16 and allowed.shape[1] == 1 << unit and self.misses <= self.J):
            raise ValueError(f"align_rows: {acquire} periods of {self.L} pattern positions are not for this kernel")
        self.need = int(np.ceil(float(threshold)*self.J - 1e-9))
        F = (self.J + 2 + self.misses)*self.P + int(incap) + self.L*self.P
        super().__init__(core, rows, incap, F, F + int(incap))
        self.windows = self.F//self.P
        self.allowed = core._new(allowed.nbytes)
        core.write(self.allowed, allowed)
        self.searched, self.starts, self.found = core._new(4*self.rows), core._new(4*self.rows), core._new(20*self.rows)
        self.sizes = core._new(36)

    def params(self):
        return self.P, self.unit, self.J, self.L, self.misses, int(self.to_pattern), self.windows


class ForneyRows(_BitRows):
    def __init__(self, core, rows, undo, symbol, incap):
        self.I, self.S = len(undo), int(symbol)
        self.history = int(max(undo))*self.I*self.S
        whole = self.I*self.S
        F = self.history + whole + int(incap)
        super().__init__(core, rows, incap, F, whole + int(incap), self.history)
        undo = np.ascontiguousarray(undo, np.uint32)
        self.undo = core._new(undo.nbytes)
        core.write(self.undo, undo)
        for b in self.fifo:
            core.write(b, np.zeros(self.rows*self.F, np.uint32))

    def params(self):
        return self.I, self.S, self.history, 0, 0, 0, 0


class ScrambleRows(_BitRows):
    def __init__(self, core, rows, zero, change, incap):
        super().__init__(core, rows, incap, int(incap), int(incap))
        table = np.ascontiguousarray(np.stack((zero, change), axis=1), np.uint32)
        self.M = len(table)
        self.table = core._new(table.nbytes)
        core.write(self.table, table)

    def params(self):
        return self.M, 0, 0, 0, 0, 0, 0


class RsRows(_BitRows):
    """states(): a row's [held, words, symbols corrected, words not corrected, ...]"""
    def __init__(self, core, rows, exp, log, n, k, fcr, prim, incap, from_dual=None, to_dual=None):
        self.n, self.k, self.fcr, self.prim = int(n), int(k), int(fcr), int(prim)
        if not (0 < self.n - self.k <= 64 and self.k < self.n <= 255):
            raise ValueError(f"rs_rows: words of {n} symbols with {n - k} parity are not for this kernel")
        F = 8*self.n + int(incap)
        self.K = F//(8*self.n)
        super().__init__(core, rows, incap, F, self.K*8*self.k)
        words = self.rows*self.K
        # (words in a run: a multiple of 64, so each run's part of a buffer starts where a binding may)
        self.most = min(words, max(64, min(core.max_binding//(4*self.n), settings.webgpu.RS_WORDS)//64*64))
        self.runs = -(-words//self.most)
        new = core._new
        self.exp = new(4*255)
        core.write(self.exp, np.ascontiguousarray(exp[:255], np.uint32))
        self.log = new(4*len(log))
        core.write(self.log, np.ascontiguousarray(log, np.uint32))
        same = np.arange(256)
        dual = np.concatenate((same if from_dual is None else from_dual, same if to_dual is None else to_dual))
        self.dual = new(4*512)
        core.write(self.dual, np.ascontiguousarray(dual, np.uint32))
        self.first, self.word, self.sizes = new(4*self.rows), new(4*words), new(12*(1 + self.runs))
        self.symbols, self.corrected, self.errors = new(4*words*self.n), new(4*words*self.n), new(4*words)

    def params(self):
        return self.n, self.k, self.K, self.most, self.runs, 0, 0


class GatherRows(_BitRows):
    def __init__(self, core, rows, block, index, incap):
        index = np.ascontiguousarray(index, np.uint32)
        self.block, self.out_block = int(block), len(index)
        if not 0 < self.out_block or not len(index) or index.max() >= self.block:
            raise ValueError(f"gather_rows: places of a block of {block}")
        F = self.block + int(incap)
        super().__init__(core, rows, incap, F, max(F//self.block*self.out_block, 1))
        self.index = core._new(index.nbytes)
        core.write(self.index, index)

    def params(self):
        return self.block, self.out_block, 0, 0, 0, 0, 0


class DelimitRows(_BitRows):
    def __init__(self, core, rows, word, length, errors, polarity, keep, incap):
        word = np.ascontiguousarray(word, np.uint32)
        self.n, self.total = len(word), int(length) + (len(word) if keep else 0)
        self.errors, self.polarity, self.keep = int(errors), bool(polarity), bool(keep)
        if not (0 < self.n <= 64 and self.total >= self.n):
            raise ValueError(f"delimit_rows: a word of up to 64 bits and frames no shorter, not {self.n} and {self.total}")
        F = int(incap) + self.n + 64
        super().__init__(core, rows, incap, F, F)
        self.segments_a_row = self.F//self.total + 3
        self.word = core._new(word.nbytes)
        core.write(self.word, word)
        self.flags, self.segments = core._new(4*self.rows*self.F), core._new(16*self.rows*self.segments_a_row)

    def params(self):
        return self.n, self.total, self.errors, int(self.polarity), int(self.keep), self.segments_a_row, 0


class Framing:
    def align_rows(self, rows, allowed, period, unit=8, acquire=None, threshold=0.9, misses=3, polarity=True,
                   to_pattern=False, incap=16384):
        """An AlignRows: rpps.sync.Align with a pattern or markers (no check, no stride). allowed (L, 2^unit) bool: the
        unit values a pattern position takes; period: units a period; to_pattern: output starts on the first position"""
        acquire = max(8, 2*len(allowed)) if acquire is None else acquire
        return AlignRows(self, rows, allowed, period, unit, acquire, threshold, misses, polarity, to_pattern, incap)

    def forney_rows(self, rows, undo, symbol=8, incap=16384):
        """A ForneyRows: undo: each branch's delay in the deinterleaver (units of I units)"""
        return ForneyRows(self, rows, undo, symbol, incap)

    def scramble_rows(self, rows, zero, change, incap=16384):
        """A ScrambleRows over a period of len(zero) bits: a bit comes out zero[p] ^ (bit & change[p]), p its position
        in the period; a row's stream starts at position 0"""
        return ScrambleRows(self, rows, zero, change, incap)

    def gather_rows(self, rows, block, index, incap=16384):
        """A GatherRows: of each `block` bits, those at `index` in that order (a block deinterleaver, a marker taken off)"""
        return GatherRows(self, rows, block, index, incap)

    def delimit_rows(self, rows, word, length, errors=0, polarity=False, keep=False, incap=16384):
        """A DelimitRows: rpps.sync.Delimiter with a length: `length` bits after each `word` (bits as sent, up to 64),
        and the word too with `keep`; polarity: the inverted word too, its frame put right"""
        return DelimitRows(self, rows, word, length, errors, polarity, keep, incap)

    def rs_rows(self, rows, exp, log, n, k, fcr, prim, incap=16384, from_dual=None, to_dual=None):
        """An RsRows of words of n bytes with k of data, errors only (rs_decode's field tables). from_dual, to_dual:
        (256,) a received symbol as the field's, and back (CCSDS's dual basis). A word that could not be corrected comes
        out as it was, bit 1 set in each of its bits"""
        return RsRows(self, rows, exp, log, n, k, fcr, prim, incap, from_dual, to_dual)

    @operation
    def _bit_rows(self, s, bits, flush):
        steps = []
        incap, data, arrived = 0, s.none, s.none
        if bits is not None:
            rows, incap = bits.data.shape
            if rows != s.rows or incap > s.incap:
                raise ValueError(f"{type(s).__name__}: {s.rows} rows of {s.incap} bits at most, not {(rows, incap)}")
            steps += bits.data.steps
            bits.data.steps = []
            data, arrived = bits.data.buffer, bits.counts
        u = self.uniform(s.rows, incap, s.F, s.cap, *s.params(), int(flush))
        per_row = (s.rows + 63)//64

        def step(entry, bind, groups, source="framing"):
            return self.step(source, entry, {0: u, **bind} if source == "framing" else bind, groups)

        def move():
            a, b = s.fifo
            s.fifo = [b, a]
            return step("move_down", {1: a, 2: b, 3: s.state}, self._groups(s.rows*s.F))

        if incap:
            steps.append(step("append", {1: data, 2: s.fifo[0], 3: s.state, 4: arrived}, self._groups(s.rows*incap)))
        steps.append(step("take", {3: s.state, 4: arrived, 5: s.counts}, per_row))
        if isinstance(s, AlignRows):
            search = self.uniform(s.F, s.P, s.unit, s.J, s.L, s.flips, s.need, s.windows, s.rows)
            a = s.fifo[0]

            def sized(st, which):
                return st[0], st[1], (s.sizes, 12*which)
            # (a round locks or tracks: two bring a call up to date, two more after a loss; the end takes more)
            for _ in range(8 if flush else 4):
                steps.append(step("align_look", {3: s.state, 7: s.searched, 11: s.sizes, 15: s.starts}, 1))
                steps.append(sized(step("search", {0: search, 1: a, 2: s.searched, 3: s.allowed, 4: s.found, 5: s.starts},
                                        1, "rows"), 0))
                steps.append(sized(step("align_track", {1: a, 3: s.state, 6: s.allowed, 8: s.found}, 1), 1))
                steps.append(step("align_copies", {3: s.state, 11: s.sizes}, 1))
                steps.append(sized(step("align_emit", {1: a, 2: s.out, 3: s.state}, 1), 2))
                steps.append(step("align_next", {3: s.state, 5: s.counts}, per_row))
            steps.append(move())
            steps.append(step("settle", {3: s.state, 5: s.counts}, per_row))
        else:
            a = s.fifo[0]
            if isinstance(s, GatherRows):
                steps.append(step("gather_plan", {3: s.state}, per_row))
                steps.append(step("gather_emit", {1: a, 2: s.out, 3: s.state, 6: s.index}, self._groups(s.rows*s.cap)))
            elif isinstance(s, DelimitRows):
                steps.append(step("delimit_match", {1: a, 3: s.state, 6: s.word, 17: s.flags}, self._groups(s.rows*s.F)))
                steps.append(step("delimit_track", {3: s.state, 17: s.flags, 18: s.segments}, s.rows))
                steps.append(step("delimit_emit", {1: a, 2: s.out, 3: s.state, 18: s.segments},
                                  self._groups(s.rows*s.cap)))
            elif isinstance(s, ForneyRows):
                steps.append(step("forney_plan", {3: s.state}, per_row))
                steps.append(step("forney_emit", {1: a, 2: s.out, 3: s.state, 6: s.undo}, self._groups(s.rows*s.cap)))
            elif isinstance(s, ScrambleRows):
                steps.append(step("scramble_plan", {3: s.state}, per_row))
                steps.append(step("scramble_emit", {1: a, 2: s.out, 3: s.state, 6: s.table}, self._groups(s.rows*s.cap)))
                steps.append(step("scramble_settle", {3: s.state}, per_row))
            else:
                steps.append(step("rs_plan", {3: s.state, 9: s.first, 10: s.word, 11: s.sizes}, 1))
                p, bg, _ = step("rs_pack", {1: a, 3: s.state, 9: s.first, 10: s.word, 12: s.symbols, 16: s.dual}, 1)
                steps.append((p, bg, (s.sizes, 0)))
                decode = self.pipeline("rs", "decode")
                total = s.rows*s.K
                for q, at in enumerate(range(0, total, s.most)):
                    m = min(s.most, total - at)
                    entries = [self.uniform(s.n, s.n - s.k, s.fcr, s.prim, m), (s.symbols, 4*at*s.n, 4*m*s.n), s.exp,
                               s.log, (s.corrected, 4*at*s.n, 4*m*s.n), (s.errors, 4*at, 4*m)]
                    bg = self.device.create_bind_group(layout=decode.get_bind_group_layout(0), entries=[
                        {"binding": i, "resource": {"buffer": e[0], "offset": e[1], "size": e[2]} if isinstance(e, tuple)
                         else {"buffer": e}} for i, e in enumerate(entries)])
                    steps.append((decode, bg, (s.sizes, 12*(1 + q))))
                steps.append(step("rs_unpack", {2: s.out, 3: s.state, 9: s.first, 13: s.corrected, 14: s.errors,
                                                16: s.dual},
                                  self._groups(s.rows*s.cap)))
                steps.append(step("rs_tally", {3: s.state, 9: s.first, 14: s.errors}, per_row))
            steps.append(move())
            steps.append(step("settle", {3: s.state, 5: s.counts}, per_row))
        self.run(steps)
        return Rows_(self, DeviceArray(self, s.out, (s.rows, s.cap), np.uint32, []), s.counts)
