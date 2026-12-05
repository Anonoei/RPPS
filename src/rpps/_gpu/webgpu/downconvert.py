"""One block of samples to many channels on the device (downconvert.wgsl): each row mixed to baseband, then the filters
and decimations they share, then a fractional resampler. The host stages are the reference: what rpps.signal.channelize
and rpps.signal.sample.fractional.FractionalPolyphase give"""
import numpy as np

from .core import DeviceArray, operation

TURN = 1 << 32


class DownconvertRows:
    """push(samples (n,), n <= block) gives (rows, m) at the channels' rate, a DeviceArray, or None where m is 0.

    tune(row, cycles) sets a row's oscillator [cycles an input sample]; restart(row) forgets what the row has held"""
    def __init__(self, core, rows, stages, bank, ratio, block):
        self.core, self.rows, self.block, self.ratio = core, int(rows), int(block), ratio
        self.stages = [(np.ascontiguousarray(taps, np.float32), int(D)) for taps, D in stages]
        self.phase, self.step_ = np.zeros(self.rows, np.uint32), np.zeros(self.rows, np.uint32)
        new = core._new
        def zeros(items):
            b = new(8*items)
            core.write(b, np.zeros(items, np.complex64))
            return b
        self.past = [[zeros(self.rows*(len(h) - 1)), zeros(self.rows*(len(h) - 1))] for h, _ in self.stages]
        self.off = [0]*len(self.stages)
        self.bank = None if bank is None else np.ascontiguousarray(bank, np.float32)
        if self.bank is not None:
            phases, taps = self.bank.shape
            self.held, self.pos = taps//2 - 1, float(taps//2 - 1)
            self.room = taps + int(np.ceil(1/ratio)) + 2
            self.tail = [zeros(self.rows*self.room), zeros(self.rows*self.room)]

    def tune(self, row, cycles):
        self.step_[row] = int(round(cycles*TURN)) % TURN
        self.phase[row] = 0

    def restart(self, row):
        c = self.core
        for (h, _), (past, _) in zip(self.stages, self.past):
            n = len(h) - 1
            c.queue.write_buffer(past, 8*row*n, np.zeros(n, np.complex64))
        if self.bank is not None:
            c.queue.write_buffer(self.tail[0], 8*row*self.room, np.zeros(self.room, np.complex64))
        self.phase[row] = 0

    def kept(self):
        rows = [(past, 8*(len(h) - 1)) for (h, _), (past, _) in zip(self.stages, self.past)]
        return rows + ([] if self.bank is None else [(self.tail[0], 8*self.room)])

    def counters(self):
        return tuple(self.off), None if self.bank is None else (self.held, self.pos)

    def set_counters(self, counters):
        off, resampler = counters
        self.off = list(off)
        if resampler is not None:
            self.held, self.pos = resampler

    def take(self, row, other, from_row):
        """Row `row` as `other`'s row `from_row` is; both at the same counters"""
        self.core.take_rows(self, row, other, from_row)
        self.step_[row], self.phase[row] = other.step_[from_row], other.phase[from_row]

    def push(self, x):
        return self.core._downconvert(self, np.ascontiguousarray(x, np.complex64))


class Downconvert:
    def downconvert_rows(self, rows, stages, bank=None, ratio=1.0, block=65536):
        """A DownconvertRows: stages [(taps, decimation)]; bank (phases + 1, taps) of the resampler and its ratio
        (output rate over input), None: no resampling"""
        return DownconvertRows(self, rows, stages, bank, ratio, block)

    @operation
    def _downconvert(self, s, x):
        n = len(x)
        if not 0 < n <= s.block:
            raise ValueError(f"downconvert: 1 to {s.block} samples, not {n}")
        osc = np.ascontiguousarray(np.stack((s.phase, s.step_), axis=1))
        u = self.uniform(s.rows, n)
        data = self.buffer("down_0", 8*s.rows*n)
        steps = [self.step("downconvert", "mix_rows",
                           {0: u, 1: self.upload("down_in", x), 2: self.upload("down_osc", osc), 3: data},
                           self._groups(s.rows*n))]
        s.phase += s.step_*np.uint32(n % TURN) # (wraps)
        for k, (h, D) in enumerate(s.stages):
            taps, off = len(h), s.off[k]
            out = len(range(off, n, D))
            past, after = s.past[k]
            s.past[k] = [after, past]
            s.off[k] = off + out*D - n
            u = self.uniform(s.rows, n, taps, D, off, out)
            y = self.buffer(f"down_{k + 1}", 8*s.rows*max(out, 1))
            hb = self.constant(("down_taps", h.tobytes()), lambda: h)
            if out:
                steps.append(self.step("downconvert", "decimate", {0: u, 1: data, 2: hb, 3: past, 4: y},
                                       self._groups(s.rows*out)))
            steps.append(self.step("downconvert", "keep", {0: u, 1: data, 3: past, 4: after},
                                   self._groups(s.rows*(taps - 1))))
            data, n = y, out
            if not n:
                break
        if s.bank is not None and n:
            data, n = self._resample(s, data, n, steps)
        if not n:
            self.run(steps) # (the histories move on)
            return None
        return DeviceArray(self, data, (s.rows, n), np.complex64, steps)

    def _resample(self, s, data, n, steps):
        phases, taps = s.bank.shape
        half, step = taps//2, 1/s.ratio
        total = s.held + n
        out = max(0, int(np.floor((total - 1 - half - s.pos)/step)) + 1)
        p = s.pos + step*np.arange(out)
        i0 = p.astype(np.int64)
        kernel = np.floor((p - i0)*(phases - 1) + 0.5).astype(np.int64)
        reads = np.ascontiguousarray(np.stack((i0 - half + 1, kernel), axis=1), np.uint32)
        nxt = s.pos + step*out
        drop = max(0, int(nxt) - half + 1) if out else 0
        left = total - drop
        if left > s.room:
            raise RuntimeError(f"downconvert: {left} samples held, room for {s.room}")
        u = self.uniform(s.rows, n, s.held, taps, out, drop, left, s.room)
        tail, after = s.tail
        s.tail = [after, tail]
        y = self.buffer("down_poly", 8*s.rows*max(out, 1))
        if out:
            hb = self.constant(("down_bank", s.bank.tobytes()), lambda: s.bank)
            steps.append(self.step("downconvert", "poly", {0: u, 1: data, 2: hb, 3: tail, 4: y,
                                                           5: self.upload("down_reads", reads)},
                                   self._groups(s.rows*out)))
        steps.append(self.step("downconvert", "poly_keep", {0: u, 1: data, 3: tail, 4: after},
                               self._groups(s.rows*left)))
        s.held, s.pos = left, nxt - drop
        return y, out
