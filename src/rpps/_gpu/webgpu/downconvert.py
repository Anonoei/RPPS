"""One block of samples to many channels on the device (downconvert.wgsl): each row mixed to baseband, then the filters
and decimations they share, then a fractional resampler. The host stages are the reference: what rpps.signal.channelize
and rpps.signal.sample.fractional.FractionalPolyphase give"""
import numpy as np

from ... import _strings
from .core import DeviceArray, operation
from .stage import RowStage

_s = _strings.of(__name__)

TURN = 1 << 32


class DownconvertRows(RowStage):
    """push(samples (n,), n <= block) gives (rows, m) at the channels' rate, a DeviceArray, or None where m is 0.

    tune(row, cycles) sets a row's oscillator [cycles an input sample]; restart(row) forgets what the row has held"""
    def __init__(self, core, rows, stages, bank, ratio, block):
        super().__init__(core, rows)
        self.block, self.ratio = int(block), ratio
        self.stages = [(np.ascontiguousarray(taps, np.float32), int(D)) for taps, D in stages]
        self.phase, self.step_ = np.zeros(self.rows, np.uint32), np.zeros(self.rows, np.uint32)
        self.past = [self.state_of(8*(len(h) - 1), pair=True) for h, _ in self.stages]
        self.off = [0]*len(self.stages)
        self.bank = None if bank is None else np.ascontiguousarray(bank, np.float32)
        if self.bank is not None:
            phases, taps = self.bank.shape
            self.held, self.pos = taps//2 - 1, float(taps//2 - 1)
            self.room = taps + int(np.ceil(1/ratio)) + 2
            self.tail = self.state_of(8*self.room, pair=True)

    def tune(self, row, cycles):
        self.step_[row] = int(round(cycles*TURN)) % TURN
        self.phase[row] = 0

    def restart(self, row):
        super().restart(row)
        self.phase[row] = 0

    def restart_all(self, counters):
        super().restart_all(counters)
        self.phase[:] = 0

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

    @operation
    def push(self, x):
        """x (n,) complex samples"""
        x = np.ascontiguousarray(x, np.complex64)
        n = len(x)
        if not 0 < n <= self.block:
            raise ValueError(_s.downconvert_1_to_samples_not(block=self.block, n=n))
        osc = np.ascontiguousarray(np.stack((self.phase, self.step_), axis=1))
        u = self.uniform_in("mix", self.rows, n)
        data = self.core.buffer("down_0", 8*self.rows*n)
        steps = [self.step("downconvert", "mix_rows",
                           {0: u, 1: self.core.upload("down_in", x), 2: self.core.upload("down_osc", osc), 3: data},
                           self.core.groups(self.rows*n))]
        self.phase += self.step_*np.uint32(n % TURN) # (wraps)
        for k, (h, D) in enumerate(self.stages):
            taps, off = len(h), self.off[k]
            out = len(range(off, n, D))
            past, after = self.past[k].flip()
            self.off[k] = off + out*D - n
            u = self.uniform_in(f"decimate{k}", self.rows, n, taps, D, off, out)
            y = self.core.buffer(f"down_{k + 1}", 8*self.rows*max(out, 1))
            hb = self.core.constant(("down_taps", h.tobytes()), lambda: h)
            if out:
                steps.append(self.step("downconvert", "decimate", {0: u, 1: data, 2: hb, 3: past, 4: y},
                                       self.core.groups(self.rows*out)))
            steps.append(self.step("downconvert", "keep", {0: u, 1: data, 3: past, 4: after},
                                   self.core.groups(self.rows*(taps - 1))))
            data, n = y, out
            if not n:
                break
        if self.bank is not None and n:
            data, n = self._resample(data, n, steps)
        if not n:
            self.core.run(steps) # (the histories move on)
            return None
        return DeviceArray(self.core, data, (self.rows, n), np.complex64, steps)

    def _resample(self, data, n, steps):
        phases, taps = self.bank.shape
        half, step = taps//2, 1/self.ratio
        total = self.held + n
        out = max(0, int(np.floor((total - 1 - half - self.pos)/step)) + 1)
        p = self.pos + step*np.arange(out)
        i0 = p.astype(np.int64)
        kernel = np.floor((p - i0)*(phases - 1) + 0.5).astype(np.int64)
        reads = np.ascontiguousarray(np.stack((i0 - half + 1, kernel), axis=1), np.uint32)
        nxt = self.pos + step*out
        drop = max(0, int(nxt) - half + 1) if out else 0
        left = total - drop
        if left > self.room:
            raise RuntimeError(_s.downconvert_samples_held_room_for(left=left, room=self.room))
        u = self.uniform_in("resample", self.rows, n, self.held, taps, out, drop, left, self.room)
        tail, after = self.tail.flip()
        y = self.core.buffer("down_poly", 8*self.rows*max(out, 1))
        if out:
            hb = self.core.constant(("down_bank", self.bank.tobytes()), lambda: self.bank)
            steps.append(self.step("downconvert", "poly", {0: u, 1: data, 2: hb, 3: tail, 4: y,
                                                           5: self.core.upload("down_reads", reads)},
                                   self.core.groups(self.rows*out)))
        steps.append(self.step("downconvert", "poly_keep", {0: u, 1: data, 3: tail, 4: after},
                               self.core.groups(self.rows*left)))
        self.held, self.pos = left, nxt - drop
        return y, out


class Downconvert:
    def downconvert_rows(self, rows, stages, bank=None, ratio=1.0, block=65536):
        """A DownconvertRows: stages [(taps, decimation)]; bank (phases + 1, taps) of the resampler and its ratio
        (output rate over input), None: no resampling"""
        return DownconvertRows(self, rows, stages, bank, ratio, block)
