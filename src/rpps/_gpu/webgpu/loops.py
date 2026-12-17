"""Block timing and carrier loops over rows (timing.wgsl, carrier.wgsl), their state kept on the device between calls, so
a stream of any block sizes gives what one call does. The host stages are the reference: rpps.sync.time.OerderMeyr and
rpps.sync.phase.MPower"""
from typing import TYPE_CHECKING, Any

import numpy as np

from ... import _strings
from ...math.interp import REACH
from ...sync import settings as sync_settings
from .core import DeviceArray, operation
from .stage import Rows_, RowStage

_s = _strings.of(__name__)



class TimingRows(RowStage):
    """Oerder & Meyr over rows of samples: push(samples (rows, n), n <= block) gives symbols as Rows_; flush (or
    push(None)): the rest too, the stream's end. mat: (delta, relock, group, grid) runs MatTrack's loop instead, the
    samples being matched filtered"""
    COUNTERS = ("held", "next", "shift", "dropped")

    def __init__(self, core, rows, sps, window, gate, bw, clock, block, mat=None):
        if int(sps) != sps or sps < 4 or window % int(sps):
            raise ValueError(_s.timing_rows_an_integer_4_or(sps=sps, window=window))
        super().__init__(core, rows)
        self.sps, self.W, self.block = int(sps), int(window), int(block)
        self.gate, self.bw, self.clock = float(gate), float(bw), bool(clock)
        self.mat = None if mat is None else (float(mat[0]), int(mat[1]), int(mat[2]), int(mat[3]))
        if self.mat is not None and not 3 <= self.mat[3] <= 64:
            raise ValueError(_s.timing_rows_a_grid_of(mat=self.mat[3]))
        self.F = 3*self.W + self.block + 32
        self.K = (self.block + self.W + 32)//self.W + 2
        self.cap = self.K*self.W//self.sps + 8
        self.fifo, self.state = self.state_of(8*self.F, pair=True), self.state_of(56)
        self.rec = self.buffer(16*self.rows*self.K)
        self.counts, self.out = self.buffer(4*self.rows), self.buffer(8*self.rows*self.cap)
        self.held = self.next = self.shift = self.dropped = 0

    def restart(self, row):
        """Row `row` as a new stream that starts with the next push (it stays in step with the others, and gives nothing
        from before here)"""
        super().restart(row)
        state = np.zeros(14, np.uint32)
        state[6] = self.held + self.shift # (where it begins; the next pass takes `shift` off)
        self.core.clear_row(self.state.buffer, row, 56, state)

    @operation
    def push(self, x, flush=False):
        """x (rows, n), n <= block, or None at the end"""
        flush = flush or x is None
        steps, clear, data, n = [], [], None, 0
        if x is not None:
            steps, clear, data, n = self.samples_in(x, "timing_in", self.block)
        a, b = self.fifo.buffer, self.fifo.other
        delta, relock, group, grid = self.mat or (0.0, 0, 0, 0)
        halves = sync_settings.om.HALVES if self.mat is None else sync_settings.matrack.HALVES
        def u(name, drop=0, windows=0, held=self.held):
            return self.uniform_in(name, self.rows, n, self.F, self.W, self.K, self.cap, self.sps, held, self.next, windows, int(flush),
                                int(self.dropped != 0), self.shift, drop, self.gate, self.bw, int(self.clock), float(halves),
                                self.dropped//self.W, group, relock, grid, delta,
                                float(sync_settings.matrack.CLEARER))
        if n:
            steps.append(self.step("timing", "append", {0: u("append"), 1: data, 2: a}, self.core.groups(self.rows*n)))
            self.held += n
        if flush:
            whole = max(0, -(-self.held//self.W) - self.next)
        else:
            whole = max(0, (self.held - REACH - 1)//self.W - self.next)
        whole = min(whole, self.K)
        uw = u("track", windows=whole, held=self.held)
        x_, y_ = self.core.grid(self.rows)
        steps.append(self.step("timing", "track" if self.mat is None else "track_mat", {0: uw, 1: a, 3: self.state.buffer, 4: self.rec, 5: self.counts}, (x_, y_)))
        steps.append(self.step("timing", "read_symbols", {0: uw, 1: a, 2: self.out, 4: self.rec, 5: self.counts},
                               self.core.groups(self.rows*self.cap)))
        self.next += whole
        drop = max(0, self.next - 1)*self.W # (the window before the next one stays)
        self.shift = drop
        if drop:
            steps.append(self.step("timing", "move_down", {0: u("move", drop=drop, held=self.held), 1: a, 2: b},
                                   self.core.groups(self.rows*self.F)))
            self.fifo.flip()
            self.held -= drop
            self.next -= drop//self.W
            self.dropped += drop
        self.core.run(steps, clear=clear)
        return self.rows_out(self.out, self.counts, self.cap, np.complex64)


class MatRows:
    """rpps.sync.time.MatTrack over rows of samples: its matched filter (a FirRows, or None) and its loop. push as
    TimingRows"""
    def __init__(self, core, fir, timing):
        self.core, self.fir, self.timing = core, fir, timing
        self.cap = timing.cap
        self.tail = 0 if fir is None else (len(fir.h) - 1)//2

    def push(self, x, flush=False):
        flush = flush or x is None
        if flush and self.tail: # (the filter's delay, of zeros, at the stream's end: once)
            x = np.zeros((self.timing.rows, 0), np.complex64) if x is None else \
                x if isinstance(x, np.ndarray) else x.numpy()
            x = np.concatenate((x, np.zeros((self.timing.rows, self.tail), np.complex64)), axis=1)
        if self.fir is not None and x is not None and x.shape[1]:
            x = self.fir.push(x)
        return self.timing.push(x, flush)

    def kept(self):
        return ([] if self.fir is None else self.fir.kept()) + self.timing.kept()

    def counters(self):
        return self.timing.counters()

    def set_counters(self, counters):
        self.timing.set_counters(counters)

    def restart(self, row):
        if self.fir is not None:
            self.fir.restart(row)
        self.timing.restart(row)

    def restart_all(self, counters):
        if self.fir is not None:
            self.fir.restart_all(())
        self.timing.restart_all(counters)


class CarrierRows(RowStage):
    """The M-th power over rows of symbols (Rows_, each row its own count): push(symbols, flush) gives them turned back,
    as Rows_, window by window"""
    def __init__(self, core, rows, order, offset, window, gate, bw, relock, acquire, incap):
        super().__init__(core, rows)
        self.order, self.W = int(order), int(window)
        self.offset, self.gate, self.bw, self.relock = float(offset), float(gate), float(bw), int(relock)
        self.group = max(1, -(-int(acquire)//self.W))
        self.incap = int(incap)
        self.F = (self.group + 2)*self.W + self.incap
        self.K = (self.incap + self.W)//self.W + 2 # (and a window held before the carrier is acquired)
        self.Lb = self.K//self.group + 1
        size = lambda n: 4*(1 << int(np.ceil(np.log2(max(n, 2)))))
        self.NF, self.NL = size(self.W), size(self.group*self.W)
        self.cap = self.K*self.W
        most = 8*self.rows*max(self.K*self.NF, self.Lb*self.NL, self.F, self.cap)
        if most > core.max_binding:
            raise ValueError(_s.carrier_rows_rows_of_symbols_are(rows=self.rows, incap=self.incap))
        self.fifo, self.state = self.state_of(8*self.F, pair=True), self.state_of(64)
        self.rec = self.buffer(8*self.rows*self.K)
        self.counts, self.out = self.buffer(4*self.rows), self.buffer(8*self.rows*self.cap)
        self.spec, self.long = self.buffer(8*self.rows*self.K*self.NF), self.buffer(8*self.rows*self.Lb*self.NL)
        self.none = self.buffer(4*self.rows) # (zeros: nothing arrives)
        # (which rows are transformed in a call, written by the device: slots, dispatch sizes, the list)
        self.slot, self.listed = self.buffer(4*self.rows), self.buffer(4*self.rows)
        self.sizes = self.buffer(4*(18 + self.rows))

    @operation
    def push(self, symbols, flush=False):
        """symbols: Rows_ of complex64, `incap` a row at most, or None at the end"""
        steps, data, arrived, incap = self.rows_in(symbols, self.incap)
        flush = bool(flush)
        a, b = self.fifo.buffer, self.fifo.other
        u = self.core.uniform(self.rows, incap, self.F, self.W, self.K, self.cap, self.order, self.group, 0, self.NF, self.NL, self.relock, self.Lb,
                         int(flush), self.offset, self.gate, self.bw)
        if incap:
            steps.append(self.step("carrier", "append", {0: u, 1: data, 2: a, 3: self.state.buffer, 6: arrived},
                                   self.core.groups(self.rows*incap)))
        steps.append(self.step("carrier", "plan", {0: u, 3: self.state.buffer, 9: self.slot, 10: self.sizes}, 1))
        steps.append(self.step("carrier", "list_rows", {0: u, 12: self.slot, 13: self.listed}, self.core.groups(self.rows)))
        def transforms(pad, spec, size, per, tag, first):
            """The padding of the listed rows and their FFTs, sized by `plan`"""
            p, bg, _ = self.step("carrier", pad, {0: u, 1: a, 2: spec, 3: self.state.buffer, 6: arrived, 11: self.listed,
                                                  12: self.slot}, 1)
            out = [(p, bg, (self.sizes, 12*first))]
            more, result = self.core.transform(spec, size, self.rows*per, 1.0, f"carrier{id(self)}_{tag}", self.binds)
            span = 1
            for p, bg, _ in more:
                radix = 4 if span*4 <= size else 2
                out.append((p, bg, (self.sizes, 12*(first + (1 if radix == 4 else 2)))))
                span *= radix
            return out, result
        more, spec = transforms("pad", self.spec, self.NF, self.K, "", 0)
        steps += more
        more, long_spec = transforms("pad_long", self.long, self.NL, self.Lb, "long_", 3)
        steps += more
        steps.append(self.step("carrier", "track", {0: u, 1: a, 3: self.state.buffer, 4: self.rec, 5: self.counts, 6: arrived,
                                                    7: spec, 8: long_spec, 12: self.slot}, self.core.grid(self.rows)))
        steps.append(self.step("carrier", "turn_back", {0: u, 1: a, 2: self.out, 3: self.state.buffer, 4: self.rec, 5: self.counts},
                               self.core.groups(self.rows*self.cap)))
        steps.append(self.step("carrier", "move_down", {0: u, 1: a, 2: b, 3: self.state.buffer}, self.core.groups(self.rows*self.F)))
        self.fifo.flip()
        self.core.run(steps)
        return self.rows_out(self.out, self.counts, self.cap, np.complex64)


class Loops:
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    def timing_rows(self, rows, sps, window, gate=2.0, bw=0.25, clock=True, block=65536):
        """A TimingRows: windows of `window` samples; block: the most a push brings"""
        return TimingRows(self, rows, sps, window, gate, bw, clock, block)

    def mat_rows(self, rows, taps, sps, window, delta, gate=0.02, bw=0.25, relock=4, group=16, grid=16, block=65536):
        """A MatRows: `taps` the matched filter (1 tap: none), the rest as rpps.sync.time.MatTrack's"""
        fir = self.fir_stream(rows, taps) if len(taps) > 1 else None
        most = block + (len(taps) - 1)//2
        return MatRows(self, fir, TimingRows(self, rows, sps, window, gate, bw, True, most, (delta, relock, group, grid)))

    def carrier_rows(self, rows, order, offset=0.0, window=1024, gate=3.0, bw=0.25, relock=4, acquire=16384, incap=16384):
        """A CarrierRows: windows of `window` symbols; incap: the most symbols a row a push brings"""
        return CarrierRows(self, rows, order, offset, window, gate, bw, relock, acquire, incap)

    def rows_of(self, x, counts=None):
        """Rows_ of a (rows, cap) numpy array, complex (as complex64) or real (float32), `counts` of each meant (all)"""
        x = np.ascontiguousarray(x, np.complex64 if np.iscomplexobj(x) else np.float32)
        rows, cap = x.shape
        data, n = self.new_buffer(max(x.nbytes, 4)), self.new_buffer(4*rows)
        if x.size:
            self.write(data, x)
        self.write(n, np.ascontiguousarray(np.full(rows, cap) if counts is None else counts, np.uint32))
        return Rows_(self, DeviceArray(self, data, (rows, cap), x.dtype, []), n)
