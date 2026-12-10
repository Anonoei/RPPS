"""Block timing and carrier loops over rows (timing.wgsl, carrier.wgsl), their state kept on the device between calls, so
a stream of any block sizes gives what one call does. The host stages are the reference: rpps.sync.time.OerderMeyr and
rpps.sync.phase.MPower"""
import numpy as np

from ...sync import settings as sync_settings
from .core import DeviceArray, operation

REACH = 6 # Samples past a window the host's timing waits for (rpps.math.interp.REACH)


class Rows_:
    """Rows of `data` (rows, cap) on the device with how many of each are meant (`counts`, a buffer)"""
    def __init__(self, core, data, counts):
        self.core, self.data, self.counts = core, data, counts

    def numpy(self):
        """A list of the rows, each at its length: the counts first, then only what they say is there"""
        rows, cap = self.data.shape
        n, = self.core.run(self.data.steps, reads=[(self.counts, np.uint32, rows)])
        self.data.steps = []
        return self.core.run([], reads=[(self.data.buffer, self.data.dtype, min(int(n[c]), cap), c*cap)
                                        for c in range(rows)])


class TimingRows:
    """Oerder & Meyr over rows of samples: push(samples (rows, n), n <= block) gives symbols as Rows_; flush (or
    push(None)): the rest too, the stream's end. mat: (delta, relock, group, grid) runs MatTrack's loop instead, the
    samples being matched filtered"""
    def __init__(self, core, rows, sps, window, gate, bw, clock, block, mat=None):
        if int(sps) != sps or sps < 4 or window % int(sps):
            raise ValueError(f"timing_rows: an integer 4 or more samples a symbol, windows of whole symbols, not {sps} "
                             f"and {window}")
        self.core, self.rows, self.sps, self.W, self.block = core, int(rows), int(sps), int(window), int(block)
        self.gate, self.bw, self.clock = float(gate), float(bw), bool(clock)
        self.mat = None if mat is None else (float(mat[0]), int(mat[1]), int(mat[2]), int(mat[3]))
        if self.mat is not None and not 3 <= self.mat[3] <= 64:
            raise ValueError(f"timing_rows: a grid of 3 to 64 phases, not {self.mat[3]}")
        self.F = 3*self.W + self.block + 32
        self.K = (self.block + self.W + 32)//self.W + 2
        self.cap = self.K*self.W//self.sps + 8
        new = core._new
        self.fifo = [new(8*self.rows*self.F), new(8*self.rows*self.F)]
        self.state, self.rec = new(48*self.rows), new(16*self.rows*self.K)
        self.counts, self.out = new(4*self.rows), new(8*self.rows*self.cap)
        self.held = self.next = self.shift = self.dropped = 0

    def push(self, x, flush=False):
        return self.core._timing(self, x, flush)

    def kept(self):
        return [(self.fifo[0], 8*self.F), (self.state, 48)]

    def counters(self):
        """Where the rows are, all together: what the samples pushed so far have made of it"""
        return self.held, self.next, self.shift, self.dropped

    def set_counters(self, counters):
        self.held, self.next, self.shift, self.dropped = counters

    def restart(self, row):
        """Row `row` as a new stream that starts with the next push (it stays in step with the others, and gives nothing
        from before here)"""
        self.core.clear_row(self.fifo[0], row, 8*self.F)
        state = np.zeros(12, np.uint32)
        state[6] = self.held + self.shift # (where it begins; the next pass takes `shift` off)
        self.core.clear_row(self.state, row, 48, state)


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


class CarrierRows:
    """The M-th power over rows of symbols (Rows_, each row its own count): push(symbols, flush) gives them turned back,
    as Rows_, window by window"""
    def __init__(self, core, rows, order, offset, window, gate, bw, relock, acquire, incap):
        self.core, self.rows, self.order, self.W = core, int(rows), int(order), int(window)
        self.offset, self.gate, self.bw, self.relock = float(offset), float(gate), float(bw), int(relock)
        self.group = max(1, -(-int(acquire)//self.W))
        self.incap = int(incap)
        self.F = (self.group + 2)*self.W + self.incap
        self.K = (self.incap + self.W)//self.W + 2 # (and a window held before the carrier is acquired)
        self.Lb = self.K//self.group + 1
        size = lambda n: 4*(1 << int(np.ceil(np.log2(max(n, 2)))))
        self.NF, self.NL = size(self.W), size(self.group*self.W)
        self.cap = self.K*self.W
        new = core._new
        most = 8*self.rows*max(self.K*self.NF, self.Lb*self.NL, self.F, self.cap)
        if most > core.max_binding:
            raise ValueError(f"carrier_rows: {self.rows} rows of {self.incap} symbols are more than this device binds")
        self.fifo = [new(8*self.rows*self.F), new(8*self.rows*self.F)]
        self.state, self.rec = new(64*self.rows), new(8*self.rows*self.K)
        self.counts, self.out = new(4*self.rows), new(8*self.rows*self.cap)
        self.spec, self.long = new(8*self.rows*self.K*self.NF), new(8*self.rows*self.Lb*self.NL)
        self.none = new(4*self.rows) # (zeros: nothing arrives)
        # (which rows are transformed in a call, written by the device: slots, dispatch sizes, the list)
        self.slot, self.sizes, self.listed = new(4*self.rows), new(4*(18 + self.rows)), new(4*self.rows)

    def push(self, symbols, flush=False):
        return self.core._carrier(self, symbols, bool(flush))

    def kept(self):
        return [(self.fifo[0], 8*self.F), (self.state, 64)]

    def restart(self, row):
        """Row `row` as at the start of a stream"""
        self.core.clear_row(self.fifo[0], row, 8*self.F)
        self.core.clear_row(self.state, row, 64)


class Loops:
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
        data, n = self._new(max(x.nbytes, 4)), self._new(4*rows)
        if x.size:
            self.write(data, x)
        self.write(n, np.ascontiguousarray(np.full(rows, cap) if counts is None else counts, np.uint32))
        return Rows_(self, DeviceArray(self, data, (rows, cap), x.dtype, []), n)

    @operation
    def _timing(self, t, x, flush=False):
        flush = flush or x is None
        steps, clear = [], []
        n = 0
        if x is not None:
            if isinstance(x, DeviceArray):
                steps += x.steps
                clear = x.clear
                data, (rows, n) = x.buffer, x.shape
                x.steps = []
            else:
                x = np.ascontiguousarray(x, np.complex64)
                rows, n = x.shape
                data = self.upload("timing_in", x)
            if rows != t.rows or n > t.block:
                raise ValueError(f"timing: {t.rows} rows of {t.block} samples at most, not {(rows, n)}")
        a, b = t.fifo
        delta, relock, group, grid = t.mat or (0.0, 0, 0, 0)
        halves = sync_settings.om.HALVES if t.mat is None else sync_settings.matrack.HALVES
        def u(drop=0, windows=0, held=t.held):
            return self.uniform(t.rows, n, t.F, t.W, t.K, t.cap, t.sps, held, t.next, windows, int(flush),
                                int(t.dropped != 0), t.shift, drop, t.gate, t.bw, int(t.clock), float(halves),
                                t.dropped//t.W, group, relock, grid, delta)
        if n:
            steps.append(self.step("timing", "append", {0: u(), 1: data, 2: a}, self._groups(t.rows*n)))
            t.held += n
        if flush:
            whole = max(0, -(-t.held//t.W) - t.next)
        else:
            whole = max(0, (t.held - REACH - 1)//t.W - t.next)
        whole = min(whole, t.K)
        uw = u(windows=whole, held=t.held)
        x_, y_ = self._grid(t.rows)
        steps.append(self.step("timing", "track" if t.mat is None else "track_mat", {0: uw, 1: a, 3: t.state, 4: t.rec, 5: t.counts}, (x_, y_)))
        steps.append(self.step("timing", "read_symbols", {0: uw, 1: a, 2: t.out, 4: t.rec, 5: t.counts},
                               self._groups(t.rows*t.cap)))
        t.next += whole
        drop = max(0, t.next - 1)*t.W # (the window before the next one stays)
        t.shift = drop
        if drop:
            steps.append(self.step("timing", "move_down", {0: u(drop=drop, held=t.held), 1: a, 2: b},
                                   self._groups(t.rows*t.F)))
            t.fifo = [b, a]
            t.held -= drop
            t.next -= drop//t.W
            t.dropped += drop
        self.run(steps, clear=clear)
        return Rows_(self, DeviceArray(self, t.out, (t.rows, t.cap), np.complex64, []), t.counts)

    @operation
    def _carrier(self, s, symbols, flush):
        steps = []
        incap, data, arrived = 0, s.none, s.none
        if symbols is not None:
            rows, incap = symbols.data.shape
            if rows != s.rows or incap > s.incap:
                raise ValueError(f"carrier: {s.rows} rows of {s.incap} symbols at most, not {(rows, incap)}")
            steps += symbols.data.steps
            symbols.data.steps = []
            data, arrived = symbols.data.buffer, symbols.counts
        a, b = s.fifo
        u = self.uniform(s.rows, incap, s.F, s.W, s.K, s.cap, s.order, s.group, 0, s.NF, s.NL, s.relock, s.Lb,
                         int(flush), s.offset, s.gate, s.bw)
        if incap:
            steps.append(self.step("carrier", "append", {0: u, 1: data, 2: a, 3: s.state, 6: arrived},
                                   self._groups(s.rows*incap)))
        steps.append(self.step("carrier", "plan", {0: u, 3: s.state, 9: s.slot, 10: s.sizes}, 1))
        steps.append(self.step("carrier", "list_rows", {0: u, 12: s.slot, 13: s.listed}, self._groups(s.rows)))
        def transforms(pad, spec, size, per, tag, first):
            """The padding of the listed rows and their FFTs, sized by `plan`"""
            p, bg, _ = self.step("carrier", pad, {0: u, 1: a, 2: spec, 3: s.state, 6: arrived, 11: s.listed,
                                                  12: s.slot}, 1)
            out = [(p, bg, (s.sizes, 12*first))]
            more, result = self._transform(spec, size, s.rows*per, 1.0, f"carrier{id(s)}_{tag}")
            span = 1
            for p, bg, _ in more:
                radix = 4 if span*4 <= size else 2
                out.append((p, bg, (s.sizes, 12*(first + (1 if radix == 4 else 2)))))
                span *= radix
            return out, result
        more, spec = transforms("pad", s.spec, s.NF, s.K, "", 0)
        steps += more
        more, long_spec = transforms("pad_long", s.long, s.NL, s.Lb, "long_", 3)
        steps += more
        steps.append(self.step("carrier", "track", {0: u, 1: a, 3: s.state, 4: s.rec, 5: s.counts, 6: arrived,
                                                    7: spec, 8: long_spec, 12: s.slot}, self._grid(s.rows)))
        steps.append(self.step("carrier", "turn_back", {0: u, 1: a, 2: s.out, 3: s.state, 4: s.rec, 5: s.counts},
                               self._groups(s.rows*s.cap)))
        steps.append(self.step("carrier", "move_down", {0: u, 1: a, 2: b, 3: s.state}, self._groups(s.rows*s.F)))
        s.fifo = [b, a]
        self.run(steps)
        return Rows_(self, DeviceArray(self, s.out, (s.rows, s.cap), np.complex64, []), s.counts)
