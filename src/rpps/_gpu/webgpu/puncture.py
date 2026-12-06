"""Where a punctured convolutional code's stream starts, over rows on the device (puncture.wgsl, viterbi.wgsl): the host
stage rpps.sync.Puncture is the reference"""
import numpy as np

from .core import DeviceArray, operation
from .loops import Rows_


class PunctureRows:
    """push(soft values as Rows_ of float32, flush) gives them aligned and turned, as Rows_: nothing until a row has
    decided. decided() reads each row's (offset, turn, windows tried), (-1, -1, n) while it has not"""
    def __init__(self, core, rows, pred, masks, inputs, puncture, invert, rotations, period, window, max_windows,
                 decisive, equivalent, incap, outcap):
        S = len(inputs)
        outs = len(puncture) if puncture is not None else (len(invert) if invert is not None
                                                          else int(np.max(masks)).bit_length())
        pattern = np.ones((outs, 1), bool) if puncture is None else np.asarray(puncture, bool)
        P = pattern.shape[1]
        rank, per = np.full(outs*P, -1, np.int32), 0
        for t in range(P):
            for i in range(outs):
                if pattern[i, t]:
                    rank[t*outs + i] = per
                    per += 1
        k = 1 if rotations is None else len(rotations[0][0])
        turns = [(tuple(range(k)), (False,)*k)] if rotations is None else rotations
        R, H = len(turns), len(turns)*int(period)
        n = int(window)//int(np.lcm(period, k))*int(np.lcm(period, k))
        if S > 256 or H > 64 or n < per:
            raise ValueError(f"puncture_rows: {S} states, {H} hypotheses, windows of {n} are not for this kernel")
        self.core, self.rows, self.S, self.outs, self.P = core, int(rows), S, outs, P
        self.period, self.k, self.R, self.H, self.n = int(period), k, R, H, n
        self.max_windows, self.decisive, self.equivalent = int(max_windows), float(decisive), float(equivalent)
        self.incap = int(incap)
        self.T = n//per*P
        # (held until decided: max_windows windows and the period after them)
        self.F = self.max_windows*n + self.period + self.incap + k
        self.cap = self.F if outcap is None else min(int(outcap), self.F)//k*k
        if outcap is not None and self.cap < min(self.incap + self.period + k, self.F//k*k):
            raise ValueError(f"puncture_rows: an output of {outcap} does not keep up with {incap} values a push")
        self.Wn = self.max_windows
        words = self.rows*H*self.Wn
        tw = (self.T + 31)//32
        sizes = (4*words*self.T*outs, 4*words*tw*S, 4*self.rows*self.F)
        if max(sizes) > core.max_binding or words > core.max_groups**2:
            raise ValueError(f"puncture_rows: the trials of {self.rows} rows are more than this device binds")
        branch = np.ascontiguousarray(np.concatenate((pred, masks), axis=1), np.uint32)
        first = np.ascontiguousarray(np.stack((np.r_[0.0, np.full(S - 1, 1e30)], inputs), axis=1), np.float32)
        after = np.zeros((S, 2, 2), np.uint32) # the coder: [state, input] -> (state, code bits)
        for s2 in range(S):
            for j in range(2):
                after[pred[s2][j], inputs[s2]] = (s2, masks[s2][j])
        turn = np.array([[(p, f) for p, f in zip(*r)] for r in turns], np.uint32)
        sign = np.ones(outs) if invert is None else invert
        new = core._new

        def constant(a):
            a = np.ascontiguousarray(a)
            b = new(a.nbytes)
            core.write(b, a)
            return b
        self.branch, self.first, self.after = constant(branch), constant(first), constant(after)
        self.turns, self.rank, self.sign = constant(turn), constant(rank), constant(np.asarray(sign, np.float32))
        self.fifo = [new(4*self.rows*self.F), new(4*self.rows*self.F)]
        self.state, self.counts, self.out = new(32*self.rows), new(4*self.rows), new(4*self.rows*self.cap)
        self.slot, self.listed, self.sizes = new(4*self.rows), new(4*self.rows), new(64)
        self.llr, self.decided_bits, self.scratch = new(sizes[0]), new(4*words*tw), new(sizes[1])
        self.wrong, self.totals, self.none = new(4*words), new(4*self.rows*H), new(4*self.rows)
        self.words, self.tw = words, tw

    def push(self, soft, flush=False):
        return self.core._puncture_rows(self, soft, bool(flush))

    def kept(self):
        return [(self.fifo[0], 4*self.F), (self.state, 32)]

    def restart(self, row):
        """Row `row` as at the start of a stream: undecided"""
        self.core.clear_row(self.fifo[0], row, 4*self.F)
        self.core.clear_row(self.state, row, 32)

    def backlog(self):
        """Whether values wait for room in the output: after a flush, push(None, True) until none do (a read)"""
        s, = self.core.run([], reads=[(self.state, np.uint32, 8*self.rows)])
        s = s.reshape(self.rows, 8)
        return bool(np.any(((s[:, 3] & 1) != 0) & (s[:, 0] >= self.k)))

    def decided(self):
        s, = self.core.run([], reads=[(self.state, np.uint32, 8*self.rows)])
        s = s.reshape(self.rows, 8).astype(np.int64)
        done = (s[:, 3] & 1) != 0
        return [(int(h % self.period), int(h//self.period), int(w)) if d else (-1, -1, int(w))
                for h, w, d in zip(s[:, 2], s[:, 1], done)]


class Puncture:
    def puncture_rows(self, rows, pred, masks, inputs, puncture=None, invert=None, rotations=None, period=2, window=4000,
                      max_windows=8, decisive=0.5, equivalent=0.02, incap=16384, outcap=None):
        """A PunctureRows: the trellis, puncture and invert as viterbi_rows takes them; rotations [(perm, flip)] of a
        symbol's bits (rpps.symbol.mapping.bit_rotations); period: coded bits of a puncture period; window: coded bits a
        trial; outcap: the most values a row gives a push (the rest wait: backlog()); None: all
        that is held. The rest as rpps.sync.Puncture's"""
        return PunctureRows(self, rows, pred, masks, inputs, puncture, invert, rotations, period, window, max_windows,
                            decisive, equivalent, incap, outcap)

    @operation
    def _puncture_rows(self, p, soft, flush):
        steps = []
        incap, data, arrived = 0, p.none, p.none
        if soft is not None:
            rows, incap = soft.data.shape
            if rows != p.rows or incap > p.incap:
                raise ValueError(f"puncture: {p.rows} rows of {p.incap} values at most, not {(rows, incap)}")
            steps += soft.data.steps
            soft.data.steps = []
            data, arrived = soft.data.buffer, soft.counts
        a, b = p.fifo
        u = self.uniform(p.rows, incap, p.F, p.n, p.period, p.k, p.R, p.H, p.Wn, p.T, p.outs, p.P, int(flush),
                         p.max_windows, p.decisive, p.equivalent, p.cap)

        def step(entry, bind, groups):
            return self.step("puncture", entry, {0: u, **bind}, groups)

        def sized(st, which):
            return (st[0], st[1], (p.sizes, 12*which))
        if incap:
            steps.append(step("append", {1: data, 2: a, 3: p.state, 4: arrived}, self._groups(p.rows*incap)))
        steps.append(step("plan", {3: p.state, 4: arrived, 5: p.slot, 6: p.sizes}, 1))
        steps.append(step("list_rows", {7: p.slot, 8: p.listed}, self._groups(p.rows)))
        steps.append(sized(step("cut", {1: a, 2: p.llr, 3: p.state, 4: arrived, 7: p.slot, 9: p.listed, 10: p.turns,
                                        11: p.rank, 12: p.sign}, 1), 0))
        entries = [self.uniform(p.S, p.T, p.outs, p.words, p.tw, 0xffffffff, p.tw), p.llr, p.branch, p.first,
                   p.scratch, p.decided_bits]
        steps.append(self.step("viterbi", "decode", dict(enumerate(entries)), (p.sizes, 12)))
        steps.append(sized(step("compare", {1: a, 3: p.state, 4: arrived, 7: p.slot, 9: p.listed, 10: p.turns,
                                            11: p.rank, 12: p.sign, 13: p.decided_bits, 14: p.after, 15: p.wrong}, 1), 2))
        steps.append(step("choose", {3: p.state, 4: arrived, 5: p.slot, 11: p.rank, 15: p.wrong, 16: p.counts,
                                     17: p.totals}, p.rows))
        steps.append(step("emit", {1: a, 2: p.out, 3: p.state, 10: p.turns}, self._groups(p.rows*p.cap)))
        steps.append(step("move_down", {1: a, 2: b, 3: p.state}, self._groups(p.rows*p.F)))
        steps.append(step("settle", {3: p.state}, (p.rows + 63)//64))
        p.fifo = [b, a]
        self.run(steps)
        return Rows_(self, DeviceArray(self, p.out, (p.rows, p.cap), np.float32, []), p.counts)
