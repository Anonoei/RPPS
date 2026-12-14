"""Where a punctured convolutional code's stream starts, over rows on the device (puncture.wgsl, viterbi.wgsl): the host
stage rpps.sync.Puncture is the reference"""
import numpy as np

from .core import operation
from .stage import RowStage


def _memory(pred, inputs):
    """The input bits after which a coder's state no longer depends on where it started (a shift register's length); 0:
    there is no such number (a recursive code)"""
    S = len(inputs)
    after = np.zeros((S, 2), np.int64)
    for s2 in range(S):
        for j in range(2):
            after[pred[s2][j], inputs[s2]] = s2
    sets = {frozenset(range(S))}
    for m in range(1, S.bit_length()):
        sets = {frozenset(after[list(s), b].tolist()) for s in sets for b in (0, 1)}
        if all(len(s) == 1 for s in sets):
            return m
    return 0


class PunctureRows(RowStage):
    """push(soft values as Rows_ of float32, flush) gives them aligned and turned, as Rows_: nothing until a row has
    decided. decided() reads each row's (offset, turn, windows tried), (-1, -1, n) while it has not"""
    def __init__(self, core, rows, pred, masks, inputs, puncture, invert, rotations, period, window, max_windows,
                 decisive, equivalent, check, lost, incap, outcap):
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
        super().__init__(core, rows)
        self.S, self.outs, self.P = S, outs, P
        self.period, self.k, self.R, self.H, self.n = int(period), k, R, H, n
        self.max_windows, self.decisive, self.equivalent = int(max_windows), float(decisive), float(equivalent)
        self.check, self.lost = int(check), float(lost)
        self.warm = _memory(pred, inputs)
        self.incap = int(incap)
        self.T = n//per*P
        # (held until decided: max_windows windows and the period after them; a row that lost its lock holds the rest
        # of that push till the next)
        if self.incap > self.check*n: # (a check a push: more would pile up)
            raise ValueError(f"puncture_rows: a push of {self.incap} values is over the {self.check} windows between checks")
        self.F = self.max_windows*n + self.period + 2*self.incap + k
        self.cap = (self.F + self.period + k - 1)//k*k if outcap is None else min(int(outcap), self.F)//k*k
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
        constant = self.constant
        self.branch, self.first, self.after = constant(branch), constant(first), constant(after)
        self.turns, self.rank, self.sign = constant(turn), constant(rank), constant(np.asarray(sign, np.float32))
        self.fifo, self.state = self.state_of(4*self.F, pair=True), self.state_of(64)
        self.counts, self.out = self.buffer(4*self.rows), self.buffer(4*self.rows*self.cap)
        self.slot, self.listed, self.sizes = self.buffer(4*self.rows), self.buffer(4*words), self.buffer(64)
        self.llr, self.decided_bits, self.scratch = self.buffer(sizes[0]), self.buffer(4*words*tw), self.buffer(sizes[1])
        self.wrong, self.totals, self.none = self.buffer(4*words), self.buffer(4*self.rows*H), self.buffer(4*self.rows)
        self.words, self.tw = words, tw

    @operation
    def push(self, soft, flush=False):
        """soft: Rows_ of float32, `incap` a row at most, or None at the end"""
        steps, data, arrived, incap = self.rows_in(soft, self.incap)
        flush = bool(flush)
        a, b = self.fifo.buffer, self.fifo.other
        u = self.core.uniform(self.rows, incap, self.F, self.n, self.period, self.k, self.R, self.H, self.Wn, self.T, self.outs, self.P, int(flush),
                         self.max_windows, self.decisive, self.equivalent, self.cap, self.check, self.lost, self.warm)

        def step(entry, bind, groups):
            return self.step("puncture", entry, {0: u, **bind}, groups)

        def sized(st, which):
            return (st[0], st[1], (self.sizes, 12*which))
        if incap:
            steps.append(step("append", {1: data, 2: a, 3: self.state.buffer, 4: arrived}, self.core.groups(self.rows*incap)))
        steps.append(step("plan", {3: self.state.buffer, 4: arrived, 5: self.slot, 6: self.sizes, 8: self.listed}, 1))
        steps.append(sized(step("cut", {1: a, 2: self.llr, 3: self.state.buffer, 4: arrived, 7: self.slot, 9: self.listed, 10: self.turns,
                                        11: self.rank, 12: self.sign}, 1), 0))
        entries = [self.core.uniform(self.S, self.T, self.outs, self.words, self.tw, 0xffffffff, self.tw), self.llr, self.branch, self.first,
                   self.scratch, self.decided_bits]
        steps.append(self.step("viterbi", "decode", dict(enumerate(entries)), (self.sizes, 12)))
        steps.append(sized(step("compare", {1: a, 3: self.state.buffer, 4: arrived, 7: self.slot, 9: self.listed, 10: self.turns,
                                            11: self.rank, 12: self.sign, 13: self.decided_bits, 14: self.after, 15: self.wrong}, 1), 2))
        steps.append(step("choose", {3: self.state.buffer, 4: arrived, 5: self.slot, 11: self.rank, 15: self.wrong, 16: self.counts,
                                     17: self.totals}, self.rows))
        steps.append(step("emit", {1: a, 2: self.out, 3: self.state.buffer, 10: self.turns}, self.core.groups(self.rows*self.cap)))
        steps.append(step("move_down", {1: a, 2: b, 3: self.state.buffer}, self.core.groups(self.rows*self.F)))
        steps.append(step("settle", {3: self.state.buffer}, (self.rows + 63)//64))
        self.fifo.flip()
        self.core.run(steps)
        return self.rows_out(self.out, self.counts, self.cap, np.float32)

    def backlog(self):
        """Whether values wait for room in the output: after a flush, push(None, True) until none do (a read)"""
        s = self.on_host(self.state, 16)
        return bool(np.any((((s[:, 3] & 1) != 0) & (s[:, 0] >= s[:, 9] + self.k)) | ((s[:, 3] & 4) != 0)))

    def decided(self):
        s = self.on_host(self.state, 16).astype(np.int64)
        done = (s[:, 3] & 1) != 0
        return [(int(h % self.period), int(h//self.period), int(w)) if d else (-1, -1, int(w))
                for h, w, d in zip(s[:, 2], s[:, 1], done)]


class Puncture:
    def puncture_rows(self, rows, pred, masks, inputs, puncture=None, invert=None, rotations=None, period=2, window=4000,
                      max_windows=8, decisive=0.5, equivalent=0.02, check=32, lost=0.8, incap=16384, outcap=None):
        """A PunctureRows: the trellis, puncture and invert as viterbi_rows takes them; rotations [(perm, flip)] of a
        symbol's bits (rpps.symbol.mapping.bit_rotations); period: coded bits of a puncture period; window: coded bits a
        trial; outcap: the most values a row gives a push (the rest wait: backlog()); None: all
        that is held. The rest as rpps.sync.Puncture's"""
        return PunctureRows(self, rows, pred, masks, inputs, puncture, invert, rotations, period, window, max_windows,
                            decisive, equivalent, check, lost, incap, outcap)
