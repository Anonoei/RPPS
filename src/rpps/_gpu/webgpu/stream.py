"""A convolutional code's stream over rows, decoded on the device (stream.wgsl, viterbi.wgsl): blocks of `block` trellis
steps with `overlap` more either side, each a Viterbi of its own, starting from no state and ending in its best. So the
bits are the same however the stream is cut; they differ from one continuous Viterbi only where the channel is bad enough
for the overlap not to settle the path"""
import numpy as np

from .. import settings
from .core import DeviceArray, operation
from .loops import Rows_


class ViterbiRows:
    """push(soft values as Rows_ of float32, flush) gives the decoded bits as Rows_ (a u32 a bit)"""
    def __init__(self, core, rows, pred, masks, inputs, puncture, invert, block, overlap, incap):
        S, n = len(inputs), int(np.max(masks)).bit_length() if puncture is None else len(puncture)
        n = len(puncture) if puncture is not None else (len(invert) if invert is not None else n)
        pattern = np.ones((n, 1), bool) if puncture is None else np.asarray(puncture, bool)
        P = pattern.shape[1]
        rank, per = np.full(n*P, -1, np.int32), 0
        for t in range(P):
            for i in range(n):
                if pattern[i, t]:
                    rank[t*n + i] = per
                    per += 1
        if S > 256:
            raise ValueError(f"viterbi_rows: up to 256 states, not {S}")
        up = lambda v: -(-int(v)//P)*P
        self.core, self.rows, self.n, self.P, self.per, self.S = core, int(rows), n, P, per, S
        self.D, self.L, self.incap = up(block), up(overlap), int(incap)
        self.T = self.D + 2*self.L
        self.F = (self.T//P + 1)*per + self.incap
        self.K = self.F//per*P//self.D + 1
        self.cap = self.K*self.D
        new = core._new
        branch = np.ascontiguousarray(np.concatenate((pred, masks), axis=1), np.uint32)
        first = np.ascontiguousarray(np.stack((np.zeros(S), inputs), axis=1), np.float32)
        sign = np.ascontiguousarray(np.ones(n) if invert is None else invert, np.float32)
        self.tables = []
        for a in (branch, first, rank, sign):
            b = new(a.nbytes)
            core.write(b, a)
            self.tables.append(b)
        self.fifo = [new(4*self.rows*self.F), new(4*self.rows*self.F)]
        self.state, self.counts, self.out = new(16*self.rows), new(4*self.rows), new(4*self.rows*self.cap)
        start = np.zeros((self.rows, 4), np.uint32)
        start[:, 0] = self.L//P*per # (erasures before the stream: the first block's overlap)
        core.write(self.state, start)
        self.start = start[0]
        words = self.rows*self.K
        self.tw = (self.T + 31)//32
        self.llr, self.decided = new(4*words*self.T*n), new(4*words*self.tw)
        # (words in a dispatch: a multiple of 64, so each run's part of a buffer starts where a binding may)
        most = max(64, min(core.max_binding//(4*self.tw*S), settings.webgpu.VITERBI_STEPS//self.T)//64*64)
        self.most = min(most, words)
        self.scratch = new(4*self.most*self.tw*S)
        self.none = new(4*self.rows)
        self.chunks = -(-words//self.most)
        self.slot, self.word = new(4*self.rows), new(4*words)
        self.sizes = new(12*(1 + self.chunks))
        if 4*words*self.T*n > core.max_binding:
            raise ValueError(f"viterbi_rows: {self.rows} rows of {self.incap} values are more than this device binds")

    def push(self, soft, flush=False):
        return self.core._viterbi_rows(self, soft, bool(flush))

    def kept(self):
        return [(self.fifo[0], 4*self.F), (self.state, 16)]

    def restart(self, row):
        """Row `row` as at the start of a stream"""
        self.core.clear_row(self.fifo[0], row, 4*self.F)
        self.core.clear_row(self.state, row, 16, self.start)


class Stream:
    def viterbi_rows(self, rows, pred, masks, inputs, puncture=None, invert=None, block=1024, overlap=128, incap=16384):
        """A ViterbiRows of a trellis of up to 256 states with two branches into each: pred (S, 2), masks (S, 2) the code
        bits each branch sends (bit i: output i), inputs (S,); puncture (n, period) of what is sent, invert (n,) of +1 and
        -1; block and overlap in trellis steps (rounded up to whole periods); incap: the most values a push brings a row"""
        return ViterbiRows(self, rows, pred, masks, inputs, puncture, invert, block, overlap, incap)

    @operation
    def _viterbi_rows(self, v, soft, flush):
        steps = []
        incap, data, arrived = 0, v.none, v.none
        if soft is not None:
            rows, incap = soft.data.shape
            if rows != v.rows or incap > v.incap:
                raise ValueError(f"viterbi: {v.rows} rows of {v.incap} values at most, not {(rows, incap)}")
            steps += soft.data.steps
            soft.data.steps = []
            data, arrived = soft.data.buffer, soft.counts
        a, b = v.fifo
        branch, first, rank, sign = v.tables
        u = self.uniform(v.rows, incap, v.F, v.n, v.P, v.per, v.D, v.L, v.K, v.cap, int(flush), v.most, v.chunks)
        words = v.rows*v.K
        if incap:
            steps.append(self.step("stream", "append", {0: u, 1: data, 2: a, 3: v.state, 4: arrived},
                                   self._groups(v.rows*incap)))
        steps.append(self.step("stream", "ready", {0: u, 3: v.state, 4: arrived, 9: v.counts}, (v.rows + 63)//64))
        steps.append(self.step("stream", "plan", {0: u, 3: v.state, 10: v.slot, 11: v.word, 12: v.sizes}, 1))
        p, bg, _ = self.step("stream", "cut", {0: u, 1: a, 2: v.llr, 3: v.state, 5: rank, 6: sign, 10: v.slot,
                                               11: v.word}, 1)
        steps.append((p, bg, (v.sizes, 0)))
        for q, at in enumerate(range(0, words, v.most)):
            m = min(v.most, words - at)
            entries = [self.uniform(v.S, v.T, v.n, m, v.tw, 0xffffffff, v.tw),
                       (v.llr, 4*at*v.T*v.n, 4*m*v.T*v.n), branch, first, v.scratch, (v.decided, 4*at*v.tw, 4*m*v.tw)]
            steps.append(self.step("viterbi", "decode", dict(enumerate(entries)), (v.sizes, 12*(1 + q))))
        steps.append(self.step("stream", "gather", {0: u, 3: v.state, 7: v.decided, 8: v.out, 10: v.slot},
                               self._groups(v.rows*v.cap)))
        steps.append(self.step("stream", "move_down", {0: u, 1: a, 2: b, 3: v.state}, self._groups(v.rows*v.F)))
        steps.append(self.step("stream", "settle", {0: u, 3: v.state}, (v.rows + 63)//64))
        v.fifo = [b, a]
        self.run(steps)
        return Rows_(self, DeviceArray(self, v.out, (v.rows, v.cap), np.uint32, []), v.counts)
