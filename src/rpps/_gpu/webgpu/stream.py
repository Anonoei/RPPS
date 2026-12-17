"""A convolutional code's stream over rows, decoded on the device (stream.wgsl, viterbi.wgsl): blocks of `block` trellis
steps with `overlap` more either side, each a Viterbi of its own, starting from no state and ending in its best. So the
bits are the same however the stream is cut; they differ from one continuous Viterbi only where the channel is bad enough
for the overlap not to settle the path"""
import numpy as np

from ... import _strings
from .. import settings
from .core import operation
from .stage import RowStage

_s = _strings.of(__name__)


class ViterbiRows(RowStage):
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
            raise ValueError(_s.viterbi_rows_up_to_256_states(s=S))
        up = lambda v: -(-int(v)//P)*P
        super().__init__(core, rows)
        self.n, self.P, self.per, self.S = n, P, per, S
        self.D, self.L, self.incap = up(block), up(overlap), int(incap)
        self.T = self.D + 2*self.L
        self.F = (self.T//P + 1)*per + self.incap
        self.K = self.F//per*P//self.D + 1
        self.cap = self.K*self.D
        branch = np.ascontiguousarray(np.concatenate((pred, masks), axis=1), np.uint32)
        first = np.ascontiguousarray(np.stack((np.zeros(S), inputs), axis=1), np.float32)
        sign = np.ascontiguousarray(np.ones(n) if invert is None else invert, np.float32)
        self.tables = []
        for a in (branch, first, rank, sign):
            self.tables.append(self.constant(a))
        start = np.zeros(4, np.uint32)
        start[0] = self.L//P*per # (erasures before the stream: the first block's overlap)
        self.fifo, self.state = self.state_of(4*self.F, pair=True), self.state_of(16, start)
        self.counts, self.out = self.buffer(4*self.rows), self.buffer(4*self.rows*self.cap)
        words = self.rows*self.K
        self.tw = (self.T + 31)//32
        self.llr, self.decided = self.buffer(4*words*self.T*n), self.buffer(4*words*self.tw)
        # (words in a dispatch: a multiple of 64, so each run's part of a buffer starts where a binding may)
        most = max(64, min(core.max_binding//(4*self.tw*S), settings.webgpu.VITERBI_STEPS//self.T)//64*64)
        self.most = min(most, words)
        self.scratch = self.buffer(4*self.most*self.tw*S)
        self.none = self.buffer(4*self.rows)
        self.chunks = -(-words//self.most)
        self.slot, self.word = self.buffer(4*self.rows), self.buffer(4*words)
        self.sizes = self.buffer(12*(1 + self.chunks))
        if 4*words*self.T*n > core.max_binding:
            raise ValueError(_s.viterbi_rows_rows_of_values_are(rows=self.rows, incap=self.incap))

    @operation
    def push(self, soft, flush=False):
        """soft: Rows_ of float32, `incap` a row at most, or None at the end"""
        steps, data, arrived, incap = self.rows_in(soft, self.incap)
        flush = bool(flush)
        a, b = self.fifo.buffer, self.fifo.other
        branch, first, rank, sign = self.tables
        u = self.core.uniform(self.rows, incap, self.F, self.n, self.P, self.per, self.D, self.L, self.K, self.cap, int(flush), self.most, self.chunks)
        words = self.rows*self.K
        if incap:
            steps.append(self.step("stream", "append", {0: u, 1: data, 2: a, 3: self.state.buffer, 4: arrived},
                                   self.core.groups(self.rows*incap)))
        steps.append(self.step("stream", "ready", {0: u, 3: self.state.buffer, 4: arrived, 9: self.counts}, (self.rows + 63)//64))
        steps.append(self.step("stream", "plan", {0: u, 3: self.state.buffer, 10: self.slot, 11: self.word, 12: self.sizes}, 1))
        p, bg, _ = self.step("stream", "cut", {0: u, 1: a, 2: self.llr, 3: self.state.buffer, 5: rank, 6: sign, 10: self.slot,
                                               11: self.word}, 1)
        steps.append((p, bg, (self.sizes, 0)))
        for q, at in enumerate(range(0, words, self.most)):
            m = min(self.most, words - at)
            entries = [self.core.uniform(self.S, self.T, self.n, m, self.tw, 0xffffffff, self.tw),
                       (self.llr, 4*at*self.T*self.n, 4*m*self.T*self.n), branch, first, self.scratch, (self.decided, 4*at*self.tw, 4*m*self.tw)]
            steps.append(self.step("viterbi", "decode", dict(enumerate(entries)), (self.sizes, 12*(1 + q))))
        steps.append(self.step("stream", "gather", {0: u, 3: self.state.buffer, 7: self.decided, 8: self.out, 10: self.slot},
                               self.core.groups(self.rows*self.cap)))
        steps.append(self.step("stream", "move_down", {0: u, 1: a, 2: b, 3: self.state.buffer}, self.core.groups(self.rows*self.F)))
        steps.append(self.step("stream", "settle", {0: u, 3: self.state.buffer}, (self.rows + 63)//64))
        self.fifo.flip()
        self.core.run(steps)
        return self.rows_out(self.out, self.counts, self.cap, np.uint32)


class Stream:
    def viterbi_rows(self, rows, pred, masks, inputs, puncture=None, invert=None, block=1024, overlap=128, incap=16384):
        """A ViterbiRows of a trellis of up to 256 states with two branches into each: pred (S, 2), masks (S, 2) the code
        bits each branch sends (bit i: output i), inputs (S,); puncture (n, period) of what is sent, invert (n,) of +1 and
        -1; block and overlap in trellis steps (rounded up to whole periods); incap: the most values a push brings a row"""
        return ViterbiRows(self, rows, pred, masks, inputs, puncture, invert, block, overlap, incap)
