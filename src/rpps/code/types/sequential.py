"""Sequential decoding of convolutional codes whose trellis is too large to build (K = 32: 2^31 states)"""
import heapq

import numpy as np

from ... import _accel
from ._code import _code, register, as_llr
from .conv import conv, generators_of, termination_of
from .viterbi import viterbi
from .soft import HARD_LLR, information

SCALE = 1024     # Metric units per bit: the search adds integers, so the C++ kernel takes the same path
MAX_OUTPUTS = 12 # Outputs per step: a table of 2^n branch metrics per step
BIAS = 0.9       # The default bias over the code rate (rate 1/2, K = 32: a fifth fewer frames fail at 2 dB than at 1.0)

@register("sequential")
class sequential(_code):
    """Stack (Zigangirov-Jelinek) decoder of a rate 1/n convolutional code of constraint length up to 64: the code tree
    is walked best path first, its states made as they are reached, so the work depends on the noise and not on 2^K

    The path metric is Fano's: per sent bit log2 P(y|x)/P(y) - `bias` (default 0.9 of the code rate), from the LLRs. A
    frame is decoded when its best path reaches the end; `nodes` expansions per message bit is the budget, past which it
    fails (the work is Pareto distributed: near the cutoff rate, a few frames take most of it). A larger budget decodes
    more frames at low SNR, at up to about 100 bytes of memory per expansion (a failing frame, per thread).
    With a zero tail and a long constraint length the paths that finish are close to maximum likelihood.
    WSPR (50 bits in 162): one frame in ten fails at Eb/N0 2.0, 1.6 and 1.2 dB with nodes 1000, 10 000 and 100 000
    (0.5, 12, 95 ms a frame there or near it), against about 0.4 dB for the best code of that length (normal
    approximation).

    Two uses, one set of keys (`generator`, `constraint`, `invert`, as `conv` has them):

    - a block code (a definition with "length", the message bits): words of (length + K - 1) n bits ("termination":
      "zero", the default; "truncated" sends no tail and protects its last bits little), each with its own status.
      "layout" and "puncture" are those of any block code (rpps.code.types.layout)
    - the "decoder" of a convolutional definition: the stream is one frame, collected until it is flushed
      ("puncture" the (n, P) pattern; "termination": "zero" or "truncated")

    "margin" (bits, default None): also fail a finished path whose information density is not above the message bits by
    this much (rpps.code.types.soft): a code without a CRC (WSPR) otherwise gives a word for noise whenever the budget
    reaches the end. LLRs should be calibrated, both for it and for the bias. Hard input is taken as LLRs of +-ln 19.

    decode(x, status=True): per frame, the sent bits that differ from the word chosen, or -1 (budget spent, or rejected
    by `margin`; the bits are then the best the search had, zeros past where it got).
    """
    soft = True
    stream = False # Whole frames

    @classmethod
    def from_config(cls, log, obj):
        length = obj.get("length")
        term = termination_of(obj) if length is None or "termination" in obj else "zero"
        pattern = obj.get("puncture") if length is None else None # (a block definition's is a list of positions: layout's)
        return cls(log, generators_of(obj), obj["constraint"], length, pattern, term, obj.get("invert"),
                   obj.get("nodes", 2000), obj.get("bias"), obj.get("margin"))

    def __init__(self, log, generator, constraint, length=None, puncture=None, termination="zero", invert=None,
                 nodes=2000, bias=None, margin=None):
        gen = np.asarray(generator, dtype=bool)
        n, K = len(gen), int(constraint)
        gen = gen.reshape(n, K)
        if termination == "tailbiting":
            raise ValueError("sequential: a tail-biting code has no known start, termination \"zero\" or \"truncated\"")
        if not 2 <= K <= 64:
            raise ValueError(f"sequential: constraint length {K}, 2..64")
        if n > MAX_OUTPUTS:
            raise ValueError(f"sequential: rate 1/{n}, at most 1/{MAX_OUTPUTS}")
        if length is not None and puncture is not None:
            raise ValueError("sequential: a block of a punctured code says which positions it does not send (layout)")
        self.con, self.outputs, self.gen = K, n, gen.astype(np.uint8)
        self.length = None if length is None else int(length)
        self.puncture = None if puncture is None else np.asarray(puncture, dtype=bool)
        self.invert = None if invert is None or not any(invert) else np.where(np.asarray(invert, dtype=bool), -1.0, 1.0)
        self.termination = termination
        self.tail = K - 1 if termination == "zero" else 0
        self.nodes, self.bias, self.margin = int(nodes), bias, margin
        if self.nodes < 1:
            raise ValueError("sequential: nodes (expansions per message bit) of 1 or more")
        self.taps = np.array([sum(1 << i for i in range(K) if gen[j, i]) for j in range(n)], dtype=np.uint64)
        if self.length is None:
            super().__init__(log, None, 1, n)
        else:
            super().__init__(log, None, self.length, (self.length + self.tail)*n)
        self._encoder = conv(self.log, 1, n, gen, K, puncture, termination, invert)

    def encode(self, bits, state=None, final=True):
        if self.length is None:
            return self._encoder.encode(bits, state, final)
        b = np.asarray(bits).astype(bool).reshape(-1)
        b = np.concatenate((b, np.zeros((-len(b)) % self.length, dtype=bool))).reshape(-1, self.length)
        if not len(b):
            return np.zeros(0, dtype=bool)
        return self._encoder.encode_batch(b).reshape(-1)

    def encode_batch(self, bits):
        return self._encoder.encode_batch(bits)

    def _frames(self, llr):
        """LLRs as (frames, steps, n), and which of them were sent (steps, n)"""
        n = self.outputs
        if self.length is not None:
            T = self.length + self.tail
            return llr[:len(llr)//self.den*self.den].reshape(-1, T, n), np.ones((T, n), dtype=bool)
        full = viterbi.depuncture(self, llr)
        sent = viterbi.depuncture(self, np.ones(len(llr))) != 0
        return full[None] if len(full) else full.reshape(0, 0, n), sent

    def _metrics(self, frames, sent):
        """Branch metrics (frames, steps, 2^n) of every output pattern (output 0 its most significant bit)"""
        n = self.outputs
        bias = self.bias if self.bias is not None else BIAS*len(sent)/max(1, np.count_nonzero(sent))
        v = frames if self.invert is None else frames*self.invert
        bit = lambda s: np.where(sent[None], 1.0 - np.logaddexp(0.0, -s)/np.log(2.0) - bias, 0.0)
        zero = np.rint(SCALE*bit(v)).astype(np.int64)
        one = np.rint(SCALE*bit(-v)).astype(np.int64)
        patterns = (np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1 # (2^n, n)
        return zero @ (1 - patterns.T) + one @ patterns.T

    def _decode(self, bits, soft=None):
        frames, sent = self._frames(as_llr(bits, soft, HARD_LLR))
        W, T = frames.shape[:2]
        info = max(0, T - self.tail)
        if not W or not info:
            return np.zeros(0, dtype=bool), (np.zeros(0, dtype=int) if self.length is not None else np.array([-1]*W, dtype=int))
        paths, done = self._search(self._metrics(frames, sent), info)
        llr = frames.reshape(W, -1)
        # The word of each path as sent (the whole of it: the tail's zeros included)
        full = self._outputs(paths).reshape(W, -1)
        mask = sent.reshape(-1)
        errors = np.count_nonzero(((llr < 0) != full) & mask, axis=1).astype(int)
        if self.margin is not None:
            done = done & (information(np.where(mask, llr, 0.0), full) > info + self.margin)
        errors[~done] = -1
        return paths[:, :info].reshape(-1).astype(bool), errors

    def _outputs(self, paths):
        """The coded bits (frames, steps, n) of input paths (frames, steps), inverted outputs inverted"""
        K = self.con
        ext = np.concatenate((np.zeros((len(paths), K - 1), dtype=np.uint8), paths), axis=1)
        win = np.lib.stride_tricks.sliding_window_view(ext, K, axis=1)[:, :, ::-1] # win[w, t, i] = u[w, t-i]
        out = (win.astype(np.int64) @ self.gen.T.astype(np.int64)) & 1
        if self.invert is not None:
            out ^= (self.invert < 0).astype(np.int64)
        return out.astype(bool)

    def _search(self, metrics, info):
        """The best path of each frame: (input bits (frames, steps), which reached the end)"""
        budget = self.nodes*info
        if _accel.native is not None:
            return _accel.native.stack_decode(np.ascontiguousarray(metrics), self.taps, self.con, info, budget)
        paths = np.zeros(metrics.shape[:2], dtype=np.uint8)
        done = np.zeros(len(metrics), dtype=bool)
        for w, m in enumerate(metrics):
            done[w] = self._stack(m.tolist(), info, budget, paths[w])
        return paths, done

    def _stack(self, metrics, info, budget, path):
        """One frame: the stack algorithm (the C++ kernel stack_decode's reference). Of equal metrics the newest node
        goes first. Fills `path` with the inputs of the node that reached the end, else of the first one to get deepest"""
        T, full = len(metrics), (1 << self.con) - 1
        taps = [int(t) for t in self.taps]
        parent, state, depth = [-1], [0], [0]
        heap = [(0, 0)] # (-metric, -node)
        deepest = 0
        expanded = 0
        end, done = 0, False
        while heap:
            cost, node = heapq.heappop(heap)
            node = -node
            d = depth[node]
            if d == T:
                end, done = node, True
                break
            if expanded == budget:
                break
            expanded += 1
            for u in range(2 if d < info else 1): # The tail is zeros
                reg = ((state[node] << 1) | u) & full
                pattern = 0
                for g in taps:
                    pattern = (pattern << 1) | ((reg & g).bit_count() & 1)
                child = len(parent)
                parent.append(node)
                state.append(reg)
                depth.append(d + 1)
                if d + 1 > depth[deepest]:
                    deepest = child
                heapq.heappush(heap, (cost - metrics[d][pattern], -child))
        node = end if done else deepest
        while node:
            path[depth[node] - 1] = state[node] & 1
            node = parent[node]
        return done
