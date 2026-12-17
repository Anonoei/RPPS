import numpy as np

from ... import _accel
from .code_type import CodeType, register
from .trellis import Trellis
from ... import _strings
_s = _strings.of(__name__)

@register("fsm")
class fsm(CodeType):
    """Trellis code given as a finite state machine: P25's 1/2 and 3/4 rate trellis codes, ATSC's 8VSB trellis code

    Each step takes k input bits (most significant first) in state s, sends the n-bit word `output[s][u]` (most
    significant first) and moves to `next[s][u]`. Tables are (states, 2^k), or flat lists of states*2^k (row = state).
        start: the state the encoder starts in (default 0); null: unknown (the decoder starts from any)
        tail: input words of zeros appended by the encoder (P25: one), decoded and dropped; end: the state the
              path must end in (null: any)
        length: message bits of a codeword (P25 TSBK: 96): each codeword a trellis of its own, from `start`, with its
              tail; encode / decode then take any number of whole codewords. Without it a call is one sequence
        symbols: {"bits": b, "levels": [...]} to decode received amplitudes instead of bits: each b-bit group of a
              word is sent as levels[group] (ATSC: 3 bits -> -7..7). decode() then takes the amplitudes, n/b per step (`taken`
              counts them; `num` and `den` stay the code's k and n bits), and the branch metric is the squared distance. {"bits": b, "points": [[re, im], ...]}: the same with points
              of a constellation (trellis-coded modulation: Ungerboeck, pragmatic), in label order, decoding complex symbols
    Bit decoding takes hard bits or LLRs (positive = 0). decode() takes one sequence, decode_batch() a (W, ...) array
    of independent ones (all the same length) and returns the input bits of each (several such encoders interleaved
    symbol by symbol: `rp.code.Commutator`).
    With status=True, each sequence's errors are the received bits (hard decided) that differ from its decoded path's words.
    """
    soft = True

    @classmethod
    def from_config(cls, log, obj):
        return cls(log, obj["k"], obj["n"], obj["next"], obj["output"], obj.get("start", 0), obj.get("end"),
                   obj.get("tail", 0), obj.get("symbols"), obj.get("length"))

    def __init__(self, log, k, n, next_state, output, start=0, end=None, tail=0, symbols=None, length=None):
        nxt = np.asarray(next_state, dtype=np.int64)
        out = np.asarray(output, dtype=np.int64)
        U = 1 << k
        nxt, out = nxt.reshape(-1, U), out.reshape(-1, U)
        S = len(nxt)
        if out.shape != nxt.shape:
            raise ValueError(_s.next_and_output_tables_differ(nxt_shape=nxt.shape, out_shape=out.shape))
        if nxt.min() < 0 or nxt.max() >= S or out.min() < 0 or out.max() >= 1 << n:
            raise ValueError(_s.table_entries_out_of_range())
        self.k, self.n, self.S, self.U = k, n, S, U
        self.next, self.out = nxt, out
        self.start, self.end, self.tail = start, end, int(tail)
        self.levels, self.dims = None, 1
        if symbols is not None:
            b = int(symbols["bits"])
            if n % b:
                raise ValueError(_s.bit_words_don_t_split_into(n=n, b=b))
            if ("levels" in symbols) == ("points" in symbols):
                raise ValueError(_s.symbols_give_levels_amplitudes_or_points())
            if "points" in symbols:
                pts = np.asarray(symbols["points"], dtype=np.float64).reshape(-1, 2)
                self.sym_bits, self.levels, self.dims = b, pts[:, 0] + 1j*pts[:, 1], 2
            else:
                self.sym_bits, self.levels = b, np.asarray(symbols["levels"], dtype=np.float64)
            if len(self.levels) != 1 << b:
                raise ValueError(_s.levels_needed_for_bit_symbols(b=1 << b, b_2=b))
        self.length = None if length is None else int(length)
        if self.length is not None and (self.length <= 0 or self.length % k):
            raise ValueError(_s.length_a_positive_number_of_bit(length=self.length, k=k))
        # What a step takes in decoding: n bits, or n/bits amplitudes (points) of them
        self.per = n if symbols is None else n // self.sym_bits
        if self.length is None:
            super().__init__(log, None, k, n)
            self.taken = self.per # (`num` and `den` are the code's bits; decoding takes a step's amplitudes)
        else: # Whole codewords: the message bits in, its steps and tail's words out (as amplitudes: n/bits of them a step)
            super().__init__(log, None, self.length, (self.length//k + self.tail)*self.per)
        word_bits = ((np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1)
        tr = self.trellis = Trellis(nxt, out, word_bits) # A branch's label is its output word
        if not tr.pred_valid[:, :, 0].all():
            raise ValueError(_s.some_state_can_t_be_reached())
        self.out_bits = tr.words[0] # (S, U, n)
        # For rpps._native: branch j into s sends word _pat[s, j]; _tab holds each word's bits (or its amplitudes)
        self._pred = np.ascontiguousarray(tr.pred_state[0], dtype=np.int32)
        self._pat = np.ascontiguousarray(out[tr.pred_state[0], tr.pred_input[0]], dtype=np.int32)
        if self.levels is None:
            self._tab = word_bits.astype(np.float64)
        else:
            m = n // self.sym_bits
            idx = (word_bits.reshape(-1, m, self.sym_bits) * (1 << np.arange(self.sym_bits - 1, -1, -1))).sum(axis=2)
            self._tab = np.ascontiguousarray(self._coords(self.levels[idx]).reshape(1 << n, -1), dtype=np.float64)

    def _coords(self, v):
        """Values as real coordinates (..., dims): a point's squared distance is the sum over them"""
        v = np.asarray(v)
        return np.stack((v.real, v.imag), axis=-1) if self.dims == 2 else np.asarray(v, dtype=np.float64)[..., None]

    # ------------------------------------------------------------------ encoder
    def encode(self, bits):
        if self.length is not None:
            b = np.asarray(bits).reshape(-1)
            b = b[:len(b)//self.length*self.length].reshape(-1, self.length)
            return np.concatenate([self._encode_one(w) for w in b]) if len(b) else np.zeros(0, bool)
        return self._encode_one(bits)

    def _encode_one(self, bits):
        b = np.asarray(bits).astype(np.uint8).reshape(-1)
        b = np.concatenate((b[:len(b)//self.k*self.k], np.zeros(self.tail*self.k, dtype=np.uint8)))
        words = (b.reshape(-1, self.k) * (1 << np.arange(self.k - 1, -1, -1))).sum(axis=1)
        s = 0 if self.start is None else self.start
        out = np.empty((len(words), self.n), dtype=np.uint8)
        for t, u in enumerate(words):
            out[t] = self.out_bits[s, u]
            s = self.next[s, u]
        return out.reshape(-1).astype(bool)

    def encode_ways(self, bits, states):
        """Independent encoders side by side, each from where it left off: bits (W, T*k) and their states (W,) -> (what
        they send, (W, T*n) bits, or with `symbols` (W, T*n/bits) amplitudes; the states after). No tail"""
        bits = np.asarray(bits).astype(np.int64)
        W, T = bits.shape[0], bits.shape[1]//self.k
        u = bits[:, :T*self.k].reshape(W, T, self.k) @ (1 << np.arange(self.k - 1, -1, -1))
        s = np.array(states, np.int64)
        words = np.empty((W, T), np.int64)
        g = max(1, 8//self.k) # Steps taken at once, by a table of their inputs
        whole = T//g*g
        if whole:
            table_s, table_w = self._steps(g)
            packed = u[:, :whole].reshape(W, -1, g) @ (self.U**np.arange(g - 1, -1, -1))
            for i in range(whole//g):
                words[:, i*g:(i + 1)*g] = table_w[s, packed[:, i]]
                s = table_s[s, packed[:, i]]
        for t in range(whole, T):
            words[:, t] = self.out[s, u[:, t]]
            s = self.next[s, u[:, t]]
        out = (words[..., None] >> np.arange(self.n - 1, -1, -1)) & 1
        if self.levels is None:
            return out.reshape(W, -1).astype(bool), s
        groups = out.reshape(W, T, self.per, self.sym_bits) @ (1 << np.arange(self.sym_bits - 1, -1, -1))
        return self.levels[groups].reshape(W, -1), s

    def _steps(self, g):
        """(the state after, the words sent) for g steps from each state with each of their inputs (most significant first)"""
        cached = getattr(self, "_table", None)
        if cached is None or cached[0] != g:
            s = np.repeat(np.arange(self.S)[:, None], self.U**g, axis=1)
            w = np.empty((self.S, self.U**g, g), np.int64)
            inputs = np.arange(self.U**g)
            for i in range(g):
                u = (inputs//self.U**(g - 1 - i)) % self.U
                w[:, :, i] = self.out[s, u[None, :]]
                s = self.next[s, u[None, :]]
            cached = self._table = (g, s, w)
        return cached[1], cached[2]

    def modulate(self, bits):
        """Encoded bits -> the amplitudes the `symbols` mapping sends"""
        g = np.asarray(bits).astype(np.int64).reshape(-1, self.sym_bits)
        return self.levels[(g * (1 << np.arange(self.sym_bits - 1, -1, -1))).sum(axis=1)]

    # ------------------------------------------------------------------ decoder
    def _prepare(self, x, soft):
        """Per-step inputs (W, T, m) and a function of one step's inputs -> (W, S, U) branch costs"""
        W = x.shape[0]
        if self.levels is not None:
            m = self.n // self.sym_bits
            r = self._coords(np.asarray(x).reshape(W, -1, m) if self.dims == 2 else np.asarray(x, dtype=np.float64).reshape(W, -1, m))
            r = r.reshape(W, r.shape[1], -1) # (W, T, m*dims)
            wl = self.levels[(self.out_bits.reshape(self.S, self.U, m, self.sym_bits) *
                              (1 << np.arange(self.sym_bits - 1, -1, -1))).sum(axis=3)] # (S, U, m)
            wl = self._coords(wl).reshape(self.S, self.U, -1)
            return r, lambda v: ((v[:, None, None, :] - wl[None])**2).sum(axis=3)
        llr = np.asarray(x, dtype=np.float64) if soft else 1.0 - 2.0*np.asarray(x, dtype=np.float64)
        ob = self.out_bits.astype(np.float64)
        return llr.reshape(W, -1, self.n), lambda v: np.einsum("wn,sun->wsu", v, ob) # Sum of the LLRs where the word has a 1

    def decode_batch(self, x, soft=None, status=False):
        """Sequences (W, ...) decoded together: bits (W, ...), or (bits, errors per sequence) with status=True"""
        bits, errors, _ = self._batch(x, soft)
        return (bits, errors) if status else bits

    def paths(self, x, soft=None):
        """Sequences (W, ...) decoded together: (bits (W, ...), the encoder's output word at every step of each decoded path
        (W, T): what the decoder decided was sent, before any mapping to levels)"""
        bits, _, out = self._batch(x, soft)
        return bits, out

    def _batch(self, x, soft):
        x = np.asarray(x)
        if soft is None:
            soft = x.dtype.kind == "f"
        steps, cost_of = self._prepare(x, soft)            # (W, T, m)
        W, T = steps.shape[:2]
        if _accel.native is not None and self.trellis.pred_state[0].shape[1] <= 255: # (the kernel's decision is a byte)
            return self._finish(x, soft, *self._native_paths(steps, W))
        pm = np.zeros((W, self.S)) if self.start is None else np.full((W, self.S), np.inf)
        if self.start is not None:
            pm[:, self.start] = 0.0
        dec = np.empty((T, W, self.S), dtype=np.int64)
        ps, pu = self.trellis.pred_state[0], self.trellis.pred_input[0]
        rows = np.arange(W)[:, None, None]
        for t in range(T):
            cand = pm[:, ps] + cost_of(steps[:, t])[rows, ps, pu] # (W, S, P)
            j = np.argmin(cand, axis=2)
            dec[t] = j
            pm = np.take_along_axis(cand, j[..., None], axis=2)[..., 0]
            pm -= pm.min(axis=1, keepdims=True)
        s = np.full(W, self.end) if self.end is not None else np.argmin(pm, axis=1)
        words = np.empty((W, T), dtype=np.int64)
        path_out = np.empty((W, T), dtype=np.int64)
        ar = np.arange(W)
        for t in range(T - 1, -1, -1):
            j = dec[t, ar, s]
            u, prev = pu[s, j], ps[s, j]
            words[:, t] = u
            path_out[:, t] = self.out[prev, u]
            s = prev
        return self._finish(x, soft, words, path_out)

    def _native_paths(self, steps, W):
        """The survivor paths in C++ (rpps._native.viterbi_batch, the sequences on several threads): (words, path_out)"""
        pm0 = np.zeros(self.S) if self.start is None else np.full(self.S, np.inf)
        if self.start is not None:
            pm0[self.start] = 0.0
        end = np.full(W, -1 if self.end is None else self.end, dtype=np.int64)
        metric = 0 if self.levels is not None else 1
        states, branch, _ = _accel.native.viterbi_batch(np.ascontiguousarray(steps, dtype=np.float64), self._tab, metric,
                                                        self._pred, self._pat, pm0, end)
        words = self.trellis.pred_input[0][states, branch]
        prev = self.trellis.pred_state[0][states, branch]
        return words, self.out[prev, words]

    def _finish(self, x, soft, words, path_out):
        """(input bits of the decoded paths, their errors against what was received (None for a code on levels), the paths'
        output words)"""
        W, T = words.shape
        keep = T - self.tail
        bits = ((words[:, :keep, None] >> np.arange(self.k - 1, -1, -1)) & 1).astype(bool).reshape(W, -1)
        if self.levels is None:
            rx = (x.reshape(W, T, self.n) < 0) if soft else x.reshape(W, T, self.n).astype(bool)
            sent = ((path_out[..., None] >> np.arange(self.n - 1, -1, -1)) & 1).astype(bool)
            return bits, np.count_nonzero(rx != sent, axis=(1, 2)), path_out
        return bits, None, path_out

    def _decode(self, bits, soft=None):
        x = np.asarray(bits)
        if self.length is not None: # Whole codewords, decoded together
            x = x[:len(x)//self.den*self.den].reshape(-1, self.den)
            if not len(x):
                return np.zeros(0, bool), np.zeros(0, int)
            bits, errors, _ = self._batch(x, soft)
            return bits.reshape(-1), errors
        x = x[:len(x)//self.per*self.per]
        bits, errors, _ = self._batch(x[None], soft)
        return bits[0], errors
