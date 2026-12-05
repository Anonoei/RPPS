"""Duo-binary circular turbo codes (the layout `turbo` takes when a definition gives "inputs")

Each trellis step takes a couple of message bits (A, B), so a constituent decoder has four branches a state and exchanges
probabilities of couples. Both encoders are circular (tail-biting): the encoder starts in the state it will end in, the
circulation state, so no tail is sent; the decoder carries its state metrics at the block's ends from one iteration to
the next.
"""
import numpy as np

from .code_type import CodeType, word_errors, as_llr
from .trellis import Trellis, siso, bit_llrs
from .turbo import iterate, in_batches, effort_of, _poly_bits

COUPLES = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.uint8) # Input symbol 2A + B -> (A, B)
SWAPPED = np.array([0, 2, 1, 3])                                     # The symbol of (B, A)

def _periods(spec, names):
    """{parity name: its puncture pattern (1 = sent), repeated over the couple times}"""
    spec = spec or {}
    unknown = [n for n in spec if n not in names]
    if unknown:
        raise ValueError(f"turbo: puncture of {unknown}: the parity streams are {list(names)}")
    return {n: np.asarray(spec.get(n, [1]), dtype=bool).reshape(-1) for n in names}

class turbo_duo(CodeType):
    """Duo-binary circular turbo code

        length: message bits k = 2 N, sent to the encoder a couple (A, B) at a time, A first
        constraint: taps of the polynomials (register stages + 1)
        g0: the feedback polynomial, D^0 first (octal, as standards write it)
        inputs: for A then B, the adders the bit enters: a 0/1 flag in front of each register stage. The usual A:
            [1, 0, ...]; B enters further ones too
        forward: {"Y": g, "W": g, ...}: the parity polynomials over (the first stage's input, stage 1, ...)
        interleave: the second encoder's couple order: couple j of it is couple interleave[j] of the message (a list, or
            an interleave definition: its name, or {"name", "args"})
        swap: 0/1 per couple j of the second encoder: it takes (B, A) there
        puncture: {"Y": [1, 0], ...}: which couple times send each parity bit, a pattern repeated (default: all)
        outputs: what is sent, groups one after the other, each group's streams multiplexed couple time by couple time:
            [["A", "B"], ["Ya", "Yb"], ["Wa", "Wb"]] (the default for parities Y, W): "A", "B" the message, "<name>a" /
            "<name>b" a parity of the first / second encoder
        iters, scale, maxlog: as `turbo`
    decode() takes LLRs (positive = 0) of the sent bits, app() gives the a-posteriori LLRs of the message bits. Status:
    message bits (as received) that the decoder changed. A length that is a multiple of the register's period has no
    circulation state and is refused.
    """
    soft = True
    own_keys = ("puncture",) # Of the parity streams, by name

    @classmethod
    def from_config(cls, log, obj):
        k = int(obj["length"])
        il = obj["interleave"]
        if isinstance(il, (str, dict)):
            from ..serial import load
            name, args = (il, {}) if isinstance(il, str) else (il["name"], il.get("args", {}))
            il = load(f"interleave/{name}", **args).encoder.src
        return cls(log, k, obj["g0"], obj["inputs"], obj["forward"], obj["constraint"], il, obj.get("swap"),
                   obj.get("outputs"), obj.get("puncture"), obj.get("iters", 8), obj.get("scale", 0.75), obj.get("maxlog", True))

    def __init__(self, log, length, g0, inputs, forward, constraint, perm, swap=None, outputs=None, puncture=None, iters=8,
                 scale=0.75, maxlog=True):
        if length < 2 or length % 2:
            raise ValueError(f"turbo: {length} message bits are not whole couples")
        N = length // 2
        if len(inputs) != 2:
            raise ValueError("turbo: \"inputs\" gives the connections of the couple's two bits")
        self.names = [str(n) for n in forward]
        self.trellis = tr = Trellis.recursive(_poly_bits(g0, constraint), [_poly_bits(forward[n], constraint) for n in forward],
                                              inputs)
        self.N = N
        self.perm = np.asarray(perm, dtype=np.int64).reshape(-1)
        if len(self.perm) != N or not np.array_equal(np.sort(self.perm), np.arange(N)):
            raise ValueError(f"turbo: the interleaver is not a permutation of {N} couples")
        swap = np.zeros(N, dtype=bool) if swap is None else np.asarray(swap, dtype=bool).reshape(-1)
        if len(swap) != N:
            raise ValueError(f"turbo: \"swap\" has {len(swap)} flags for {N} couples")
        self.symbol = np.where(swap[:, None], SWAPPED[None, :], np.arange(4)[None, :]) # (N, 4): its own inverse per couple
        # The circulation state: the end state from s is (the end from 0) ^ (where zeros take s), so the state that ends
        # where it started has s ^ zeros(s) = the end from 0, and every end must have exactly one
        zeros = np.arange(tr.S)
        for _ in range(N):
            zeros = tr.next[0, zeros, 0]
        d = np.arange(tr.S) ^ zeros
        if len(np.unique(d)) != tr.S:
            raise ValueError(f"turbo: {N} couples have no circulation state (a multiple of the register's period)")
        self.circulation = np.argsort(d) # [the end state from 0] -> the circulation state
        default = [["A", "B"], *([n + "a", n + "b"] for n in self.names)]
        self.outputs = [list(g) for g in (outputs or default)]
        streams = ["A", "B", *(n + e for n in self.names for e in "ab")]
        periods = _periods(puncture, self.names)
        sent = {s: np.ones(N, bool) if s in "AB" else periods[s[:-1]][np.arange(N) % len(periods[s[:-1]])] for s in streams}
        self.slots = [] # (couple time, stream) of each sent bit, in order
        for group in self.outputs:
            for o in group:
                if o not in streams:
                    raise ValueError(f"turbo: output {o!r}: one of {streams}")
            self.slots += [(t, o) for t in range(N) for o in group if sent[o][t]]
        if not {"A", "B"} <= {o for _, o in self.slots}:
            raise ValueError("turbo: \"outputs\" leaves the message (A, B) out")
        self._where = {o: ([i for i, (_, s) in enumerate(self.slots) if s == o], [t for t, s in self.slots if s == o])
                       for o in streams}
        self.iters, self.scale, self.maxlog = iters, scale, maxlog
        super().__init__(log, None, length, len(self.slots))

    def _constituent(self, couples):
        """(the circulation state, parity bits (N, n)) of one encoder over couple symbols (N,)"""
        nxt = self.trellis.next[0]
        s = 0
        for u in couples:
            s = nxt[s, u]
        s = start = int(self.circulation[s])
        par = self.trellis.words[0][:, :, 2:]
        out = np.empty((len(couples), len(self.names)), dtype=np.uint8)
        for t, u in enumerate(couples):
            out[t] = par[s, u]
            s = nxt[s, u]
        assert s == start
        return start, out

    def encode(self, bits):
        b = np.asarray(bits).astype(np.uint8).reshape(-1)
        words = []
        for blk in b[:len(b)//self.num*self.num].reshape(-1, self.N, 2):
            u = 2*blk[:, 0] + blk[:, 1]
            _, pa = self._constituent(u)
            _, pb = self._constituent(self.symbol[np.arange(self.N), u[self.perm]])
            streams = {"A": blk[:, 0], "B": blk[:, 1]}
            for i, n in enumerate(self.names):
                streams[n + "a"], streams[n + "b"] = pa[:, i], pb[:, i]
            words.append(np.array([streams[o][t] for t, o in self.slots], dtype=np.uint8))
        return np.concatenate(words).astype(bool) if words else np.zeros(0, bool)

    def app(self, bits, soft=None):
        """The a-posteriori LLRs of the message bits (positive = 0), every word's k one after the other"""
        return self._iterate(bits, soft)[0].reshape(-1)

    def _decode(self, bits, soft=None):
        finals, hard = self._iterate(bits, soft)
        dec = finals < 0
        return dec.reshape(-1), word_errors(hard, dec)

    def _iterate(self, bits, soft):
        """(final LLRs (words, k), the received message bits hard decided (words, k))"""
        llr = as_llr(bits, soft, 2.0)
        n = self.den
        words = llr[:len(llr)//n*n].reshape(-1, n)
        return in_batches(words, 2*self.N, self._words)

    def _words(self, words):
        W, N, S = len(words), self.N, self.trellis.S
        s = {}
        for name, (at, times) in self._where.items():
            s[name] = np.zeros((W, N))
            np.add.at(s[name], (slice(None), times), words[:, at])
        ab = np.stack((s["A"], s["B"]), axis=-1)               # (W, N, 2)
        hard = (ab < 0).reshape(W, 2*N)
        if not W:
            return np.zeros((0, 2*N)), hard
        # Encoder b's couples in its order, swapped where they are
        rows = np.arange(N)[:, None]
        flip = self.symbol[:, 1] != 1
        abb = np.where(flip[None, :, None], ab[:, self.perm, ::-1], ab[:, self.perm])
        channel = lambda sys, e: np.concatenate((sys, np.stack([s[n + e] for n in self.names], axis=-1)), axis=2)
        maxlog, scale = effort_of(self.maxlog, self.scale)
        table = self.trellis.llr_table
        symbols = 0.5 - COUPLES.astype(np.float64)             # (4, 2): the message bits' part of each couple's metric
        state = {"la": np.zeros((W, N, 4))}
        for e, couples in (("a", ab), ("b", abb)):
            state.update({"sys" + e: couples @ symbols.T, "x" + e: channel(couples, e),
                          "start" + e: np.zeros((W, S)), "end" + e: np.zeros((W, S))})

        def half(st, e, prior, it):
            """One constituent's extrinsic probabilities of the couples, relative to (0, 0)'s"""
            post = siso(self.trellis, st["x" + e], table, prior=prior, start=st["start" + e], end=st["end" + e], circular=it == 0,
                        maxlog=maxlog)
            st["start" + e], st["end" + e] = post.alpha, post.beta # (circular: what each end knows of the other)
            ext = scale*(np.maximum(post.inputs, -1e30) - st["sys" + e] - prior)
            return ext - ext[:, :, :1]

        def step(st, it):
            La1 = st["la"]
            Le1 = half(st, "a", La1, it)
            La2 = Le1[:, self.perm[:, None], self.symbol]
            Le2 = half(st, "b", La2, it)
            La1 = np.empty_like(Le2)
            La1[:, self.perm] = Le2[:, rows, self.symbol]
            st["la"] = La1
            llr = bit_llrs(st["sysa"] + La1 + Le1, COUPLES, maxlog).reshape(len(La1), 2*N)
            return llr, llr < 0

        return iterate(self.iters, state, step), hard
