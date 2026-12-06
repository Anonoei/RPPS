"""Turbo codes: parallel concatenated recursive codes decoded by exchanging extrinsic information (`trellis.siso`)

`turbo` (this module) takes three layouts by the keys a definition has: LTE's (three streams), outputs multiplexed bit
time by bit time ("outputs": CCSDS), and a duo-binary circular code ("inputs": `duobinary`). Words of one call are
decoded together (on several threads in the kernels).
"""
import numpy as np

from .code_type import CodeType, register, word_errors, as_llr
from .trellis import Trellis, siso
from ... import _effort
from .. import settings

def qpp(K, f1, f2):
    """Quadratic permutation polynomial interleaver: pi(i) = (f1 i + f2 i^2) mod K"""
    i = np.arange(K, dtype=np.int64)
    p = (f1*i + f2*i*i) % K
    if len(np.unique(p)) != K:
        raise ValueError(f"QPP ({f1}, {f2}) is not a permutation of {K}")
    return p

def _poly_bits(g, K):
    g = int(g, 0) if isinstance(g, str) else int(g)
    return [(g >> (K - 1 - i)) & 1 for i in range(K)] # Coefficient of D^0 first

def iterate(default, state, step):
    """Iterations of a turbo decoder over a batch of words, each word as it would be alone

    default: the definition's iterations (the effort level scales them; past the definition's own, a word stops once two
    iterations agree, and leaves the batch). state: {name: array (words, ...)}, what a word carries between iterations.
    step(state, it) -> the words' a-posteriori values (words, K, ...) after one iteration, updating `state`, and their
    decisions (words, K, ...). Returns the last values of every word"""
    iters = _effort.scale("iters", default)
    W = len(next(iter(state.values())))
    out, last = None, None
    live, same = np.arange(W), np.zeros(W, dtype=int)
    for it in range(iters):
        values, decided = step(state, it)
        if out is None:
            out = np.zeros((W,) + values.shape[1:])
        out[live] = values
        if it >= default: # (beyond the definition's own: only at a higher effort)
            agree = np.zeros(len(live), dtype=bool) if last is None else (decided == last).reshape(len(live), -1).all(axis=1)
            same = np.where(agree, same + 1, 0)
            last = decided
            keep = same < 2
            if not keep.all():
                live, same, last = live[keep], same[keep], last[keep]
                state = {k: v[keep] for k, v in state.items()}
                if not len(live):
                    break
    return out

def in_batches(words, steps, decode):
    """decode(a slice of the words) -> tuple of arrays, over the words a batch of at most settings.turbo.BATCH_STEPS
    steps at a time, joined"""
    per = max(1, settings.turbo.BATCH_STEPS//max(1, steps))
    parts = [decode(words[i:i + per]) for i in range(0, max(1, len(words)), per)]
    return parts[0] if len(parts) == 1 else tuple(np.concatenate(p) for p in zip(*parts))

def effort_of(maxlog_default, scale):
    """(max-log or log-MAP, the extrinsic scaling) at the effort level in force: the scaling corrects max-log only"""
    maxlog = _effort.choice("maxlog", maxlog_default)
    return maxlog, scale if maxlog or maxlog == maxlog_default else 1.0

def parallel_concatenated(trellis, sys, par_a, par_b, tail_a, tail_b, perm, inv, iters, scale, maxlog):
    """A binary parallel concatenated code's decoder, both encoders from and to state 0: a-posteriori LLRs (W, K)

    sys: (W, K) channel LLRs of the message bits; par_a / par_b: (W, K + m, n) of each encoder's parity bits, tail
    included; tail_a / tail_b: (W, m) of each encoder's systematic tail bits; trellis: words (systematic, parities)"""
    maxlog, scale = effort_of(maxlog, scale)
    K = sys.shape[1]
    table = trellis.llr_table
    def metrics(par, tail):
        x = np.concatenate((np.zeros(par.shape[:2] + (1,)), par), axis=2)
        x[:, K:, 0] = tail
        return x
    state = {"sys": sys, "sysb": sys[:, perm], "xa": metrics(par_a, tail_a), "xb": metrics(par_b, tail_b), "la": np.zeros(sys.shape)}
    def half(x, s):
        x[:, :K, 0] = s # (systematic LLR plus what the other decoder knows)
        return siso(trellis, x, table, start=0, end=0, maxlog=maxlog).llr()[:, :K]
    def step(st, it):
        Ls, La1 = st["sys"], st["la"]
        Le1 = scale*(half(st["xa"], Ls + La1) - Ls - La1)
        La2 = Le1[:, perm]
        Le2 = scale*(half(st["xb"], st["sysb"] + La2) - st["sysb"] - La2)
        st["la"] = La1 = Le2[:, inv]
        final = Ls + La1 + Le1
        return final, final < 0
    return iterate(iters, state, step)

class rsc:
    """Recursive systematic convolutional code: feedback g0 and feedforward g1 over K taps (D^0 first, octal as
    usual: LTE g0 = 0o13 = 1 + D^2 + D^3, g1 = 0o15 = 1 + D + D^3). State: the register, newest bit most significant"""
    def __init__(self, g0, g1, K):
        self.K, self.m = K, K - 1
        self.g0, self.g1 = _poly_bits(g0, K), _poly_bits(g1, K)
        tr = self.trellis = Trellis.recursive(self.g0, [self.g1], [[1] + [0]*(self.m - 1)]) # words: systematic, parity
        self.S = S = tr.S
        self.next = tr.next[0]
        self.par = tr.words[0, :, :, 1]
        reg = (np.arange(S)[:, None] >> np.arange(self.m - 1, -1, -1)) & 1
        self.fb = ((reg @ np.array(self.g0[1:])) & 1).astype(np.uint8) # Feedback of each state (the input that drives it towards zero)

    def encode(self, x, terminate=True):
        """(parity, tail systematic bits, tail parity bits); the tail drives the register to zero (m steps)"""
        s, z = 0, np.zeros(len(x), dtype=np.uint8)
        for i, b in enumerate(x):
            z[i] = self.par[s, b]
            s = self.next[s, b]
        tx, tz = [], []
        if terminate:
            for _ in range(self.m):
                b = int(self.fb[s])
                tx.append(b)
                tz.append(int(self.par[s, b]))
                s = self.next[s, b]
        return z, np.array(tx, np.uint8), np.array(tz, np.uint8)

@register("turbo")
class turbo(CodeType):
    """Parallel concatenated (turbo) code in three streams (LTE's layout, 3GPP TS 36.212 5.1.3.2)

    Two identical RSC codes (feedback g0, feedforward g1, constraint 4), the second fed through an interleaver; each
    terminated by m = 3 tail steps. Output: three streams d0 (systematic), d1 (parity 1), d2 (parity 2) of length+4
    each, one after the other, the 12 tail bits where `tail` puts them.
        length: block size
        interleave: an interleaver definition ("qpp" with args), or qpp: [f1, f2], or qpp_table: {"<length>": [f1, f2]}
        tail: the four last bits of each stream, three lists of four entries "<output>:<step>" (the names of the
            multiplexed form: "0a" the systematic bits of the first encoder, "1a" its parity, "0b" and "1b" the
            second's; step 0..2 the tail step the bit is of)
        iters: decoder iterations, scale: extrinsic scaling (max-log), maxlog: max-log-MAP (default) or log-MAP
    decode() takes LLRs (positive = 0) of the 3 (length + 4) bits and returns the length message bits; app() gives the
    final a-posteriori LLRs of the message bits instead (decode's bits are app() < 0). Status (status=True): systematic
    bits that the decoder changed (a CRC is the real check).
    """
    soft = True

    @classmethod
    def from_config(cls, log, obj):
        if "inputs" in obj:
            from .duobinary import turbo_duo
            return turbo_duo.from_config(log, obj)
        if "outputs" in obj:
            return turbo_mux.from_config(log, obj)
        from ..serial import load
        K = int(obj["length"])
        f = obj.get("qpp") or (obj.get("qpp_table") or {}).get(str(K))
        if "interleave" in obj:
            il = obj["interleave"]
            name, args = (il, {}) if isinstance(il, str) else (il["name"], il.get("args", {}))
            perm = load(f"interleave/{name}", **args).encoder.src
        elif f is not None:
            perm = qpp(K, *f)
        else:
            raise ValueError(f"turbo: no interleaver for block size {K} (\"interleave\", \"qpp\" or \"qpp_table\")")
        if "tail" not in obj:
            raise ValueError("turbo: \"tail\" says where the 12 tail bits go: three lists of four \"<output>:<step>\"")
        return cls(log, K, obj.get("g0", "0o13"), obj.get("g1", "0o15"), obj.get("constraint", 4), perm, obj["tail"],
                   obj.get("iters", 8), obj.get("scale", 0.75), obj.get("maxlog", True))

    def __init__(self, log, length, g0, g1, constraint, perm, tail, iters=8, scale=0.75, maxlog=True):
        self.code = rsc(g0, g1, constraint)
        if self.code.m != 3:
            raise ValueError("turbo: the three-stream layout needs constraint length 4")
        super().__init__(log, None, length, 3*(length + 4))
        self.Kb = length
        self.pi = np.asarray(perm, dtype=np.int64)
        if len(self.pi) != length or not np.array_equal(np.sort(self.pi), np.arange(length)):
            raise ValueError(f"turbo: the interleaver is not a permutation of {length}")
        self.inv = np.argsort(self.pi)
        # where = {output: (streams, columns) of tail steps 0..2}
        names = {"0a", "1a", "0b", "1b"}
        where = {n: [None]*3 for n in names}
        if len(tail) != 3 or any(len(r) != 4 for r in tail):
            raise ValueError("turbo: \"tail\" is three lists of four entries")
        for s, row in enumerate(tail):
            for c, entry in enumerate(row):
                o, _, step = str(entry).partition(":")
                if o not in names or not step.isdigit() or int(step) > 2 or where[o][int(step)] is not None:
                    raise ValueError(f"turbo: tail {entry!r}: \"<output>:<step>\", once each, an output of {sorted(names)} "
                                     f"and a step 0..2")
                where[o][int(step)] = (s, c)
        self.tail_at = {o: (tuple(w[0] for w in v), tuple(w[1] for w in v)) for o, v in where.items()}
        self.iters, self.scale, self.maxlog = iters, scale, maxlog

    def encode(self, bits):
        c = np.asarray(bits).astype(np.uint8)
        K = self.Kb
        out = []
        for blk in c[:len(c)//K*K].reshape(-1, K):
            z, x, zt = self.code.encode(blk)
            z2, x2, zt2 = self.code.encode(blk[self.pi])
            d = np.zeros((3, K + 4), dtype=np.uint8)
            d[0, :K], d[1, :K], d[2, :K] = blk, z, z2
            for o, v in (("0a", x), ("1a", zt), ("0b", x2), ("1b", zt2)):
                ss, cc = self.tail_at[o]
                d[ss, [K + c for c in cc]] = v[:3]
            out.append(d.reshape(-1))
        return np.concatenate(out).astype(bool) if out else np.zeros(0, bool)

    def app(self, bits, soft=None):
        """The a-posteriori LLRs of the message bits (positive = 0), every word's K one after the other"""
        return self._iterate(bits, soft)[0].reshape(-1)

    def _decode(self, bits, soft=None):
        finals, hard = self._iterate(bits, soft)
        dec = finals < 0
        return dec.reshape(-1), word_errors(hard, dec)

    def _iterate(self, bits, soft):
        """(final LLRs (words, K), the received systematic bits hard decided (words, K))"""
        llr = as_llr(bits, soft, 2.0)
        K, n = self.Kb, self.den
        words = llr[:len(llr)//n*n].reshape(-1, n)
        return in_batches(words, 2*(K + 4), self._words)

    def _words(self, words):
        K = self.Kb
        d = words.reshape(len(words), 3, K + 4)
        Ls, L1, L2 = d[:, 0, :K], d[:, 1, :K], d[:, 2, :K]
        t = d[:, :, K:] # where each encoder's tail bits went
        t1s, t1p, t2s, t2p = (t[:, self.tail_at[o][0], self.tail_at[o][1]] for o in ("0a", "1a", "0b", "1b"))
        par = lambda L, tail: np.concatenate((L, tail), axis=1)[:, :, None]
        finals = parallel_concatenated(self.code.trellis, Ls, par(L1, t1p), par(L2, t2p), t1s, t2s, self.pi, self.inv,
                                       self.iters, self.scale, self.maxlog) if len(words) else np.zeros((0, K))
        return finals, Ls < 0

class turbo_mux(CodeType):
    """Parallel concatenated code with its outputs multiplexed bit time by bit time (CCSDS 131.0-B 6): the layout `turbo`
    takes when a definition gives "outputs"

        length: block size k
        g0: the feedback (backward connection) polynomial, D^0 first ("0b10011", or octal as LTE writes it)
        forward: {"1": g1, "2": g2, ...}: the forward polynomials the outputs name
        constraint: taps of each polynomial
        interleave: an interleave definition giving the second encoder's input order ("block/ccsds_turbo"), with `args`
        outputs: what is sent at each bit time, a list of periods: [["0a", "1a"], ["0a", "1b"]] sends the systematic bit
            and encoder a's parity 1 at even times, the systematic bit and encoder b's parity 1 at odd ones. "0a" and "0b"
            are the systematic streams of encoder a (the message, then its tail) and b (the interleaved message, then
            its tail), "<p>a" / "<p>b" encoder a's / b's output of forward polynomial p
        tail: optional, what is sent after the k message bit times instead of `outputs` going on: the tail bits in the
            order sent, each "<output>:<step>" with the tail step 0 .. constraint - 2 it is of. Any arrangement: one
            encoder's tail after the other's with b's systematic bits (["0a:0", "1a:0", "0a:1", "1a:1", "0a:2", "1a:2",
            "0b:0", "1b:0", ...]), repeats, bits left out. Entries may be grouped in lists
    Both encoders start at zero and are terminated (constraint - 1 steps with the input from the feedback). Without
    "tail" a word is (k + constraint - 1) bit times of `outputs`. Decoded by iterative MAP (max-log by default,
    extrinsic scaling `scale`); a bit sent more than once adds up.
    """
    soft = True

    @classmethod
    def from_config(cls, log, obj):
        from ..serial import load
        K = int(obj["length"])
        il = obj["interleave"]
        name, args = (il, {}) if isinstance(il, str) else (il["name"], il.get("args", {}))
        perm = load(f"interleave/{name}", **args).encoder.src
        return cls(log, K, obj["g0"], obj["forward"], obj.get("constraint", 5), perm, obj["outputs"],
                   obj.get("iters", 10), obj.get("scale", 0.75), obj.get("maxlog", True), obj.get("tail"))

    def __init__(self, log, length, g0, forward, constraint, perm, outputs, iters=10, scale=0.75, maxlog=True, tail=None):
        self.Kb, self.K = int(length), int(constraint)
        self.perm = np.asarray(perm, dtype=np.int64)
        if len(self.perm) != self.Kb or not np.array_equal(np.sort(self.perm), np.arange(self.Kb)):
            raise ValueError(f"turbo: the interleaver is not a permutation of {self.Kb}")
        self.inv = np.argsort(self.perm)
        self.polys = {str(p): g for p, g in forward.items()}
        self.outputs = [list(o) for o in outputs]
        names = {p + e for p in ("0", *self.polys) for e in "ab"}
        for o in (x for period in self.outputs for x in period):
            if o not in names:
                raise ValueError(f"turbo: output {o!r} names no forward polynomial")
        self.codes = {p: rsc(g0, g, self.K) for p, g in self.polys.items()}
        first = next(iter(self.codes.values()))
        self.m = first.m
        self.T = self.Kb + self.m
        # One trellis for both encoders: words (systematic, parity of each forward polynomial in `order`)
        self.order = sorted(self.polys)
        self.trellis = Trellis.recursive(first.g0, [self.codes[p].g1 for p in self.order], [[1] + [0]*(self.m - 1)])
        self.slots = [] # (time, stream) of each sent bit, in order
        for t in range(self.T if tail is None else self.Kb):
            for o in self.outputs[t % len(self.outputs)]:
                self.slots.append((t, o))
        for entry in (x for e in (tail or []) for x in (e if isinstance(e, (list, tuple)) else [e])):
            o, _, step = str(entry).partition(":")
            if o not in names or not step.isdigit() or int(step) >= self.m:
                raise ValueError(f"turbo: tail {entry!r}: \"<output>:<step>\", an output of {sorted(names)} and a tail step "
                                 f"0..{self.m - 1}")
            self.slots.append((self.Kb + int(step), o))
        self.iters, self.scale, self.maxlog = iters, scale, maxlog
        super().__init__(log, None, self.Kb, len(self.slots))

    def _run(self, u):
        """Systematic stream (with the tail) and {poly: parity stream} of one encoder, terminated"""
        out = {}
        for p in self.order:
            z, tx, tz = self.codes[p].encode(u)
            out[p] = np.concatenate((z, tz))
        return np.concatenate((u, tx)).astype(np.uint8), out

    def encode(self, bits):
        c = np.asarray(bits).astype(np.uint8)
        words = []
        for blk in c[:len(c)//self.Kb*self.Kb].reshape(-1, self.Kb):
            sa, pa = self._run(blk)
            sb, pb = self._run(blk[self.perm])
            streams = {"0a": sa, "0b": sb, **{p + "a": v for p, v in pa.items()}, **{p + "b": v for p, v in pb.items()}}
            words.append(np.array([streams[o][t] for t, o in self.slots], dtype=np.uint8))
        return np.concatenate(words).astype(bool) if words else np.zeros(0, bool)

    def _streams(self, words):
        """Channel LLRs of each stream (words, T), 0 where a stream was not sent at that time"""
        s = {p + e: np.zeros((len(words), self.T)) for p in ["0", *self.order] for e in "ab"}
        for name, v in s.items():
            sent = [i for i, (_, o) in enumerate(self.slots) if o == name]
            np.add.at(v, (slice(None), [self.slots[i][0] for i in sent]), words[:, sent])
        return s

    def app(self, bits, soft=None):
        """The a-posteriori LLRs of the message bits (positive = 0), every word's K one after the other"""
        return self._iterate(bits, soft)[0].reshape(-1)

    def _decode(self, bits, soft=None):
        finals, hard = self._iterate(bits, soft)
        dec = finals < 0
        return dec.reshape(-1), word_errors(hard, dec)

    def _iterate(self, bits, soft):
        """(final LLRs (words, K), the received systematic bits hard decided (words, K))"""
        llr = as_llr(bits, soft, 2.0)
        n = self.den
        words = llr[:len(llr)//n*n].reshape(-1, n)
        return in_batches(words, 2*self.T, self._words)

    def _words(self, words):
        K = self.Kb
        s = self._streams(words)
        Ls = s["0a"][:, :K] + s["0b"][:, :K][:, self.inv] # The message bits, from either encoder's systematic stream
        pa = np.stack([s[p + "a"] for p in self.order], axis=-1)
        pb = np.stack([s[p + "b"] for p in self.order], axis=-1)
        finals = parallel_concatenated(self.trellis, Ls, pa, pb, s["0a"][:, K:], s["0b"][:, K:], # (0 where a tail is not sent)
                                       self.perm, self.inv, self.iters, self.scale, self.maxlog) if len(words) else np.zeros((0, K))
        return finals, Ls < 0
