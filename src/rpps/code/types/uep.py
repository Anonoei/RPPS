"""Unequal error protection: one terminated convolutional codeword, punctured part by part"""
import numpy as np

from .code_type import CodeType, register, as_llr
from .conv import conv, generators_of
from .viterbi import viterbi

@register("uep")
class uep(CodeType):
    """A mother convolutional code, terminated (or, "termination": "tailbiting", circular, with no tail), whose output is punctured with another pattern over each part of the
    codeword: unequal error protection, as a block code of `num` message bits and `den` coded bits

    parts: [{"coded": bits sent for the part, "puncture": a pattern's name (or its number) or its rows (den, P)}], in order; a pattern
        starts again at each part, which holds whole periods of it. A part of 0 coded bits is left out
    tail: puncture rows the K-1 tail steps may be punctured with, each over exactly K-1 steps. With it the last part's
        "coded" includes the tail: as many whole periods as leave at least the shortest tail, and the tail pattern that
        sends exactly what is left. Without it the tail goes on in the last part's own pattern
    The message bits are the parts' in order (`parts_bits`: how many each carries). Decoded by Viterbi over the whole
    codeword; no failure detection (a check word's job).
    """
    soft = True

    @classmethod
    def from_config(cls, log, obj):
        return cls(log, generators_of(obj), obj["constraint"], obj["parts"], obj.get("patterns"), obj.get("tail"),
                   obj.get("termination", "zero"))

    def __init__(self, log, generator, constraint, parts, patterns=None, tail=None, termination="zero"):
        if termination not in ("zero", "tailbiting"):
            raise ValueError(f"uep: termination \"zero\" or \"tailbiting\", not {termination!r}")
        closed = termination == "tailbiting" # (no tail steps: the register starts where the message ends)
        generator = np.asarray(generator, dtype=bool)
        n, K = len(generator), int(constraint)
        def rows(p):
            if isinstance(p, (str, int)): # (a name; one that is a number may be written as one)
                p = str(p)
                if not patterns or p not in patterns:
                    raise ValueError(f"uep: no puncture pattern {p!r} (have {sorted(patterns or {})})")
                p = patterns[p]
            p = np.asarray(p, dtype=bool)
            if p.ndim != 2 or len(p) != n or not p.any():
                raise ValueError(f"uep: a puncture pattern is {n} rows, one per generator, sending something")
            return p
        use = [(int(p["coded"]), rows(p["puncture"])) for p in parts if int(p["coded"]) > 0]
        if not use:
            raise ValueError("uep: no part with coded bits")
        tails = [rows(p) for p in tail or []]
        if closed and tails:
            raise ValueError("uep: a tail-biting code has no tail")
        if any(p.shape[1] != K - 1 for p in tails):
            raise ValueError(f"uep: a tail pattern covers the {K - 1} tail steps")
        masks, steps = [], []
        for i, (coded, p) in enumerate(use):
            P, ones, last = p.shape[1], int(p.sum()), i == len(use) - 1
            if last and tails:
                periods = (coded - min(int(t.sum()) for t in tails))//ones
                left = coded - periods*ones
                fit = [t for t in tails if int(t.sum()) == left]
                if periods < 0 or not fit:
                    raise ValueError(f"uep: no tail pattern sends the {left} bits left of {coded}")
                masks += [np.tile(p, (1, periods)), fit[0]]
                steps.append(periods*P)
            else:
                if coded % ones:
                    raise ValueError(f"uep: a part of {coded} bits is not whole periods of {ones}")
                m = np.tile(p, (1, coded//ones))
                k = m.shape[1] - (K - 1 if last and not closed else 0)
                if k <= 0:
                    raise ValueError(f"uep: a last part of {coded} bits holds no more than the tail")
                masks.append(m)
                steps.append(k)
        self.mask = np.concatenate(masks, axis=1).T # (steps, n), in the order sent
        self.parts_bits = [int(s) for s in steps]
        k = sum(self.parts_bits)
        super().__init__(log, None, k, int(self.mask.sum()))
        if len(self.mask) != k + (0 if closed else K - 1):
            raise ValueError("uep: the parts and the tail do not add up")
        self.closed = closed
        self._enc = conv(log, 1, n, generator, K, termination=termination)
        self._dec = viterbi(log, 1, n, K, generator, termination=termination)

    def encode(self, bits):
        """Whole messages of `num` bits to codewords of `den`"""
        b = np.asarray(bits).astype(np.uint8)
        W = len(b)//self.num
        if not W:
            return np.zeros(0, dtype=bool)
        words = b[:W*self.num].reshape(W, self.num)
        if self.closed: # (a codeword at a time: each its own circle)
            coded = np.stack([self._enc.encode(w) for w in words]).reshape(W, *self.mask.shape)
        else:
            coded = self._enc.encode_batch(words).reshape(W, *self.mask.shape)
        return coded[:, self.mask].reshape(-1)

    def _decode(self, bits):
        llr = as_llr(bits)
        W = len(llr)//self.den
        if not W:
            return np.zeros(0, dtype=bool), None
        full = np.zeros((W, *self.mask.shape))
        full[:, self.mask] = llr[:W*self.den].reshape(W, self.den)
        return self._dec.decode_batch(full.reshape(W, -1), soft=True).reshape(-1), None
