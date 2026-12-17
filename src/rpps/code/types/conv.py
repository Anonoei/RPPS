import numpy as np

from ... import _strings
from ...math import gf2
from .code_type import CodeType, register

_s = _strings.of(__name__)


TERMINATIONS = ("truncated", "zero", "tailbiting")

def termination_of(obj):
    """A definition's "termination": "zero" | "tailbiting" | "truncated" (the default)"""
    t = obj.get("termination", "truncated")
    if t not in TERMINATIONS:
        raise ValueError(_s.termination_one_of(t=t, terminations=TERMINATIONS))
    return t

def generators_of(obj):
    """(den, K) generator rows of a definition. Rows of K bits, or numbers ("0o133", 91) with "constraint": the most
    significant of the K bits multiplies the current input"""
    g = obj["generator"]
    K = obj.get("constraint")
    if all(isinstance(x, (int, str)) for x in g):
        if K is None:
            raise ValueError(_s.generators_given_as_numbers_need_constraint())
        nums = [int(x, 0) if isinstance(x, str) else int(x) for x in g]
        for x in nums:
            if x >= 1 << K:
                raise ValueError(_s.generator_is_longer_than_the_constraint(x=x, k=K))
        return np.array([[(x >> (K - 1 - i)) & 1 for i in range(K)] for x in nums], dtype=bool)
    return np.array(g, dtype=bool)

@register("conv")
class conv(CodeType):
    """Convolutional encoder, rate 1/n. See `viterbi` for the conventions

    puncture: optional (n, P) 0/1 pattern, 1 = send
    invert: optional n 0/1 flags: outputs sent inverted (CCSDS 131.0-B inverts the second, G2), before puncturing
    termination: "zero" flushes the register with K-1 zeros so the decoder can end in state 0 (the older
    termination="zero"); "tailbiting" starts the register with the frame's last K-1 bits, so it ends where it began
    and nothing is added (LTE); "truncated" (default) just stops. A tail-biting code works on whole frames: in a
    stream the bits are collected until the stream is flushed.
    """
    @classmethod
    def from_config(cls, log, obj):
        return cls(log, obj["num"], obj["den"], generators_of(obj), obj["constraint"],
                   obj.get("puncture"), termination_of(obj), obj.get("invert"))

    def __init__(self, log, num: int, den: int, generator, constraint: int, puncture=None, termination="truncated", invert=None):
        super().__init__(log, None, num, den)
        self.generator = np.asarray(generator, dtype=bool).reshape(den, constraint)
        self.con = constraint
        self.puncture = None if puncture is None else np.asarray(puncture, dtype=bool)
        self.invert = None if invert is None or not any(invert) else np.asarray(invert, dtype=np.int64)
        self.termination = termination_of({"termination": termination})
        self.stream = self.termination != "tailbiting"

    @property
    def terminated(self):
        return self.termination == "zero"

    def encode(self, bits, state=None, final=True):
        """Encode a message. Without `state` it is a frame of its own, starting from the zero register.

        With `state` (a dict, the encoder's part of the stream) the register carries on from the previous call, and
        a terminated code only gets its tail when `final`, which also ends the stream (the state is cleared).
        """
        bits = np.asarray(bits).astype(bool)
        reg = np.zeros(self.con, dtype=bool) if not state or "reg" not in state else state["reg"].copy()
        if self.termination == "tailbiting":
            if state is not None and not final:
                raise ValueError(_s.a_tail_biting_code_encodes_whole())
            past = bits[::-1][:self.con - 1] # Newest past bit first: the frame's last bits
            reg[1:1 + len(past)] = past
        if self.terminated and final:
            bits = np.concatenate((bits, np.zeros(self.con-1, dtype=bool)))
        blocks = bits[:len(bits)//self.num*self.num].reshape(-1, self.num)
        self.log.trace(f"encoding {len(bits)}, {blocks.shape}")

        # reg[k] at input i is u[i-k]: past bits (reg[1:], newest first) then the input, one window of K per output
        K = self.con
        ext = np.concatenate((reg[1:][::-1], blocks[:, 0] if len(blocks) else np.zeros(0, dtype=bool))).astype(np.uint8)
        if len(blocks):
            win = np.lib.stride_tricks.sliding_window_view(ext, K)[:, ::-1] # win[i, k] = u[i-k]
            encoded = gf2.matmul(win, self.generator.T)
        else:
            encoded = np.zeros((0, self.den), dtype=np.int64)
        reg = np.zeros(K, dtype=bool)
        reg[1:] = ext[::-1][:K - 1].astype(bool) # Newest first, the next input's slot empty

        if state is not None:
            if final:
                state.clear()
            else:
                state["reg"] = reg
        if self.invert is not None:
            encoded = encoded ^ self.invert[None, :]
        if self.puncture is not None:
            P = self.puncture.shape[1]
            full = len(encoded)//P*P
            mask = np.tile(self.puncture.T, (full//P, 1))
            encoded = encoded[:full][mask]
        encoded = encoded.reshape(-1).astype(bool)
        self.log.trace(f"encoded {len(encoded)}")
        return encoded

    def encode_batch(self, bits):
        """Rows of bits (W, L), each a frame of its own, as encode() without `state` gives it: (W, coded bits)"""
        b = np.asarray(bits).astype(np.uint8)
        if self.termination == "tailbiting" or self.num != 1 or b.ndim != 2:
            return np.array([self.encode(r) for r in b], dtype=bool).reshape(len(b), -1)
        W, K = len(b), self.con
        if self.terminated:
            b = np.concatenate((b, np.zeros((W, K - 1), dtype=np.uint8)), axis=1)
        ext = np.concatenate((np.zeros((W, K - 1), dtype=np.uint8), b), axis=1) # The zero register, then the input
        win = np.lib.stride_tricks.sliding_window_view(ext, K, axis=1)[:, :, ::-1] # win[w, i, k] = u[w, i-k]
        encoded = gf2.matmul(win, self.generator.T) # (W, L, n)
        if self.invert is not None:
            encoded = encoded ^ self.invert[None, None, :]
        if self.puncture is not None:
            P = self.puncture.shape[1]
            full = encoded.shape[1]//P*P
            mask = np.tile(self.puncture.T, (full//P, 1))
            encoded = encoded[:, :full][:, mask]
        return encoded.reshape(W, -1).astype(bool)
