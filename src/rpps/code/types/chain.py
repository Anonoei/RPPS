"""Codes one after the other: each takes the previous one's codeword (a turbo code, then its rate matching)

    {"base": "block", "type": "chain",
     "parts": [{"code": "block/turbo/lte", "args": {"K": 6144}},        applied in this order on send
               {"code": "block/ratematch/lte_turbo", "args": {...}}],   (and taken off in the reverse on receive)
     "filler": 0}                  known zero bits put before the message, and taken off after it

The message is the first part's less `filler` bits, the word the last part's. The decode status is the first part's
(the code that corrects). Soft when every part is. A word of the message is one word of the first part: the parts after it
must take that word's size exactly.
"""
import numpy as np

from .code_type import CodeType, register


@register("chain")
class chain(CodeType):
    """Codes in series (see the module)"""

    @classmethod
    def from_config(cls, log, obj):
        from ..serial import load
        parts = []
        for p in obj["parts"]:
            if not isinstance(p, dict) or set(p) - {"code", "args", "comment"} or "code" not in p:
                raise ValueError(f"chain: a part is {{\"code\": <block definition>, \"args\": {{...}}}}, not {p}")
            parts.append(load(p["code"], **p.get("args", {})))
        return cls(log, parts, int(obj.get("filler", 0)))

    def __init__(self, log, parts, filler=0):
        if not parts:
            raise ValueError("chain: no parts")
        sizes = [(p.encoder.num*p.encoder.unit, p.encoder.den*p.encoder.unit) for p in parts]
        for (_, n), (k, _) in zip(sizes, sizes[1:]):
            if n != k:
                raise ValueError(f"chain: a part sends {n} bits and the next takes {k}")
        if not 0 <= filler < sizes[0][0]:
            raise ValueError(f"chain: {filler} filler bits of a {sizes[0][0]}-bit word")
        super().__init__(log, None, sizes[0][0] - filler, sizes[-1][1])
        self.parts, self.filler, self.first = list(parts), filler, sizes[0][0]
        self.soft = all(p.decoder.soft for p in parts[1:]) and parts[0].decoder.soft

    def encode(self, bits):
        b = np.asarray(bits).astype(bool).reshape(-1)
        W = len(b)//self.num
        x = b[:W*self.num].reshape(W, self.num)
        x = np.concatenate((np.zeros((W, self.filler), bool), x), axis=1).reshape(-1)
        for p in self.parts:
            x = np.asarray(p.encoder.encode(x)).astype(bool)
        return x

    def _decode(self, bits):
        x = np.asarray(bits)
        soft = x.dtype.kind == "f"
        for p in reversed(self.parts[1:]):
            if soft and not p.decoder.soft:
                x, soft = x < 0, False
            x = p.decoder.decode(x)
        if soft and not self.parts[0].decoder.soft:
            x = x < 0
        got, e = self.parts[0].decoder.decode(x, status=True)
        got = np.asarray(got).astype(bool).reshape(-1, self.first)[:, self.filler:]
        return got.reshape(-1), e
