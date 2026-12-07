"""A block made of parts side by side: each a code of its own, or bits sent as they are"""
import numpy as np

from .code_type import CodeType, register

@register("concat")
class concat(CodeType):
    """Codes side by side, as one block code: the message is the parts' messages in order, the word their codewords in
    the same order (unequal error protection of different codes: a speech frame's protected class and its uncoded one)

        {"base": "block", "type": "concat", "parts": [{"code": "block/uep/gsm_tch_fs"}, {"uncoded": 78}]}

    parts: {"code": <block definition>} (one codeword of it, "args": its parameters), or {"uncoded": n}, n message bits
    sent unchanged; either `"times": m` over (m of them in turn) (decided by sign on soft input). Soft when every coded part is; the status per word is the bits the
    parts corrected together, -1 where one failed (None while no part reports one).
    """
    @classmethod
    def from_config(cls, log, obj):
        from ..serial import load
        parts = []
        for p in obj["parts"]:
            if not isinstance(p, dict) or set(p) - {"code", "uncoded", "args", "times", "comment"} or ("code" in p) == ("uncoded" in p):
                raise ValueError(f"concat: a part is {{\"code\": <block definition>}} or {{\"uncoded\": n}}, not {p}")
            one = load(p["code"], **p.get("args", {})) if "code" in p else int(p["uncoded"])
            parts += [one]*int(p.get("times", 1))
        return cls(log, parts)

    def __init__(self, log, parts):
        sizes = []
        for p in parts:
            if isinstance(p, int):
                if p < 1:
                    raise ValueError(f"concat: {p} uncoded bits")
                sizes.append((p, p))
            else:
                e = p.encoder
                sizes.append((e.num*e.unit, e.den*e.unit))
        if not sizes:
            raise ValueError("concat: no parts")
        super().__init__(log, None, sum(k for k, _ in sizes), sum(n for _, n in sizes))
        self.parts, self.sizes = list(parts), sizes
        self.soft = all(isinstance(p, int) or p.decoder.soft for p in parts)

    def encode(self, bits):
        b = np.asarray(bits).astype(bool).reshape(-1)
        W = len(b)//self.num
        b = b[:W*self.num].reshape(W, self.num)
        out, at = [], 0
        for p, (k, n) in zip(self.parts, self.sizes):
            u = b[:, at:at + k]
            at += k
            c = u if isinstance(p, int) or not W else np.asarray(p.encoder.encode(u.reshape(-1))).astype(bool)
            out.append(c.reshape(W, n))
        return np.concatenate(out, axis=1).reshape(-1)

    def _decode(self, bits):
        x = np.asarray(bits)
        soft = x.dtype.kind == "f"
        W = len(x)//self.den
        x = x[:W*self.den].reshape(W, self.den)
        out, errors, at = [], None, 0
        for p, (k, n) in zip(self.parts, self.sizes):
            r = x[:, at:at + n]
            at += n
            if isinstance(p, int) or not W:
                u = (r < 0) if soft else r.astype(bool)
                u, e = u[:, :k], None
            else:
                if soft and not p.decoder.soft:
                    r = r < 0
                u, e = p.decoder.decode(r.reshape(-1), status=True)
            out.append(np.asarray(u).astype(bool).reshape(W, k))
            if e is not None:
                e = np.asarray(e)
                errors = e if errors is None else np.where((errors < 0) | (e < 0), -1, errors + e)
        return np.concatenate(out, axis=1).reshape(-1), errors
