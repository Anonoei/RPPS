"""A block made of parts side by side: each a code of its own, or bits sent as they are"""
import numpy as np

from .code_type import CodeType, register

@register("concat")
class concat(CodeType):
    """Codes side by side, as one block code: the message is the parts' messages in order, the word their codewords in
    the same order (unequal error protection of different codes: a speech frame's protected class and its uncoded one)

        {"base": "block", "type": "concat", "parts": [{"code": "block/uep/gsm_tch_fs"}, {"uncoded": 78}]}

    parts: {"code": <block definition>} (one codeword of it, "args": its parameters), or {"uncoded": n}, n message bits
    sent unchanged; either `"times": m` over (m of them in turn) (decided by sign on soft input). A coded part's `"fill": r`:
    the message has r bits less than its m words hold, the last r zero and coded as such, not in the message (Bluetooth's
    tail bits, which bring a payload to a whole number of 10-bit blocks). Soft when every coded part is; the status per word is the bits the
    parts corrected together, -1 where one failed (None while no part reports one).
    """
    @classmethod
    def from_config(cls, log, obj):
        from ..serial import load
        parts = []
        for p in obj["parts"]:
            if not isinstance(p, dict) or set(p) - {"code", "uncoded", "args", "times", "fill", "comment"} or ("code" in p) == ("uncoded" in p):
                raise ValueError(f"concat: a part is {{\"code\": <block definition>}} or {{\"uncoded\": n}}, not {p}")
            if "fill" in p and "code" not in p:
                raise ValueError("concat: `fill` is for a coded part (the zero bits that complete its last word)")
            one = load(p["code"], **p.get("args", {})) if "code" in p else int(p["uncoded"])
            parts.append((one, int(p.get("times", 1)), int(p.get("fill", 0))))
        return cls(log, parts)

    def __init__(self, log, parts):
        """parts: codes, or bit counts, or (code or count, times, fill)"""
        entries, sizes = [], []
        for p in parts:
            one, times, fill = p if isinstance(p, tuple) else (p, 1, 0)
            if isinstance(one, int):
                if one < 1:
                    raise ValueError(f"concat: {one} uncoded bits")
                sizes.append((one*times, one*times))
            else:
                e = one.encoder
                k = e.num*e.unit*times - fill
                if not 0 <= fill < e.num*e.unit or k < 1:
                    raise ValueError(f"concat: fill {fill} is the zero bits that complete the last of {times} words of {e.num*e.unit} message bits")
                sizes.append((k, e.den*e.unit*times))
            entries.append((one, times, fill))
        if not sizes:
            raise ValueError("concat: no parts")
        super().__init__(log, None, sum(k for k, _ in sizes), sum(n for _, n in sizes))
        self.parts, self.sizes = entries, sizes
        self.soft = all(isinstance(p[0], int) or p[0].decoder.soft for p in entries)

    def encode(self, bits):
        b = np.asarray(bits).astype(bool).reshape(-1)
        W = len(b)//self.num
        b = b[:W*self.num].reshape(W, self.num)
        out, at = [], 0
        for (p, times, fill), (k, n) in zip(self.parts, self.sizes):
            u = b[:, at:at + k]
            at += k
            if fill:
                u = np.concatenate((u, np.zeros((W, fill), bool)), axis=1)
            c = u if isinstance(p, int) or not W else np.asarray(p.encoder.encode(u.reshape(-1))).astype(bool)
            out.append(c.reshape(W, n))
        return np.concatenate(out, axis=1).reshape(-1)

    def _decode(self, bits):
        x = np.asarray(bits)
        soft = x.dtype.kind == "f"
        W = len(x)//self.den
        x = x[:W*self.den].reshape(W, self.den)
        out, errors, at = [], None, 0
        for (p, times, fill), (k, n) in zip(self.parts, self.sizes):
            r = x[:, at:at + n]
            at += n
            if isinstance(p, int) or not W:
                u = (r < 0) if soft else r.astype(bool)
                u, e = u[:, :k], None
            else:
                if soft and not p.decoder.soft:
                    r = r < 0
                u, e = p.decoder.decode(r.reshape(-1), status=True)
                u = np.asarray(u).astype(bool).reshape(W, -1)[:, :k]
                if e is not None:
                    e = np.asarray(e).reshape(W, times)
                    e = np.where((e < 0).any(axis=1), -1, e.sum(axis=1))
            out.append(np.asarray(u).astype(bool).reshape(W, k))
            if e is not None:
                errors = e if errors is None else np.where((errors < 0) | (e < 0), -1, errors + e)
        return np.concatenate(out, axis=1).reshape(-1), errors
