import numpy as np

from ... import _strings
from ...errors import ConfigError
from .code_type import CodeType, register

_s = _strings.of(__name__)


@register("check")
class check(CodeType):
    """A block of `k` message bits followed by their check: a code that only detects

    crc: a config/crc name (a CRC, composite or checksum) or one written out. Decoding gives the message bits whether
    the check holds or not, its status 0 for a block that checks and -1 for one that fails (the output's `failed`), so
    the data stays a bit stream: a self-synchronizing descrambler or another code can follow, as they can't a
    `{"link": "crc"}`, which gives packets. Soft input is decided bit by bit.
    """
    def __init__(self, log, crc, k):
        if int(k) < 1:
            raise ConfigError(_s.at_least(what="check: k", least=1, got=k))
        k = int(k)
        super().__init__(log, None, k, k + crc.width)
        self.crc = crc

    @classmethod
    def from_config(cls, log, obj):
        from ... import _config
        ref = obj["crc"]
        op = _config.load("crc", ref) if isinstance(ref, str) else _config.load_obj("crc", "check", {"base": "crc", **ref})
        return cls(log, op.encoder, obj["k"])

    def encode(self, bits):
        words = np.asarray(bits).astype(bool).reshape(-1, self.num)
        return np.concatenate([self.crc.encode(w) for w in words]) if len(words) else np.zeros(0, bool)

    def _decode(self, x, soft=None):
        x = np.asarray(x)
        hard = x < 0 if (x.dtype.kind == "f" if soft is None else soft) else x.astype(bool)
        words = hard[:len(hard)//self.den*self.den].reshape(-1, self.den)
        errors = np.array([0 if self.crc.syndrome(w) == 0 else -1 for w in words], dtype=int)
        return words[:, :self.num].reshape(-1).copy(), errors
