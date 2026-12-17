"""A message segmented into code blocks, each a word of its own (an LDPC or turbo transport block)

    {"base": "block", "type": "code_blocks",
     "code": "block/ldpc/nr_bg1",     each block's code
     "length": 20000,                 message bits (their own check among them)
     "args": {"rv": 0},               arguments every block's code takes
     "per_block": {"kp": [...], "e": [...]},   and each block's own, a list a block: their count is the blocks'
     "check": "crc24_lte_b"}          a CRC each block's message ends with, of the blocks where there are several

The blocks' messages without their checks, one after the other, are the message (`length` bits); their words one after
the other the coded word. How a size picks the blocks is the signal's: expressions in its definition
(config/fec/block/segmented/nr_transport). The decode status is one a message: the blocks' corrected bits together, -1
where a block did not decode or its check failed.
"""
import numpy as np

from ... import _config
from .code_type import CodeType, register
from ... import _strings
_s = _strings.of(__name__)


@register("code_blocks")
class code_blocks(CodeType):
    """A message over several code blocks (see the module)"""

    @classmethod
    def from_config(cls, log, obj):
        from ..serial import load
        per, common = obj["per_block"], obj.get("args") or {}
        counts = {len(v) for v in per.values()}
        if len(counts) != 1 or not counts or 0 in counts:
            raise ValueError(_s.code_blocks_per_block_is_a())
        n = counts.pop()
        made = {}
        blocks = []
        for i in range(n):
            args = {**common, **{k: v[i] for k, v in per.items()}}
            key = tuple(sorted(args.items()))
            if key not in made:
                made[key] = load(obj["code"], **args)
            blocks.append(made[key])
        check = _config.load_ref(f"crc/{obj['check']}").encoder if obj.get("check") and n > 1 else None
        return cls(log, blocks, obj["length"], check)

    def __init__(self, log, blocks, length, check=None):
        self.blocks, self.check = list(blocks), check
        width = 0 if check is None else check.width
        self.sizes = [(b.encoder.num*b.encoder.unit - width, b.encoder.den*b.encoder.unit) for b in self.blocks]
        message = sum(k for k, _ in self.sizes)
        # (blocks of equal size carry what does not divide as filler at the message's end)
        if not 0 <= message - int(length) < len(self.blocks):
            raise ValueError(_s.code_blocks_the_blocks_carry_bits(message=message, length=length))
        super().__init__(log, None, int(length), sum(n for _, n in self.sizes))
        self.soft = all(b.decoder.soft for b in self.blocks)

    def encode(self, bits):
        words = np.asarray(bits).astype(bool).reshape(-1)
        words = words[:len(words)//self.num*self.num].reshape(-1, self.num)
        fill = sum(k for k, _ in self.sizes) - self.num
        out = []
        for w in words:
            w, at = np.concatenate((w, np.zeros(fill, bool))), 0
            for block, (k, _) in zip(self.blocks, self.sizes):
                m = w[at:at + k]
                at += k
                if self.check is not None:
                    m = self.check.encode(m)
                out.append(np.asarray(block.encoder.encode(m)).astype(bool))
        return np.concatenate(out) if out else np.zeros(0, bool)

    def _decode(self, bits, soft=None):
        x = np.asarray(bits)
        soft = x.dtype.kind == "f" if soft is None else soft
        words = x[:len(x)//self.den*self.den].reshape(-1, self.den)
        out, errors = [], np.zeros(len(words), int)
        for f, w in enumerate(words):
            at, parts = 0, []
            for block, (k, n) in zip(self.blocks, self.sizes):
                r = w[at:at + n]
                at += n
                if soft and not block.decoder.soft:
                    r = r < 0
                got, e = block.decoder.decode(r, status=True)
                got = np.asarray(got).astype(bool)
                bad = e is not None and np.any(np.asarray(e) < 0)
                if self.check is not None:
                    bad = bad or self.check.syndrome(got) != 0
                    got = got[:k]
                if bad:
                    errors[f] = -1
                elif errors[f] >= 0 and e is not None:
                    errors[f] += int(np.sum(e))
                parts.append(got)
            out.append(np.concatenate(parts)[:self.num])
        return (np.concatenate(out) if out else np.zeros(0, bool)), errors
