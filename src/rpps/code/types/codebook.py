"""A code given as its list of code words, whatever their structure: the message value picks the word

    {"base": "block", "type": "codebook", "words": ["010110", "001101", ...]}       wM-Bus's 3-out-of-6, 4 bits -> 6

`words[v]` is the code word of the message whose bits (most significant first) are the number `v`: 2^k words of n bits,
all of the same length. For a code with no algebra (constant weight, a table in a standard) this is the whole
definition. Decoding picks the word with the largest correlation with the received LLRs (maximum likelihood on a
memoryless channel; on hard bits, the nearest in Hamming distance, the lowest value on a tie). `errors`: the bits the
chosen word differs from the hard decisions in.
"""
import numpy as np

from ... import _strings
from .code_type import CodeType, as_llr, register, word_errors

_s = _strings.of(__name__)

@register("codebook")
class codebook(CodeType):
    soft = True

    def __init__(self, log, words):
        rows = [[int(c) for c in str(w)] for w in words]
        k = len(rows).bit_length() - 1
        if len(rows) < 2 or len(rows) != 1 << k:
            raise ValueError(_s.codebook_a_power_of_two(len_rows=len(rows)))
        if len({len(r) for r in rows}) != 1 or any(c not in (0, 1) for r in rows for c in r):
            raise ValueError(_s.codebook_words_of_the_same_length())
        if len({tuple(r) for r in rows}) != len(rows):
            raise ValueError(_s.codebook_every_word_once())
        self.words = np.array(rows, np.uint8)
        self.sign = 1.0 - 2.0*self.words # (words, n): +1 for a 0 bit
        super().__init__(log, f"codebook_{k}_{self.words.shape[1]}", k, self.words.shape[1])

    @classmethod
    def from_config(cls, log, obj):
        return cls(log, obj["words"])

    def encode(self, bits):
        msg = np.asarray(bits).astype(np.int64).reshape(-1, self.num)
        value = msg @ (1 << np.arange(self.num - 1, -1, -1))
        return self.words[value].reshape(-1).astype(bool)

    def _decode(self, bits):
        x = np.asarray(bits)
        llr = as_llr(x[:len(x)//self.den*self.den]).reshape(-1, self.den)
        pick = np.argmax(llr @ self.sign.T, axis=1)
        msg = (pick[:, None] >> np.arange(self.num - 1, -1, -1)) & 1
        return msg.reshape(-1).astype(bool), word_errors(llr < 0, self.words[pick])
