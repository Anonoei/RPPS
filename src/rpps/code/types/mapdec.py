"""Maximum a-posteriori decoders: `bcjr` for convolutional codes, `trellis` for linear block codes (`trellis.siso`)

What a trellis's input symbol is decides what comes out: a convolutional code's (the encoder register as state) is the
information bit; a block code's syndrome trellis (Wolf's) has the coded bit, and 2^(n-k) states, practical for short
codes (Hamming, small BCH), not for LDPC.
"""
import numpy as np

from ... import _effort
from ...math import gf2
from .code_type import CodeType, as_llr, register, word_errors
from .conv import generators_of, termination_of
from .trellis import Trellis, siso
from .viterbi import viterbi


@register("bcjr")
class bcjr_conv(viterbi):
    """BCJR (MAP) decoder for feed-forward convolutional codes: same definition as `viterbi`

    maxlog: max-log-MAP (no log-sum-exp, insensitive to the LLR scale)
    hard_llr: the LLR magnitude given to hard input bits (log-MAP needs a guess at the channel; this is p = 5%)
    decode() takes hard bits or LLRs; `app()` returns the a-posteriori LLR of every information bit.
    """
    soft = True
    stream = False # Decodes a whole frame: in a stream the data is collected until it ends

    @classmethod
    def from_config(cls, log, obj):
        return cls(log, obj["num"], obj["den"], obj["constraint"], generators_of(obj), obj.get("puncture"),
                   termination_of(obj), obj.get("maxlog", False), obj.get("hard_llr", 2.94), obj.get("invert"))

    def __init__(self, log, num, den, constraint, generator, puncture=None, termination="truncated", maxlog=False, hard_llr=2.94,
                 invert=None):
        super().__init__(log, num, den, constraint, generator, puncture, termination, invert)
        self.maxlog, self.hard_llr = maxlog, hard_llr

    def app(self, bits, soft=None):
        """A-posteriori LLR of each information bit (the tail of a terminated code is left out)"""
        llr = self.depuncture(as_llr(bits, soft, self.hard_llr))    # (T, n)
        if self.invert is not None:
            llr = llr*self.invert[None, :] # An inverted output's 0 means 1
        tail = self.termination == "tailbiting"
        post = siso(self.trellis, llr[None], self.trellis.llr_table, start=None if tail else 0,
                    end=0 if self.terminated else None, circular=tail and len(llr) > 0,
                    maxlog=_effort.choice("maxlog", self.maxlog))
        out = post.llr()[0]
        return out[:max(0, len(out) - (self.con - 1))] if self.terminated else out

    def _decode(self, bits, soft=None):
        return self.app(bits, soft) < 0, None

@register("trellis")
class trellis(CodeType):
    """Maximum a-posteriori decoder for a linear block code, on its syndrome trellis

    Corrects what the code can correct (a single error for Hamming) from hard bits, and uses LLRs when given.
    The message is the first k bits of each word (systematic). Built from the code's own parity-check matrix.
    """
    soft = True

    @classmethod
    def from_encoder(cls, log, enc, **kw):
        return cls(log, np.asarray(enc.check).T, **kw)

    def __init__(self, log, H, maxlog=False, hard_llr=2.94):
        H = np.asarray(H, dtype=np.uint8)
        m, n = H.shape
        super().__init__(log, None, n - m, n)
        self.maxlog, self.hard_llr = maxlog, hard_llr
        self.H = H
        self.trellis = Trellis.syndrome(H)

    def app(self, bits, soft=None):
        """A-posteriori LLRs of the coded bits, (words, n)"""
        llr = as_llr(bits, soft, self.hard_llr)
        llr = llr[:len(llr)//self.den*self.den].reshape(-1, self.den)
        return siso(self.trellis, llr[:, :, None], self.trellis.llr_table, start=0, end=0,
                    maxlog=_effort.choice("maxlog", self.maxlog)).llr()

    def _decode(self, bits, soft=None):
        x = np.asarray(bits)
        words = self.app(x, soft) < 0
        hard = (x < 0) if (soft or (soft is None and x.dtype.kind == "f")) else x.astype(bool)
        ok = ~gf2.matmul(words, self.H.T).any(axis=1) # MAP per bit need not be a codeword
        return words[:, :self.num].reshape(-1), word_errors(hard[:words.size], words, ok)
