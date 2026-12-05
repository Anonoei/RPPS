"""Soft bits received of part of a longer code word, put where they belong among erasures

    word = llrs / rp.code.Place(1920, 480)        # receive: 480 soft bits that are items 480..959 of a 1920-bit word

A code word sent over several blocks (the LTE PBCH sends a quarter of its 1920 rate-matched bits each 10 ms) is decoded from
the whole of it, the quarters not yet received saying nothing (soft value 0). Each call is one word: the part it is given
is the length it is, wherever it came from; a receiver that does not know which part it holds tries each offset
(`rpps.profile.search`, `{"code": "try"}`). Only receiving: what is sent of a word is the code's rate matching."""
import numpy as np

from ..base import Mod, dtype
from ..base.rpps import Pipe
from ..base.types import Category, Rep
from ..errors import ConfigError, StreamError


class Place(Pipe):
    CATEGORY = Category.CODE

    def __init__(self, length, offset=0):
        self.length, self.offset = int(length), int(offset)
        if self.length < 1 or not 0 <= self.offset < self.length:
            raise ConfigError(f"code Place: a word of 1 item or more and an offset inside it, not {length}, {offset}")

    def __str__(self):
        return f"Place:{self.offset}/{self.length}"

    def takes(self, encode):
        return {Rep.CHANNEL} if not encode else {Rep.DATA, Rep.CHANNEL}

    def pos_rate(self, decode):
        return 1.0

    def batch_key(self, n):
        """For words of `n` soft bits placed many at once (`decode_words`; see rpps.code.coding), or None: they don't fit"""
        return None if self.offset + n > self.length else ("place", self.length, self.offset, n)

    def decode_words(self, words):
        out = np.zeros((len(words), self.length), np.float32)
        out[:, self.offset:self.offset + words.shape[1]] = words
        return out

    def encode(self, data):
        raise ConfigError("code Place only receives (what is sent of a word is its code's rate matching)")

    def decode(self, data):
        x = np.asarray(data.data, np.float32)
        if self.offset + len(x) > self.length:
            raise StreamError(f"{self}: {len(x)} soft bits do not fit a word of {self.length} from {self.offset}")
        out = np.zeros(self.length, np.float32)
        out[self.offset:self.offset + len(x)] = x
        return data.derive(out, Category.CODE, dtype.LLR, Mod, dict(data.ctx), rep=Rep.CHANNEL)
