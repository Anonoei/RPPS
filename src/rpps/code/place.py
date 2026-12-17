"""Soft bits received of part of a longer code word, put where they belong among erasures

    word = llrs / rp.code.Place(1920, 480)        # receive: 480 soft bits that are items 480..959 of a 1920-bit word

A code word sent over several blocks (the LTE PBCH sends a quarter of its 1920 rate-matched bits each 10 ms) is decoded from
the whole of it, the quarters not yet received saying nothing (soft value 0). Each call is one word: the part it is given
is the length it is, wherever it came from; a receiver that does not know which part it holds tries each offset
(`rpps.profile.search`, `{"code": "try"}`). Transmitting, with `part`: of each word, the `part` items from `offset` go
out, and with `every` the offset moves on by `part` after that many words, round the word (NB-IoT's NPBCH: each eighth of
a word sent eight times); without `part` it only receives."""
import numpy as np

from ..base import Mod, dtype
from ..base.rpps import Pipe
from ..base.types import Category, Rep
from ..errors import ConfigError, StreamError


class Place(Pipe):
    CATEGORY = Category.CODE
    def __init__(self, length, offset=0, part=None, every=None):
        self.every = None if every is None else int(every)
        self.length, self.offset = int(length), int(offset)
        self.part = None if part is None else int(part)
        if self.part is not None and not 0 < self.part <= self.length:
            raise ConfigError(f"code Place: a part of 1 to {self.length} items, not {part}")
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
        if self.part is None:
            raise ConfigError("code Place only receives, unless it is given the \"part\" of the word that is sent")
        x = np.asarray(data.data)
        if len(x) % self.length or self.offset + self.part > self.length:
            raise StreamError(f"{self}: {self.part} items from {self.offset} of whole words, given {len(x)}")
        words = x.reshape(-1, self.length)
        ctx = dict(data.ctx)
        sent = ctx.get((self, "tx"), 0)
        ctx[(self, "tx")] = sent + len(words)
        first = np.full(len(words), self.offset)
        if self.every:
            first = (first + self.part*((sent + np.arange(len(words)))//self.every)) % self.length
        out = np.take_along_axis(words, first[:, None] + np.arange(self.part), 1).reshape(-1)
        return data.derive(out, Category.CODE, data.DT, Mod, ctx)

    def decode(self, data):
        x = np.asarray(data.data, np.float32)
        if self.offset + len(x) > self.length:
            raise StreamError(f"{self}: {len(x)} soft bits do not fit a word of {self.length} from {self.offset}")
        out = np.zeros(self.length, np.float32)
        out[self.offset:self.offset + len(x)] = x
        return data.derive(out, Category.CODE, dtype.LLR, Mod, dict(data.ctx), rep=Rep.CHANNEL)
