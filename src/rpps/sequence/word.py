"""A fixed bit word (a sync marker, an access address, a start-of-frame delimiter), as a sequence definition

    {"base": "sequence", "type": "word", "word": "0x1ACFFC1D", "bits": 32, "order": "msb"}

`bits` is the word in the order it is sent: most significant bit first ("msb", the default) or least ("lsb", Bluetooth).
A delimiter search (rp.sync.Delimiter) and a marker (rp.code.Marker) name one, so the two agree.
"""
import re

import numpy as np

from .. import _strings
from ..errors import ConfigError

_s = _strings.of(__name__)

def word_literal(v):
    """Bits a word written as its digits has ("0xEB90": 16, "0b101": 3), None for anything else (a definition's name)"""
    if isinstance(v, str) and (m := re.fullmatch(r"0[xX]([0-9a-fA-F]+)|0[bB]([01]+)", v)):
        return 4*len(m[1]) if m[1] else len(m[2])
    return None

def word_bits(word, bits=None, order="msb"):
    """The bits of a word in transmission order: from an int (or hex string) of `bits` bits, or from a list/array of bits as given"""
    if isinstance(word, (list, tuple, np.ndarray)):
        return np.asarray(word).astype(bool)
    v = int(word, 0) if isinstance(word, str) else int(word)
    if bits is None:
        raise ConfigError(_s.a_word_given_as_a_number())
    n = int(bits)
    if v < 0 or v >> n:
        raise ConfigError(_s.word_is_wider_than_bits(v=v, n=n))
    msb = np.unpackbits(np.frombuffer(v.to_bytes((n + 7)//8, "big"), np.uint8))[-n:] if n else np.zeros(0, np.uint8) # (any width)
    return (msb[::-1] if order == "lsb" else msb).astype(bool)

class Word:
    """A known bit word. `bits`: the bits as sent (bool array); `value`, `n`, `order` as defined"""
    def __init__(self, name, word, bits=None, order="msb"):
        if order not in ("msb", "lsb"):
            raise ConfigError(_s.one_of(what=f"word {name}: order", choices=('msb', 'lsb'), got=order))
        self.name, self.order = name, order
        self.bits = word_bits(word, bits, order)
        self.n = len(self.bits)
        msb = self.bits[::-1] if order == "lsb" else self.bits
        self.value = int("".join("1" if b else "0" for b in msb), 2) if self.n else 0 # (a Python int: any width)

    def __len__(self):
        return self.n

    def __repr__(self):
        return f"<Word {self.name}: {self.value:#x}, {self.n} bits {self.order} first>"

    @staticmethod
    def load(name, obj):
        if "word" not in obj:
            raise ConfigError(_s.word_needs_word_and_bits_when(name=name))
        return Word(name, obj["word"], obj.get("bits"), obj.get("order", "msb"))
