"""Shift registers, a bit at a time (get_bit, advance) or a block at a time (get_bits, scramble, descramble)

Every form is linear over GF(2), so one set of tables, found by stepping the register, runs a block of any of them with no
loop over its bits. A register of shape (rows, length) is many registers, one a row, run together: the block forms take
bits (rows, n), or (n,) for every row. The bit forms take one register.
"""
import copy
from typing import TYPE_CHECKING, Any

import numpy as np

from ..math import gf2

_TABLES = {} # {(class, length, taps): _Tables}

class _Tables:
    """delays: the delays of the bits through the register that the keystream XORs; ring[j]: the next `length` outputs of
    a register holding only bit j, zeros in; fill[a]: the register a steps after a 1 went into an empty one;
    hold[n][j]: what bit j alone leaves in the register after n steps of zeros in (nothing after `length`)"""
    def __init__(self, reg):
        L = reg.length
        def one(i=None):
            c = reg.clone()
            c.lfsr = np.zeros(L, dtype=bool)
            if i is not None:
                c.lfsr[i] = True
            return c
        c = one()
        out = [c.advance(b, True) for b in [1] + [0]*L]
        self.delays = [t for t in range(1, L + 1) if out[t]]
        self.ring, shift = np.zeros((L, L), np.uint8), np.zeros((L, L), np.uint8)
        for j in range(L):
            c = one(j)
            self.ring[j] = [c.advance(0, True) for _ in range(L)]
            c = one(j)
            c.advance(0, True)
            shift[j] = c.lfsr
        c = one()
        self.fill = np.zeros((L, L), np.uint8)
        for a in range(L):
            c.advance(int(a == 0), True)
            self.fill[a] = c.lfsr
        self.hold = [np.eye(L, dtype=np.uint8)]
        for _ in range(L):
            self.hold.append((self.hold[-1] @ shift) & 1)

class LFSR:
    if TYPE_CHECKING: # (a mixin: its host class has the rest)
        def __getattr__(self, name: str) -> Any: ...
    __slots__ = ("_seed", "lfsr")
    def __init__(self, seed):
        self._seed = np.array(seed, copy=True)
        self.lfsr = np.array(seed, copy=True)

    def __str__(self):
        return f"{type(self).__name__}"

    def reset(self):
        self.lfsr = self._seed.copy()

    def clone(self):
        """Independent copy, in its current state"""
        c = copy.copy(self)
        c.lfsr = self.lfsr.copy() # (the register is all that changes: the taps and the seed are shared)
        return c

    def __deepcopy__(self, memo):
        return self.clone()

    def fresh(self):
        """Independent copy, at the seed"""
        c = self.clone()
        c.reset()
        return c

    def get_bit(self):
        ...

    def advance(self, bit, descramble=False):
        """One step of a self-synchronizing (feedthrough) scrambler: `bit` in, the scrambled or descrambled bit out

        The register holds what went through the scrambler, not a free-running keystream: the scrambler feeds its own output
        back (y[n] = d[n] ^ taps of the past y), the descrambler the bits it receives (d[n] = y[n] ^ the same taps of the past y).
        Joined mid-stream a descrambler is right after one register length of bits"""
        raise NotImplementedError()

    @property
    def length(self):
        return self.lfsr.shape[-1]

    def _tables(self):
        key = (type(self), self.length, self._key())
        t = _TABLES.get(key)
        if t is None:
            t = _TABLES[key] = _Tables(self)
        return t

    def delays(self):
        """The delays t whose bits through the register (what went in, scrambling; what came in, descrambling) the
        keystream XORs"""
        return self._tables().delays

    def scramble(self, bits):
        """A block through the register, as advance does a bit: (..., n) bits in, the scrambled ones out"""
        return self._block(bits, False)

    def descramble(self, bits):
        """The other way: the bits that came in go through the register"""
        return self._block(bits, True)

    def _block(self, bits, descramble):
        t = self._tables()
        bits = np.asarray(bits).astype(np.uint8) & 1
        n, L = bits.shape[-1], self.length
        k = min(n, L)
        state = self.lfsr.astype(np.uint8)
        start = (state @ t.ring) & 1 # what the register alone adds to the first `length` bits
        u = np.array(np.broadcast_to(bits, np.broadcast_shapes(bits.shape, start.shape[:-1] + (n,))))
        if descramble:
            through = u
            out = gf2.fir(u, t.delays)
            out[..., :k] ^= start[..., :k]
        else:
            u[..., :k] ^= start[..., :k]
            out = through = gf2.recur(u, t.delays)
        # The register after: what is left of the old state, and what the last `length` bits through it left
        newest = through[..., ::-1][..., :k]
        self.lfsr = (((state @ t.hold[k]) ^ (newest @ t.fill[:k])) & 1).astype(self.lfsr.dtype)
        return out.astype(bool)

    def get_bits(self, n):
        """The next n bits of the free-running register, as n get_bit would give them: (..., n)"""
        return self.scramble(np.zeros(self.lfsr.shape[:-1] + (int(n),), dtype=np.uint8))

class fibonacci(LFSR):
    __slots__ = ("taps")
    name = "Fibonacci"

    def __init__(self, seed, taps):
        super().__init__(seed)
        self.taps = taps

    def __str__(self):
        return f"{super().__str__()}:{self.taps.tolist()}"

    def get_bit(self):
        # Xor taps sequentially
        new_bit = np.bitwise_xor.reduce(self.lfsr[self.taps - 1]) & 1
        # shift one place to the right, [1,0,1,0,1,#] >> 1 = [#,1,0,1,0,1]
        self.lfsr[1:] = self.lfsr[:-1]  # clock LFSR
        self.lfsr[0] = new_bit  # set left-most bit (input bit)
        # return right-most bit (output bit)
        return self.lfsr[-1]

    def advance(self, bit, descramble=False):
        # lfsr[0] is the newest bit that went through: delay t is lfsr[t - 1]
        out = bool(bit) ^ bool(np.bitwise_xor.reduce(self.lfsr[self.taps - 1]) & 1)
        self.lfsr[1:] = self.lfsr[:-1]
        self.lfsr[0] = bool(bit) if descramble else out
        return out

    def _key(self):
        return tuple(int(t) for t in self.taps)

    def get_bits(self, n):
        # (its output is the register's far end after the step: what it held, then what is fed back)
        held = np.array(self.lfsr[..., ::-1], dtype=bool)
        new = self.scramble(np.zeros(self.lfsr.shape[:-1] + (int(n),), dtype=np.uint8))
        return np.concatenate((held, new), axis=-1)[..., 1:int(n) + 1]

class Galois(LFSR):
    __slots__ = ("_poly", "toggle", "toggle_rev")
    name = "Galois"

    def __init__(self, seed, toggle):
        super().__init__(seed)
        self._poly = toggle
        L = np.shape(seed)[-1]
        self.toggle = np.zeros((L,), bool)
        self.toggle[L - toggle] = True
        self.toggle_rev = self.toggle[::-1].copy() # The same polynomial, register mirrored (for the left-shifting form)

    def __str__(self):
        return f"{super().__str__()}:{self._poly.astype(int)}"

    def _key(self):
        return tuple(int(t) for t in self._poly)

class galois_left(Galois):
    name = "Galois Left"
    def get_bit(self):
        lsb = self.lfsr[0]
        self.lfsr[:-1] = self.lfsr[1:]  # clock LFSR toward the output end
        self.lfsr[-1] = 0

        if lsb:
            self.lfsr = np.bitwise_xor(self.lfsr, self.toggle_rev)
        return lsb

    def advance(self, bit, descramble=False):
        out = bool(bit) ^ bool(self.lfsr[0])
        fed = bool(bit) if descramble else out
        self.lfsr[:-1] = self.lfsr[1:]
        self.lfsr[-1] = 0
        if fed:
            self.lfsr = np.bitwise_xor(self.lfsr, self.toggle_rev)
        return out


class galois_right(Galois):
    name = "Galois Right"
    def get_bit(self):
        msb = self.lfsr[-1]
        self.lfsr[1:] = self.lfsr[:-1]  # clock LFSR toward the output end
        self.lfsr[0] = 0

        if msb:
            self.lfsr = np.bitwise_xor(self.lfsr, self.toggle)
        return msb

    def advance(self, bit, descramble=False):
        out = bool(bit) ^ bool(self.lfsr[-1])
        fed = bool(bit) if descramble else out
        self.lfsr[1:] = self.lfsr[:-1]
        self.lfsr[0] = 0
        if fed:
            self.lfsr = np.bitwise_xor(self.lfsr, self.toggle)
        return out
