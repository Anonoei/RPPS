"""Streams of check words: parity that may depend on the word before, and offset words in a cycle

    bits * rp.code.load("words/rds")             # 16 data bits to a 26-bit block, offset words A, B, C, D in turn
    data = bits / rp.code.load("words/gps_lnav") # 24 + 6, each word's parity (and polarity) following the one before

A definition, config/fec/words/<name>.json:

    {"k": 16,                                   data bits of a word
     "poly": "0x5B9",                           parity by a generator polynomial, its top bit included (x^10 + ... + 1):
                                                the remainder of data * x^r, most significant bit first
     "parity": [["p29", "d1", "d2"], ...],      or one list per parity bit of what it XORs: "dN" data bit N (from 1),
                                                "pN" bit N (from 1) of the word before, as transmitted
     "invert": "p30",                           the data bits are sent XORed with this bit of the word before
     "offsets": ["0x0FC", "0x198",              XORed onto the parity, one entry per word of a cycle (default none): a
                 {"values": ["0x168", "0x350"], value; a list of values a block may carry; or the values and "by":
                  "by": [1, 4]},                [word of the cycle, its data bit from 0], which says which one is sent
                 "0x1B4"],                      (decoding, when that word did not decode, either is accepted; the
                                                encoder sends any other list's first)
     "burst": 5,                                decoding corrects an error burst up to this long (0: detects only)
     "solve": {"words": [1, 9], "cycle": 10,    encoding, the data bits `bits` of these words (from 0, of every `cycle`
               "bits": ["d23", "d24"],          words) are set so that the parity bits `zero` (as "pN", of the word) are
               "zero": ["p29", "p30"]}}         0: what is given there is not sent (GPS's "t" bits, so the next word
                                                and subframe start uninverted)

The word before the first is taken as zeros. `data / code` takes whole words from wherever it starts: the word and
cycle position of the first bit are the first of the cycle (`rpps.sync.Align` with {"check": {"code": name}} finds
them). It gives each word's k data bits and its status: the bits corrected, -1 where no offset's parity holds (the
data then as received; the item's `failed` mask says which). With parity over the word before, a word received wrong
can fail the next one too. A frame start (`control(name=...)`, `mark_frame()`) begins the cycle again.
"""
from types import SimpleNamespace

import numpy as np
from ..math import gf2

from .. import _config
from ..base.rpps import STREAM
from ..errors import ConfigError
from .coding import Coding, _impl
from .types.code_type import CodeType

def _int(v):
    return int(v, 0) if isinstance(v, str) else int(v)

class wordcode(CodeType):
    """The code of a words definition (see module)"""
    def __init__(self, log, k, poly=None, parity=None, invert=None, offsets=None, burst=0, solve=None, name="words"):
        k = int(k)
        if (poly is None) == (parity is None):
            raise ConfigError(f"{name}: give the parity as \"poly\" or as \"parity\" lists, one of them")
        prev = []
        if poly is not None:
            poly = _int(poly)
            r = poly.bit_length() - 1
            A = np.zeros((r, k), np.uint8)
            for i in range(k): # The remainder of x^(r + k-1-i): what data bit i adds
                v = 1 << (r + k - 1 - i)
                for b in range(r + k - 1, r - 1, -1):
                    if v >> b & 1:
                        v ^= poly << (b - r)
                A[:, i] = (v >> np.arange(r - 1, -1, -1)) & 1
            terms = [[] for _ in range(r)]
        else:
            r = len(parity)
            A = np.zeros((r, k), np.uint8)
            terms = [[] for _ in range(r)]
            for j, row in enumerate(parity):
                for t in row:
                    kind, i = self._term(t, name)
                    if kind == "d":
                        if not 1 <= i <= k:
                            raise ConfigError(f"{name}: {t} is not a data bit (d1..d{k})")
                        A[j, i - 1] ^= 1
                    else:
                        terms[j].append(i)
                        prev.append(i)
        if r < 1 or r > 62:
            raise ConfigError(f"{name}: 1 to 62 parity bits, not {r}")
        n = k + r
        self.invert = None
        if invert is not None:
            kind, i = self._term(invert, name)
            if kind != "p":
                raise ConfigError(f"{name}: invert names a bit of the word before (\"p30\"), not {invert!r}")
            self.invert = i
            prev.append(i)
        if any(not 1 <= i <= n for i in prev):
            raise ConfigError(f"{name}: bits of the word before are p1..p{n}")
        super().__init__(log, name, k, n)
        self.n, self.k, self.r = n, k, r
        self.history = 0 if not prev else n - min(prev) + 1 # bits of the stream before a word that it needs
        h = self.history
        self.A = A
        self.B = np.zeros((r, h), np.uint8) # parity from the word before, over its last `history` bits
        for j, ps in enumerate(terms):
            for i in ps:
                self.B[j, i - 1 - (n - h)] ^= 1
        # Syndrome of a window [history bits, word]: parity received + parity of the data (recovered) + the previous bits
        H = np.concatenate((self.B, A, np.eye(r, dtype=np.uint8)), axis=1)
        if self.invert is not None:
            H[:, self.invert - 1 - (n - h)] ^= (A.sum(axis=1) & 1).astype(np.uint8)
        self.H = H
        self._w = 1 << np.arange(r - 1, -1, -1, dtype=np.int64)
        self.offsets, self.by = [], []
        for e in (offsets if offsets is not None else [0]):
            by = None
            if isinstance(e, dict):
                if set(e) - {"values", "by"} or "values" not in e:
                    raise ConfigError(f"{name}: an offset is a value, a list, or {{\"values\": [...], \"by\": [word, bit]}}")
                by, e = e.get("by"), e["values"]
            vals = np.array([_int(v) for v in (e if isinstance(e, list) else [e])], np.int64)
            if not len(vals) or vals.min() < 0 or vals.max() >= 1 << r:
                raise ConfigError(f"{name}: offset words have {r} bits")
            if by is not None and (len(vals) != 2 or not 0 <= by[0] < len(self.offsets) or not 0 <= by[1] < k):
                raise ConfigError(f"{name}: \"by\" names an earlier word of the cycle and one of its data bits, and picks "
                                  "of two values")
            self.offsets.append(vals)
            self.by.append(None if by is None else (int(by[0]), int(by[1])))
        self.cycle = len(self.offsets)
        self.solve = None if solve is None else self._solver(solve, name)
        # Syndrome of every single burst up to `burst` bits: what to flip
        self.burst = int(burst)
        self.errors_of = {}
        E = self.H[:, h:] # (an error in the word itself)
        for length in range(1, self.burst + 1):
            for inner in range(max(1, 1 << max(length - 2, 0))):
                pat = np.ones(length, np.uint8)
                if length > 2:
                    pat[1:-1] = (inner >> np.arange(length - 2)) & 1
                for at in range(n - length + 1):
                    e = np.zeros(n, np.uint8)
                    e[at:at + length] = pat
                    s = int(((E @ e) & 1) @ self._w)
                    if s and (s not in self.errors_of or e.sum() < self.errors_of[s].sum()):
                        self.errors_of[s] = e

    def _solver(self, solve, name):
        """(words, cycle, data bit indices, parity rows, inverse over GF(2)) of a "solve" (see module)"""
        if not isinstance(solve, dict) or set(solve) - {"words", "cycle", "bits", "zero"} or "bits" not in solve or "zero" not in solve:
            raise ConfigError(f"{name}: solve is {{\"words\", \"cycle\", \"bits\": [\"dN\", ...], \"zero\": [\"pN\", ...]}}")
        bits, rows = [], []
        for t in solve["bits"]:
            kind, i = self._term(t, name)
            if kind != "d" or not 1 <= i <= self.k:
                raise ConfigError(f"{name}: solve's bits are data bits d1..d{self.k}, not {t!r}")
            bits.append(i - 1)
        for t in solve["zero"]:
            kind, i = self._term(t, name)
            if kind != "p" or not self.k < i <= self.n:
                raise ConfigError(f"{name}: solve zeroes parity bits p{self.k + 1}..p{self.n}, not {t!r}")
            rows.append(i - 1 - self.k)
        M = self.A[np.ix_(rows, bits)]
        if len(bits) != len(rows) or gf2.rank(M) < len(bits):
            raise ConfigError(f"{name}: solve's bits do not set its parity bits (as many of each, independent)")
        cycle = int(solve.get("cycle", 1))
        words = sorted({int(w) for w in solve.get("words", range(cycle))})
        if cycle < 1 or any(not 0 <= w < cycle for w in words):
            raise ConfigError(f"{name}: solve's words are 0..{cycle - 1} of its cycle")
        n = len(bits)
        inv = gf2.rref(np.concatenate((M, np.eye(n, dtype=np.uint8)), axis=1), n)[0][:, n:] # [M | I] -> [I | M^-1]
        return words, cycle, np.array(bits), np.array(rows), inv

    @staticmethod
    def _term(t, name):
        t = str(t)
        if len(t) < 2 or t[0] not in "dp" or not t[1:].isdigit():
            raise ConfigError(f"{name}: a parity term is \"dN\" or \"pN\", not {t!r}")
        return t[0], int(t[1:])

    @classmethod
    def from_config(cls, log, obj, name="words"):
        if "k" not in obj:
            raise ConfigError(f"{name}: a words code needs \"k\", its data bits")
        return cls(log, obj["k"], obj.get("poly"), obj.get("parity"), obj.get("invert"), obj.get("offsets"),
                   obj.get("burst", 0), obj.get("solve"), name)

    def syndromes(self, bits, starts):
        """The syndrome (an int: the offset word of an error-free block) of the words at `starts`, each with `history` bits
        before it in `bits`"""
        starts = np.asarray(starts, np.int64)
        w = np.asarray(bits, np.uint8)[starts[:, None] + np.arange(-self.history, self.n)]
        return gf2.matmul(w, self.H.T) @ self._w

    @staticmethod
    def new_stream():
        return SimpleNamespace(prev=None, index=0, data=[], count=0)

    def encode(self, bits, state=None):
        """Words of the data bits (a whole number of k); `state` (`new_stream()`) goes on from the last call"""
        st = self.new_stream() if state is None else state
        d = np.asarray(bits).astype(np.uint8).reshape(-1)
        if len(d) % self.k:
            raise ValueError(f"{len(d)} bits: not whole words of {self.k}")
        d = d.reshape(-1, self.k)
        h = self.history
        prev = np.zeros(h, np.uint8) if st.prev is None else st.prev
        out = np.empty((len(d), self.n), np.uint8)
        for i, word in enumerate(d):
            p = st.index
            if p == 0:
                st.data = []
            st.data.append(word.copy())
            vals = self.offsets[p]
            off = vals[0] if self.by[p] is None else vals[int(st.data[self.by[p][0]][self.by[p][1]])]
            offbits = (int(off) >> np.arange(self.r - 1, -1, -1)) & 1
            if self.solve is not None and getattr(st, "count", 0) % self.solve[1] in self.solve[0]:
                _, _, at, rows, inv = self.solve
                word = word.copy()
                word[at] = 0
                rest = ((self.A @ word) + (self.B @ prev) + offbits)[rows] & 1
                word[at] = (inv @ rest) & 1 # A[rows, at] @ x = rest: those parity bits 0
                st.data[-1] = word.copy()
            par = ((self.A @ word) + (self.B @ prev) + offbits) & 1
            sent = word if self.invert is None else word ^ prev[self.invert - 1 - (self.n - h)]
            out[i, :self.k], out[i, self.k:] = sent, par
            if h:
                prev = np.concatenate((prev, out[i]))[-h:]
            st.index = (p + 1) % self.cycle
            st.count = getattr(st, "count", 0) + 1
        st.prev = prev
        return out.reshape(-1).astype(bool)

    def _decode(self, bits, state=None):
        st = self.new_stream() if state is None else state
        x = np.asarray(bits)
        x = (x < 0) if x.dtype.kind == "f" else x.astype(bool)
        x = x.astype(np.uint8).reshape(-1)
        count = len(x)//self.n
        x = x[:count*self.n].reshape(count, self.n)
        h = self.history
        prev = np.zeros(h, np.uint8) if st.prev is None else st.prev
        out = np.empty((count, self.k), np.uint8)
        errors = np.zeros(count, int)
        for i in range(count):
            word = x[i].copy()
            s = int(((self.H @ np.concatenate((prev, word))) & 1) @ self._w)
            p = st.index
            if p == 0:
                st.data = []
            choices = self.offsets[p]
            if self.by[p] is not None and len(st.data) > self.by[p][0] and st.data[self.by[p][0]] is not None:
                choices = choices[[int(st.data[self.by[p][0]][self.by[p][1]])]] # the earlier word says which
            found = None
            for off in choices:
                r = s ^ int(off)
                if not r:
                    found = np.zeros(self.n, np.uint8)
                    break
                e = self.errors_of.get(r)
                if e is not None and (found is None or e.sum() < found.sum()):
                    found = e
            if found is None:
                errors[i] = -1
            else:
                word ^= found
                errors[i] = int(found.sum())
            out[i] = word[:self.k] if self.invert is None else word[:self.k] ^ prev[self.invert - 1 - (self.n - h)]
            st.data.append(out[i].copy() if errors[i] >= 0 else None)
            if h:
                prev = np.concatenate((prev, word))[-h:]
            st.index = (p + 1) % self.cycle
        st.prev = prev
        return out.reshape(-1).astype(bool), errors

class Words(Coding):
    """A stream of check words (see module): `bits / code` the data bits, each word's status in `errors` and `failed`"""
    SCOPE = STREAM # The word before and the place in the cycle
    folder = "words"
    CONTROLS = {"name": "restart"}

    @staticmethod
    def load(name, obj, decoder=None):
        from ..logger import Logger
        if decoder is not None:
            raise ConfigError(f"words {name}: a words code has no other decoder")
        log = Logger().Child("Coding", _config.LOG_CODING).Child(name)
        code = wordcode.from_config(log, obj, name)
        return _impl(Words, name)(code, code)

    def _frame_start(self, data, ctx, enc):
        if self._restart:
            ctx.pop((self, enc, "word"), None)
        super()._frame_start(data, ctx, enc)

    def _process(self, coder, x, ctx, enc):
        if not len(x):
            return np.zeros(0, dtype=bool), None
        key = (self, enc, "word")
        st = SimpleNamespace(**vars(ctx[key])) if key in ctx else coder.new_stream()
        st.data = list(st.data)
        ctx[key] = st
        if enc:
            return coder.encode(x, state=st), None
        return coder.decode(x, state=st, status=True)

def load_words(name):
    """The `wordcode` of a words definition: "rds" is config/fec/words/rds.json"""
    from .serial import load
    return load(f"words/{str(name).removeprefix('words/')}").encoder
