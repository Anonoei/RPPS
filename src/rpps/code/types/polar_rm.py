"""A polar code with its rate matching: K bits, CRC included, to E bits

    {"base": "block", "type": "polar_rm", "K": 56, "E": 864,
     "tables": {"sequence": "nr/polar_sequence",    the reliability sequence, the input interleaver (used when
                "interleaver": "nr/polar_interleave",   "interleave" is true) and the 32-part sub-block interleaver:
                "subblock": "nr/polar_subblock"},       config tables of one column of indices
     "nmax": 9,                    the largest code, 2^nmax bits (9: downlink, 10: uplink)
     "interleave": true,           the input interleaver of 5.3.1.1 (I_IL: downlink)
     "bil": false,                 the coded-bit interleaver of 5.4.1.3 (I_BIL: uplink)
     "crc": "crc/crc24_nr_c",      the CRC the last bits of the K carry (the list decoder picks the path it checks)
     "ones": 24,                   the CRC computed over that many ones before the message (a DCI's)
     "pc": 0, "pcwm": 0,           parity-check bits (5.3.1.2) and how many of them go to the minimum row weight indices
     "list": 8,
     "free": false}                the mask is not known (an RNTI nobody gave): the best path is the word, and the mask its CRC
                                   carries comes out as 16 more bits after the message (encode takes them there)

N = 2^n from E and K (5.3.1); the K information positions are the most reliable of the polar sequence (config table
nr/polar_sequence) below N, past those the rate matching punctures or shortens (5.4.1.1); the N coded bits go through the
32-part sub-block interleaver into a circular buffer, read by repetition (E >= N), puncturing (K/E <= 7/16: the first
N - E not sent) or shortening (the last N - E not sent, known zeros). `pc` parity-check bits (n_PC; an uplink control
message's 3, `pcwm` 1 when E - K + 3 > 192) take K + n_PC of the most reliable positions: n_PC - n_PC^wm at the least reliable of
them, the others at the minimum row weight ones of the rest (ties to the most reliable); each is the parity of the information
bits before it through a 5-bit cyclic register (the numpy list decoder forces it; the native kernel has no such form).

encode(): messages of K - crc bits, the CRC attached (`mask`: XORed onto the last 16 CRC bits, an RNTI), to E bits each.
decode(): E soft bits (positive = 0) a codeword; the punctured positions erased, the shortened known, repetitions added;
then a list decoder (rpps.code.types.polar.scl) and the first path whose CRC checks; errors -1 when none does.
`paths(x)`: every path's K bits (deinterleaved, CRC included) and metric, for a blind search over masks (a PDCCH's RNTIs).
"""
import functools

import numpy as np

from ... import _effort
from .code_type import CodeType, register, as_llr, word_errors
from .polar import encode_u, scl

KNOWN = 1e3 # The LLR of a shortened bit: known to be 0

@functools.lru_cache(maxsize=None)
def _table(name):
    from ... import _config
    return [r[1] for r in _config.read(_config.find("table", name))["rows"]]

def sequence(N, table):
    """Bit indices below N from least to most reliable (5.3.1.2), from the table `table`"""
    return np.array([q for q in _table(table) if q < N], np.int64)

def input_pattern(K, table):
    """Pi(k) of the input interleaver for K bits (5.3.1.1), from the table `table`"""
    p = _table(table)
    if K > len(p):
        raise ValueError(f"polar_rm: the input interleaver takes up to {len(p)} bits, not {K}")
    return np.array([v - (len(p) - K) for v in p if v >= len(p) - K], np.int64)

def code_size(K, E, nmax):
    """n of N = 2^n (5.3.1)"""
    le = int(np.ceil(np.log2(E)))
    n1 = le - 1 if (E <= 9/8*2**(le - 1) and K/E < 9/16) else le
    n2 = int(np.ceil(np.log2(8*K)))
    return max(min(n1, n2, nmax), 5)

def subblock(N, table):
    """J(n): the coded bit the sub-block interleaver puts at n (5.4.1.1), the 32 parts of the table `table`"""
    n = np.arange(N)
    return np.array(_table(table))[32*n//N]*(N//32) + n % (N//32)

def triangle(E):
    """The coded-bit interleaver (5.4.1.3): f_k = e_order[k]"""
    T = int(np.ceil((np.sqrt(8*E + 1) - 1)/2))
    v = -np.ones((T, T), np.int64)
    k = 0
    for i in range(T):
        for j in range(T - i):
            if k < E:
                v[i, j] = k
            k += 1
    order = [v[i, j] for j in range(T) for i in range(T - j) if v[i, j] >= 0]
    return np.array(order, np.int64)


@register("polar_rm")
class polar_rm(CodeType):
    """A polar code of K bits sent as E (see the module)"""
    soft = True
    CONTROLS = {"mask": "live"}

    def __init__(self, log, K, E, tables, nmax=9, interleave=True, bil=False, crc=None, ones=0, size=8, mask=0, free=False, pc=0, pcwm=0):
        self.K, self.E, self.nmax = int(K), int(E), int(nmax)
        self.crc, self.ones, self.size, self.mask = crc, int(ones), int(size), int(mask)
        self.width = 0 if crc is None else crc.width
        self.free = bool(free)
        if self.free and crc is None:
            raise ValueError("polar_rm: a free mask is the CRC's: it needs a crc")
        if self.K > self.E or self.K <= self.width:
            raise ValueError(f"polar_rm: K {self.K} needs E >= K and more than the {self.width} CRC bits")
        n = code_size(self.K, self.E, self.nmax)
        N = self.N = 1 << n
        self.J = subblock(N, tables["subblock"])
        Q = sequence(N, tables["sequence"])
        frozen_tmp = set()
        if self.E < N:
            if self.K/self.E <= 7/16: # Puncturing
                frozen_tmp |= set(self.J[:N - self.E].tolist())
                top = int(np.ceil(3*N/4 - self.E/2)) if self.E >= 3*N/4 else int(np.ceil(9*N/16 - self.E/4))
                frozen_tmp |= set(range(top))
            else: # Shortening
                frozen_tmp |= set(self.J[self.E:].tolist())
        self.pc_n, self.pcwm = int(pc), int(pcwm)
        if not 0 <= self.pcwm <= self.pc_n:
            raise ValueError(f"polar_rm: {self.pcwm} minimum-weight parity bits of {self.pc_n}")
        if self.K + self.pc_n > self.E:
            raise ValueError(f"polar_rm: K {self.K} and {self.pc_n} parity bits do not fit E {self.E}")
        qi = [q for q in Q if q not in frozen_tmp][-(self.K + self.pc_n):] # (least to most reliable)
        pcpos = qi[:self.pc_n - self.pcwm]
        if self.pcwm:
            rest = qi[self.pc_n:]
            weight = [bin(q).count("1") for q in rest] # (the row weight is 2^this)
            low = min(weight)
            pcpos += [q for q, w in zip(rest, weight) if w == low][-self.pcwm:]
        self.pcpos = np.sort(np.array(pcpos, np.int64))
        self.info = np.sort(np.array([q for q in qi if q not in set(pcpos)], np.int64))
        self.frozen = np.ones(N, bool)
        self.frozen[self.info] = False
        self.frozen[self.pcpos] = False
        self.pcmask = np.zeros(N, bool)
        self.pcmask[self.pcpos] = True
        self.pi = input_pattern(self.K, tables["interleaver"]) if interleave else np.arange(self.K)
        self.bil = triangle(self.E) if bil else None
        self.punctured = self.E < N and self.K/self.E <= 7/16
        super().__init__(log, f"polar_rm_{self.K}_{self.E}", self.K - self.width + (16 if self.free else 0), self.E)

    @classmethod
    def from_config(cls, log, obj):
        crc = None
        if obj.get("crc"):
            from ... import _config
            crc = _config.load_ref(obj["crc"]).encoder
        tables = obj.get("tables") or {}
        if set(tables) != {"sequence", "interleaver", "subblock"}:
            raise ValueError("polar_rm: \"tables\" names the \"sequence\", \"interleaver\" and \"subblock\" tables")
        return cls(log, obj["K"], obj["E"], tables, obj.get("nmax", 9), obj.get("interleave", True), obj.get("bil", False), crc,
                   obj.get("ones", 0), obj.get("list", 8), obj.get("mask", 0), obj.get("free", False), obj.get("pc", 0), obj.get("pcwm", 0))

    def control(self, mask=None):
        if mask is not None:
            self.mask = int(mask)

    def _mask_bits(self, mask):
        m = np.zeros(self.width, np.uint8)
        b = min(16, self.width)
        m[self.width - b:] = [(int(mask) >> (b - 1 - i)) & 1 for i in range(b)]
        return m

    def attach(self, msg, mask=None):
        """The K bits: the message and its CRC (over `ones` ones and the message), the mask on the CRC's last 16 bits"""
        msg = np.asarray(msg, np.uint8)
        if self.crc is None:
            return msg
        p = np.asarray(self.crc.field(np.r_[np.ones(self.ones, np.uint8), msg])).astype(np.uint8)
        return np.r_[msg, p ^ self._mask_bits(self.mask if mask is None else mask)]

    def residue(self, c):
        """CRC field XOR what the message's CRC is, per row of K bits (..., K): the mask a codeword carries (0: none)"""
        c = np.asarray(c, np.uint8)
        flat = c.reshape(-1, self.K)
        const, G = self._checks
        p = ((flat[:, :self.K - self.width].astype(np.int64) @ G) & 1) ^ const
        weight = 1 << np.arange(self.width - 1, -1, -1, dtype=np.int64)
        return ((flat[:, self.K - self.width:] ^ p) @ weight).reshape(c.shape[:-1])

    @functools.cached_property
    def _checks(self):
        """(the CRC field of an all-zero message, what each message bit XORs onto it): a CRC is linear, so many words'
        fields are one product. Both with the `ones` ahead"""
        n, ahead = self.K - self.width, np.ones(self.ones, np.uint8)
        def field(m):
            return np.asarray(self.crc.field(np.r_[ahead, m])).astype(np.int64)
        const = field(np.zeros(n, np.uint8))
        return const, np.array([field(e) ^ const for e in np.eye(n, dtype=np.uint8)]).reshape(n, self.width)

    def encode(self, bits, mask=None):
        msg = np.asarray(bits).astype(np.uint8)
        out = []
        for m in msg[:len(msg)//self.num*self.num].reshape(-1, self.num):
            if self.free: # (the last 16 bits are the mask)
                m, mask = m[:-16], int("".join(map(str, m[-16:])), 2)
            c = self.attach(m, mask)
            u = np.zeros(self.N, np.uint8)
            u[self.info] = c[self.pi]
            if self.pc_n:
                self._parity(u)
            y = encode_u(u)[self.J]
            if self.E >= self.N:
                e = y[np.arange(self.E) % self.N]
            elif self.punctured:
                e = y[self.N - self.E:]
            else:
                e = y[:self.E]
            out.append(e if self.bil is None else e[self.bil])
        return (np.concatenate(out) if out else np.zeros(0, np.uint8)).astype(bool)

    def _parity(self, u):
        """The parity-check positions of u filled in (5.3.1.2): a 5-bit cyclic register of the information bits so far"""
        y = [0]*5
        for n in range(self.N):
            y = y[1:] + y[:1]
            if self.pcmask[n]:
                u[n] = y[0]
            elif u[n]:
                y[0] ^= 1

    def coded_llr(self, llr):
        """(W, E) soft bits to (W, N) soft bits of d, the code's output"""
        llr = np.atleast_2d(np.asarray(llr, float))
        W = len(llr)
        if self.bil is not None:
            e = np.zeros_like(llr)
            e[:, self.bil] = llr
            llr = e
        y = np.zeros((W, self.N))
        if self.E >= self.N:
            np.add.at(y, (slice(None), np.arange(self.E) % self.N), llr)
        elif self.punctured:
            y[:, self.N - self.E:] = llr
        else:
            y[:, :self.E] = llr
            y[:, self.E:] = KNOWN
        d = np.zeros_like(y)
        d[:, self.J] = y
        return d

    def paths(self, x, soft=None):
        """(K bits of every path (W, P, K), deinterleaved, CRC included; metrics (W, P), best first)"""
        llr = as_llr(np.asarray(x), soft)
        llr = llr[:len(llr)//self.E*self.E].reshape(-1, self.E)
        u, pm = scl(self.coded_llr(llr), self.frozen, _effort.scale("list", self.size), self.pcmask if self.pc_n else None)
        cp = u[:, :, self.info]
        c = np.zeros_like(cp)
        c[:, :, self.pi] = cp
        return c, pm

    def _decode(self, bits, soft=None):
        x = np.asarray(bits)
        if len(x) < self.E:
            return np.zeros(0, bool), np.zeros(0, int)
        c, _ = self.paths(x, soft)
        W = len(c)
        if self.crc is None or self.free:
            pick, ok = np.zeros(W, np.int64), np.ones(W, bool)
        else:
            good = self.residue(c) == self.mask
            ok = good.any(axis=1)
            pick = np.where(ok, np.argmax(good, axis=1), 0)
        best = c[np.arange(W), pick]
        llr = as_llr(x[:W*self.E], soft).reshape(W, self.E)
        sent = np.zeros((W, self.E), bool) # (only a word that checks is encoded again to count its errors)
        msg = self.K - self.width
        if self.free:
            rnti = self.residue(best)
            bits = (rnti[:, None] >> np.arange(15, -1, -1)) & 1
            words = np.concatenate((best[:, :msg], bits.astype(np.uint8)), axis=1)
            for w in range(W):
                sent[w] = self.encode(words[w], self.mask)
            return words.reshape(-1).astype(bool), word_errors(llr < 0, sent, ok)
        for w in np.flatnonzero(ok):
            sent[w] = self.encode(best[w, :self.num], self.mask)
        return best[:, :self.num].reshape(-1).astype(bool), word_errors(llr < 0, sent, ok)
