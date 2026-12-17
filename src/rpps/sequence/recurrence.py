"""Binary sequences defined the way standards define them: a linear recurrence or a shift register, optionally XOR'd
with a second one (a Gold sequence), from a seed that is often a load-time parameter

    {"base": "sequence", "type": "recurrence",
     "sequences": [component, ...],     XOR'd together (two for a Gold sequence)
     "skip": 1600,                      outputs dropped before the first one used (LTE's Nc)
     "group": 8}                        outputs sent in reverse within each group of this many: bytes the register
                                        makes least significant bit first, sent most significant first (802.15.4g's PN9)

A component is a recurrence s[t+L] = XOR of s[t+j] over `taps`, output s[t]:
    {"length": 31, "taps": [0, 3], "init": 1, "init_order": "lsb"}
        init: the first L outputs, as an integer (lsb: bit i is s[i]; msb: bit L-1-i is s[i]) or a list of bits
or a register as drawn (Galois form, as Bluetooth draws its whitening LFSR):
    {"register": "galois", "length": 7, "taps": [4], "state": [1, 0, 1, 0, 0, 1, 1]}
        positions 0..L-1; each step outputs position L-1, shifts toward it, feeds the output into position 0
        and XORs it into each tap position
    "read": [positions]: each step outputs these positions instead, in this order (a randomizer that takes a byte from
        stages of the register, most significant bit first, and shifts once a byte: ATSC)

Taps here are positions, from 0. A feedthrough scrambler's "poly" (rpps.code.scram) is the polynomial's exponents instead,
from 1, the way the standards write it (1 + x^14 + x^17 is [14, 17]): two things, two keys.
"""
import json
import threading

import numpy as np

from .. import _strings
from ..math.gf2 import berlekamp_massey, fir, recur
from . import settings

_s = _strings.of(__name__)


def _bits(v, L, order="lsb"):
    if isinstance(v, str):
        v = [int(c) for c in v]
    if isinstance(v, (list, tuple, np.ndarray)):
        b = np.asarray(v, dtype=np.uint8)
        if len(b) != L:
            raise ValueError(_s.seed_bits_for_a_bit_sequence(len_b=len(b), l=L))
        return b
    v = int(v)
    if v >> L:
        raise ValueError(_s.seed_is_wider_than_bits(v=v, l=L))
    b = np.unpackbits(np.frombuffer(v.to_bytes((L + 7)//8, "little"), np.uint8), bitorder="little")[:L] # (a seed of any width)
    return b if order == "lsb" else b[::-1].copy()

def _galois_outputs(L, taps, state, n, read=None):
    s = list(int(b) for b in state)
    out = []
    while len(out) < n:
        o = s[L - 1]
        out += [o] if read is None else [s[p] for p in read]
        s = [o] + s[:L - 1]
        for t in taps:
            s[t] ^= o
    return np.array(out, dtype=np.uint8)

class _Component:
    """One binary sequence, extended on demand"""
    def __init__(self, obj):
        L = int(obj["length"])
        taps = [int(t) for t in obj["taps"]]
        if obj.get("register") == "galois":
            read = obj.get("read")
            if read is not None and (not read or min(read) < 0 or max(read) >= L):
                raise ValueError(_s.read_positions_in_0_not(l=L - 1, read=read))
            span = L*(1 if read is None else len(read)) # The recurrence of the outputs interleaved is this long at most
            first = _galois_outputs(L, taps, _bits(obj["state"], L, "msb"), 2*span, read)[:2*span]
            C2, L2 = berlekamp_massey(first)
            rtaps = [L2 - j for j in range(1, L2 + 1) if C2 >> j & 1] # s[t+L] = XOR s[t+L-j]
            self.L, self.taps, self.s = L2, rtaps, first[:max(L2, 1)].copy()
        elif obj.get("register") not in (None, "recurrence"):
            raise ValueError(_s.register_galois_or_recurrence(obj_register=obj['register']))
        else:
            if not taps or max(taps) >= L or min(taps) < 0:
                raise ValueError(_s.recurrence_taps_must_lie_in(taps=taps, l=L - 1))
            self.L, self.taps, self.s = L, taps, _bits(obj["init"], L, obj.get("init_order", "lsb"))
        self._lock = threading.Lock()

    def __copy__(self):
        return self # Shared by every sequence of its definition (`_component`): a copied operator shares it too

    def __deepcopy__(self, memo):
        return self

    def first(self, n):
        """s[0 .. n-1] (one component is shared by every sequence with its definition, and by their threads). Extended
        with no loop over the bits: from the last L, a recursion over GF(2) (rpps.math.gf2.recur)"""
        if len(self.s) < n:
            with self._lock:
                if len(self.s) < n: # (another thread may have extended it while this one waited)
                    L, m0 = self.L, len(self.s)
                    delays = [L - t for t in self.taps]
                    u = np.zeros(n - m0 + L, dtype=np.uint8)
                    u[:L] = fir(self.s[m0 - L:], delays) # (the last L bits, as what a recursion from zeros needs)
                    self.s = np.concatenate((self.s, recur(u, delays)[L:]))
        return self.s[:n]

_COMPONENTS = {}
_COMPONENTS_LOCK = threading.Lock()

def _component(obj):
    """The component of this definition: made once per process and shared, since its bits are the same wherever they are used
    (a parallel region's workers each build the operators, and would each generate a long sequence again)"""
    key = json.dumps(obj, sort_keys=True, default=str)
    with _COMPONENTS_LOCK:
        c = _COMPONENTS.get(key)
        if c is None:
            c = _COMPONENTS[key] = _Component(obj)
            while len(_COMPONENTS) > settings.recurrence.MAX_COMPONENTS:
                _COMPONENTS.pop(next(iter(_COMPONENTS)))
    return c

class Recurrence:
    """A binary sequence: its components XOR'd, `skip` outputs dropped first. `bits(n, start)` are its bits from position
    `start` (0 = the first after `skip`); the sequence runs on as far as it is asked"""
    def __init__(self, name, components, skip=0, group=0):
        self.name = name
        self.group = int(group)
        if self.group < 0:
            raise ValueError(_s.a_group_is_0_or_more(name=name))
        self.specs = [dict(c) for c in components]
        self.components = [_component(c) for c in self.specs]
        self.advance = [int(c.get("advance", 0)) for c in self.specs] # outputs each component starts after (a Gold code's n)
        if min(self.advance, default=0) < 0:
            raise ValueError(_s.a_component_s_advance_is(name=name))
        if not self.components:
            raise ValueError(_s.a_sequence_needs_at_least_one(name=name))
        self.skip = int(skip)

    def seeded(self, seed, component=0):
        """This sequence with one component started from `seed`: its "init" (a Galois register's "state") replaced, an
        integer in the component's bit order or a list of bits. ValueError for one wider than the register"""
        specs = list(self.specs)
        obj = dict(specs[component])
        key = "state" if obj.get("register") == "galois" else "init"
        obj[key] = [int(b) for b in seed] if np.ndim(seed) else int(seed)
        if not np.ndim(seed) and int(seed) < 0:
            raise ValueError(_s.a_seed_is_not_negative(name=self.name))
        specs[component] = obj
        return Recurrence(self.name, specs, self.skip, self.group)

    def starting_with(self, bits):
        """This recursion from the outputs `bits` on (the first `register` of them set it: what a receiver reads where it
        knows what was scrambled). ValueError for a sequence of several components, or too few bits"""
        if len(self.components) != 1:
            raise ValueError(_s.outputs_set_one_component_s_register(name=self.name, len_components=len(self.components)))
        c = self.components[0]
        if len(bits) < c.L:
            raise ValueError(_s.bits_for_a_register_of(name=self.name, len_bits=len(bits), c_l=c.L))
        spec = {"length": int(c.L), "taps": [int(t) for t in c.taps], "init": [int(b) for b in bits[:c.L]]}
        return Recurrence(self.name, [spec], 0, self.group)

    @property
    def register(self):
        """Bits of the longest component's register"""
        return max(c.L for c in self.components)

    def bits(self, n, start=0):
        """n bits from position `start`, as 0/1"""
        g = self.group
        if g > 1: # (whole groups of the sequence, turned round, then the span asked)
            lo = start//g*g
            hi = -(-(start + n)//g)*g
            whole = self._outputs(hi - lo, lo)
            return whole.reshape(-1, g)[:, ::-1].reshape(-1)[start - lo:start - lo + n]
        return self._outputs(n, start)

    def _outputs(self, n, start):
        out = np.zeros(start + n, dtype=np.uint8)
        for c, a in zip(self.components, self.advance):
            out ^= c.first(a + self.skip + start + n)[a + self.skip:]
        return out[start:]

    def __repr__(self):
        return f"<Recurrence {self.name}: {len(self.components)} component(s), skip {self.skip}>"

    @staticmethod
    def load(name, obj):
        return Recurrence(name, obj["sequences"], obj.get("skip", 0), obj.get("group", 0))
