"""One frame sent again in another form: the filter that turns one burst's bits into another's

    fit = rp.analysis.framing.replica.search(first, second)     # two bursts' bits as sent (bool), the same length
    print(fit)     # "replica: each bit the sum of this and the 2 before it (generator 0b111) from bit 12; 188 bits agree, chance 1e-57"
    fit.apply(first)      # the second's bits from the first's

Some systems send a message more than once and change each copy so that the copies differ on air: a copy through a short
filter over GF(2) (Sigfox's two replicas: each bit the sum of itself and a few before it, started fresh after the frame
type), a copy inverted, or one sent as it was. The relation is linear over GF(2): b[n] = g_0 a[n] + g_1 a[n-1] + ... +
g_D a[n-D] from a start bit `offset` (the bits before it differ: a frame type, a header that tells the copy). For a
start, every bit from offset + D on is one equation in the D + 1 unknown taps; the system is solved by elimination, and
holds or not. A copy may also be the original through a ratio of two such filters (a recursive one: b[n] also holds the
copy's own earlier bits, `feedback`): a copy of a copy through two different filters is that. Tried after the plain ones. The start is the first one at which it does (the relation holds from there on: later starts hold too), and
the generator the simplest (lowest degree) that fits (a start a bit or two before the true one fits too, by chance, one
time in two for each: the earliest is reported, so a little early at times). A start that leaves fewer than `min_checks` equations over the
unknowns proves nothing and is not offered; the chance of the fit is 2^-(equations - taps). g = 1 is the copy as sent
(`generator` 0b1), g = 0b1 with every bit flipped is not a filter and is not looked for (invert first).

Limits: bursts must be decoded without errors (a bit error in a long filter's reach breaks the equations after it; a few
bad bits show as no fit, not a wrong one: the test is exact); the start-up (the first D bits after `offset`, where the
filter has no history) is not used, so the first D bits of a copy are not checked. Both directions are tried: a copy
that is the filter's output of the first (`direction` 1), or the first the output of the copy's (-1)."""
import numpy as np

from ..._sentinel import SENTINEL
from .. import settings
from ... import _work
from ...math import gf2
from ..result import Hypothesis

class ReplicaFit:
    """What `search` found: the taps, where the relation starts, and how sure"""
    __slots__ = ("generator", "degree", "offset", "checks", "direction", "length", "feedback")

    def __init__(self, generator, degree, offset, checks, direction, length, feedback=0):
        self.generator, self.degree, self.offset, self.checks, self.direction, self.length, self.feedback = \
            generator, degree, offset, checks, direction, length, feedback

    @property
    def taps(self):
        """The tap bits, g_0 (the bit itself) first"""
        return [(self.generator >> k) & 1 for k in range(self.degree + 1)]

    @property
    def log10_chance(self):
        """log10 of the chance a relation this simple holds over this many equations by luck: 2^-(checks - taps)"""
        return -(self.checks - (self.degree + 1) - bin(self.feedback).count("1"))*np.log10(2)

    def apply(self, bits, head=None):
        """The copy's bits from the original's, from bit offset + degree (where the equations hold); before it the bits are
        `head`'s (the copy's own, which a recursive filter needs) or the original's"""
        a = np.asarray(bits, np.uint8)
        out = a.copy() if head is None else np.asarray(head, np.uint8).copy()
        for n in range(self.offset + self.degree, len(a)):
            v = 0
            for k in range(self.degree + 1):
                if (self.generator >> k) & 1:
                    v ^= int(a[n - k])
            for k in range(1, self.degree + 1):
                if (self.feedback >> k) & 1:
                    v ^= int(out[n - k])
            out[n] = v
        return out.astype(bool)

    def hypothesis(self):
        """As a Hypothesis, for the searches that rank them (z: its chance in standard deviations)"""
        from math import sqrt
        from ...math.prob import log_binom_half_cdf
        z = sqrt(2*max(-self.log10_chance*np.log(10), 0.0))
        return Hypothesis("replica", f"0b{self.generator:b}", z, {"offset": self.offset, "degree": self.degree,
                                                                  "checks": self.checks, "direction": self.direction})

    def __repr__(self):
        d = "" if self.direction == 1 else " (the first from the second)"
        what = f"through the ratio of generator 0b{self.generator:b} to feedback 0b{self.feedback | 1:b}" if self.feedback else \
            "the copy as sent" if self.generator == 1 else \
            f"each bit the sum of this and the {self.degree} before it" if self.generator == (1 << (self.degree + 1)) - 1 else \
            f"each bit the sum of the bits at offsets {[k for k, t in enumerate(self.taps) if t]} back"
        return (f"replica{d}: {what} (generator 0b{self.generator:b}) from bit {self.offset}; {self.checks} bits agree, "
                f"chance 1e{self.log10_chance:.0f}")

def _system(a, b, start, degree, feedback):
    """(R, pivots, cols) of the equations b[n] = sum g_k a[n-k] (+ sum h_k b[n-k]) for every n from start + degree, reduced;
    None with no equation"""
    _work.count("replica_solves")
    n = np.arange(start + degree, len(a))
    if len(n) == 0:
        return None
    cols = degree + 1 + (degree if feedback else 0)
    M = np.zeros((len(n), cols + 1), np.uint8)
    for k in range(degree + 1):
        M[:, k] = a[n - k]
    if feedback:
        for k in range(1, degree + 1):
            M[:, degree + k] = b[n - k]
    M[:, cols] = b[n]
    R, pivots = gf2.rref(M)
    return R, pivots, cols

def _solve(a, b, start, degree, feedback=False):
    """The taps g (bit k: the coefficient of a[n-k]) and, with `feedback`, h (bit k: of b[n-k], k >= 1) with
    b[n] = sum g_k a[n-k] + sum h_k b[n-k] for every n from start + degree, as (g, h), or None"""
    system = _system(a, b, start, degree, feedback)
    if system is None:
        return None
    R, pivots, cols = system
    if cols in pivots or len(pivots) < cols:
        return None # The equations contradict, or too few of them (a start near the end, or a silent input)
    g = h = 0
    for p, r in zip(pivots, R):
        if r[cols]:
            if p <= degree:
                g |= 1 << int(p)
            else:
                h |= 1 << (int(p) - degree)
    return g, h

def _search_one(a, b, offsets, max_degree, min_checks, feedback):
    for degree in range(1 if feedback else 0, max_degree + 1):
        unknowns = 2*degree + 1 if feedback else degree + 1
        starts = []
        for start in offsets:
            if len(a) - start - degree - unknowns < min_checks:
                break
            starts.append(start)
        # The equations of a later start are some of an earlier one's: where the latest start's contradict, so do all
        # (one solve for the degree, not one a start)
        if starts and (system := _system(a, b, max(starts), degree, feedback)) is not None and system[2] in system[1]:
            continue
        for start in starts:
            got = _solve(a, b, start, degree, feedback)
            if got is not None and got[0] != 0 and (got[0] | got[1]) >> degree & 1:
                return got[0], got[1], degree, start, len(a) - start - degree
    return None

def search(first, second, max_degree=SENTINEL, min_checks=SENTINEL, offsets=None):
    """The relation between two bursts' bits (same length, as sent) as a ReplicaFit, or None.

    max_degree: the longest filter tried (taps beyond the bit itself); min_checks: the equations left over the
    unknowns a start must keep (the false-alarm floor: 2^-min_checks per start); offsets: the starts tried (default every
    bit up to where fewer than min_checks equations would remain). The simplest filter first, then the earliest start"""
    if max_degree is SENTINEL:
        max_degree = settings.replica.MAX_DEGREE
    if min_checks is SENTINEL:
        min_checks = settings.replica.MIN_CHECKS
    a, b = (np.asarray(x, np.uint8).reshape(-1) for x in (first, second))
    if len(a) != len(b):
        raise ValueError(f"the two bursts are {len(a)} and {len(b)} bits: a replica of a frame is as long as it")
    if not a.any() or not b.any():
        return None
    offs = list(range(len(a))) if offsets is None else list(offsets)
    for feedback in (False, True): # the plain filters in either direction first
        for direction, (x, y) in ((1, (a, b)), (-1, (b, a))):
            got = _search_one(x, y, offs, max_degree, min_checks, feedback)
            if got:
                g, h, degree, start, checks = got
                return ReplicaFit(g, degree, start, checks, direction, len(a), h)
    return None
