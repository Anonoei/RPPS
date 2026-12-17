"""Annihilators of a convolutional code (also called syndrome checks, parity checks of the punctured code, or
"destructive polynomials"): sets of its sent bits that XOR to zero whatever was sent

Over M puncture periods the sent bits are a linear map of the input bits (those of the periods and the K-1 before them).
With more sent bits than inputs the map has a left null space, and each vector of it is a check that holds at every
period. At rate 1/2 it is g_b * c_a = g_a * c_b: the stream through both generators, interleaved, is zero every other bit.
A stream of the code at the right alignment fails a check of weight w with probability (1 - (1 - 2p)^w)/2 at bit error
rate p; any other stream fails it half the time. Counting failures is XORs: no trellis, so every code, pattern and
alignment can be looked at, and only what shows goes to the Viterbi decoder."""
import functools
import itertools

import numpy as np

from ....math import gf2
from ... import settings


class Checks:
    """taps: tuple of index arrays into a window (sent bits from a period's first); parity: what each check XORs to (the
    code's inverted outputs); period: sent bits in a puncture period; span: sent bits a window holds"""
    __slots__ = ("taps", "parity", "period", "span")
    def __init__(self, taps, parity, period, span):
        self.taps, self.parity, self.period, self.span = taps, parity, period, span

def annihilators(generator, puncture=None, invert=None):
    """The Checks of a rate 1/n feed-forward code. generator: (n, K) rows of taps, tap k on input t-k; puncture: (n, P)
    1 = sent; invert: n flags, outputs sent inverted. None when no window has a check (one output kept a step)"""
    g = np.asarray(generator, dtype=np.uint8)
    n = len(g)
    pat = np.ones((n, 1), np.uint8) if puncture is None else np.asarray(puncture, dtype=np.uint8)
    inv = np.zeros(n, np.uint8) if invert is None else np.asarray(invert, dtype=np.uint8)
    s = settings.checks
    return _annihilators(g.tobytes(), g.shape, pat.tobytes(), pat.shape, inv.tobytes(), s.KEEP, s.PERIODS, s.BASIS)

@functools.lru_cache(maxsize=None)
def _subsets(n):
    """(2^n - 1, n) uint8: every non-empty subset of n vectors"""
    out = np.array(list(itertools.product((0, 1), repeat=n))[1:], np.uint8)
    out.flags.writeable = False
    return out

@functools.lru_cache(maxsize=4096)
def _annihilators(gb, gshape, pb, pshape, ib, keep, periods, combined):
    g = np.frombuffer(gb, np.uint8).reshape(gshape)
    pat = np.frombuffer(pb, np.uint8).reshape(pshape)
    inv = np.frombuffer(ib, np.uint8)
    n, K = g.shape
    P, m = pat.shape[1], int(pat.sum())
    if m <= P:
        return None
    first = (K - 1)//(m - P) + 1 # The first M with more sent bits (M m) than inputs (M P + K - 1)
    found = {} # check -> its weight, over the longest window tried
    span = 0
    for M in range(first, first + periods):
        t, j = np.nonzero(pat[:, np.arange(M*P) % P].T) # The sent bits, in the order sent: time first
        A = np.zeros((len(t), M*P + K - 1), np.uint8)
        A[np.arange(len(t))[:, None], t[:, None] + np.arange(K)] = g[j, ::-1] # input t-k at column t - k + K - 1
        basis = gf2.nullspace(A.T)
        if not len(basis):
            continue
        basis = basis[np.argsort(basis.sum(axis=1), kind="stable")]
        few = basis[:combined]
        H = np.concatenate((gf2.matmul(_subsets(len(few)), few), basis[combined:]))
        weight = H.sum(axis=1, dtype=np.int64)
        H, weight = H[weight > 0], weight[weight > 0]
        # Only the `keep` lightest are used. A check is here at most M times (once a period it can start in), so the weight
        # of row keep*M, lightest first, is one that `keep` different checks reach: nothing heavier can be among them
        if len(H) > keep*M:
            light = weight <= np.partition(weight, keep*M - 1)[keep*M - 1]
            H, weight = H[light], weight[light]
        row, col = np.nonzero(H)
        ends = np.cumsum(weight)
        firsts = col[ends - weight]
        col = (col - np.repeat(firsts//m*m, weight)).tolist() # From the first period it touches: the same check a period later is the same check
        for lo, hi in zip((ends - weight).tolist(), ends.tolist()):
            found.setdefault(tuple(col[lo:hi]), hi - lo)
        span = max(span, M*m)
    if not found:
        return None
    best = sorted(found, key=lambda h: (found[h], h[-1], h))[:keep]
    outputs = [j for t in range(P) for j in range(n) if pat[j, t]] # The output each sent bit of a period is
    parity = tuple(int(sum(int(inv[outputs[a % m]]) for a in h) & 1) for h in best)
    return Checks(tuple(np.array(h) for h in best), parity, m, span)

def soft_z(s, logmag):
    """z of parity relations s (P, N) weighted by their reliability exp(logmag) (P, N): sum x / sqrt(sum x^2), x the
    relation's sign times the product of tanh(|L|/2) over its bits. Under no code each x is as likely + as -, so z is
    about standard normal whatever the LLRs' scale (a miscalibrated scale costs power, never false alarms)"""
    x = (1.0 - 2.0*s)*np.exp(logmag)
    return x.sum(axis=1)/np.sqrt(np.maximum((x*x).sum(axis=1), 1e-300))

def screen(bits, checks, rel=None):
    """z of the checks holding, per alignment: bits (W, L) hard bits of W streams -> (W, period), the alignment being
    the sent bit a puncture period starts on. About standard normal on what is not the code. rel: (W, L) log tanh(|L|/2)
    of the same bits: each check weighted by its bits' reliability"""
    b = np.asarray(bits, dtype=np.uint8)
    m = checks.period
    W, L = b.shape
    reach = max(int(t[-1]) for t in checks.taps) + 1
    N = (L - reach + 1)//m # Windows each alignment gets: the same number
    if N < 1:
        return np.zeros((W, m))
    T = N*m
    ones = np.ones(N, np.float32 if rel is None else np.float64)
    per = lambda a: ones @ a.reshape(W, N, m) # Summed over the windows, per alignment (a plain sum of this shape is 50x slower)
    fired = np.zeros((W, T), np.uint8) if rel is None else np.zeros((W, T)) # Checks failed, or their signed weights
    power = None if rel is None else np.zeros((W, T))
    for taps, parity in zip(checks.taps, checks.parity):
        v = b[:, taps[0]:taps[0] + T].copy()
        for t in taps[1:]:
            v ^= b[:, t:t + T]
        v ^= parity
        if rel is None:
            fired += v
        else:
            w = np.exp(sum(rel[:, t:t + T] for t in taps))
            fired += (1.0 - 2.0*v)*w
            power += w*w
    n = len(checks.taps)*N
    if rel is None:
        return (n - 2.0*per(fired.astype(np.float32)))/np.sqrt(n)
    return per(fired)/np.sqrt(np.maximum(per(power), 1e-300))
