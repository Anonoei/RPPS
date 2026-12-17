"""Random trellises and brute-force forward-backward, for the tests of rpps.code.types.siso"""
import itertools

import numpy as np

from rpps.code.types import Trellis


def random_trellis(rng, S, M, P=1, C=None, regular=True):
    """A random trellis with C labels; regular: M branches into every state"""
    nxt = np.empty((P, S, M), dtype=np.int64)
    for p in range(P):
        nxt[p] = (rng.permutation(np.repeat(np.arange(S), M)) if regular else rng.integers(0, S, S*M)).reshape(S, M)
    C = C or int(rng.integers(2, S*M + 1))
    bits = ((np.arange(C)[:, None] >> np.arange(int(np.ceil(np.log2(C))) - 1, -1, -1)) & 1)
    return Trellis(nxt, rng.integers(0, C, (P, S, M)), bits)

def enumerate_paths(tr, gamma, prior, start, end, maxlog):
    """One word's posteriors by listing every path. gamma (T, C), prior (T, M), start / end (S,) log metrics.
    Returns (inputs (T, M), labels (T, C), forward metrics after the last step, backward before the first), each step's
    largest 0"""
    T = len(gamma)
    comb = np.maximum if maxlog else np.logaddexp
    inputs, labels = np.full((T, tr.M), -np.inf), np.full((T, tr.C), -np.inf)
    alpha, beta = np.full(tr.S, -np.inf), np.full(tr.S, -np.inf)
    for s0 in range(tr.S):
        for u in itertools.product(range(tr.M), repeat=T):
            s, metric, lab = s0, 0.0, []
            for t in range(T):
                p = t % tr.P
                c = tr.label[p, s, u[t]]
                metric += gamma[t, c] + prior[t, u[t]]
                lab.append(c)
                s = tr.next[p, s, u[t]]
            total = start[s0] + metric + end[s]
            for t in range(T):
                inputs[t, u[t]] = comb(inputs[t, u[t]], total)
                labels[t, lab[t]] = comb(labels[t, lab[t]], total)
            alpha[s] = comb(alpha[s], start[s0] + metric)
            beta[s0] = comb(beta[s0], metric + end[s])
    norm = lambda a: a - a.max(axis=-1, keepdims=True)
    return norm(inputs), norm(labels), norm(alpha), norm(beta)
