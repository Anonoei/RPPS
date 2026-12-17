"""Boolean masks along one axis"""
import numpy as np


def runs(mask):
    """(starts, stops) of the True runs of a 1-D mask, stops exclusive: two int arrays of the same length"""
    m = np.asarray(mask)
    d = np.diff(np.concatenate(([0], m.view(np.int8) if m.dtype == bool else (m != 0).astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)

def runs_2d(mask):
    """(rows, starts, stops) of the True runs along each row of a 2-D mask, sorted by row then start, stops exclusive"""
    r, c = mask.shape
    pad = np.zeros((r, c + 2), np.int8)
    pad[:, 1:-1] = mask
    d = np.diff(pad, axis=1)
    rows, starts = np.nonzero(d == 1)
    _, stops = np.nonzero(d == -1)
    return rows, starts, stops

def held_runs(grow, seed):
    """(starts, stops) of the True runs of `grow` that hold a True of `seed` (a mask inside `grow`): hysteresis, a low
    threshold's runs kept where they reach the high one"""
    s, e = runs(grow)
    c = np.concatenate(([0], np.cumsum(seed)))
    keep = c[e] > c[s]
    return s[keep], e[keep]

def clusters(values, gap):
    """Labels 0.. (one a value, in the values' order) of `values` clustered where consecutive sorted ones are no more
    than `gap` apart, and the clusters' number"""
    v = np.asarray(values, float)
    o = np.argsort(v, kind="stable")
    step = np.zeros(len(v), int)
    step[1:] = np.diff(v[o]) > gap
    lab = np.empty(len(v), int)
    lab[o] = np.cumsum(step)
    return lab, (int(lab.max()) + 1 if len(v) else 0)
