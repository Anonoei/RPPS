"""replica.search skips a degree whose latest start's equations contradict: the same answer as trying every start"""
import numpy as np
import pytest

from rpps.analysis.framing import replica


def brute(a, b, offsets, max_degree, min_checks, feedback):
    for degree in range(1 if feedback else 0, max_degree + 1):
        for start in offsets:
            unknowns = 2*degree + 1 if feedback else degree + 1
            if len(a) - start - degree - unknowns < min_checks:
                break
            got = replica._solve(a, b, start, degree, feedback)
            if got is not None and got[0] != 0 and (got[0] | got[1]) >> degree & 1:
                return got[0], got[1], degree, start, len(a) - start - degree
    return None


def related(rng, n, taps, lead):
    a = rng.integers(0, 2, n).astype(np.uint8)
    b = a.copy()
    for k, t in enumerate(taps):
        if t:
            b[k:] ^= a[:n - k] if k else 0
    b[:lead] = rng.integers(0, 2, lead) # (the first bits before the relation holds: a later start finds it)
    return a, b


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("feedback", [False, True])
def test_the_search_gives_what_trying_every_start_gives(seed, feedback):
    rng = np.random.default_rng(seed)
    n = 120
    if seed % 2:
        a, b = related(rng, n, [1, 1, 0, 1], int(rng.integers(0, 20)))
    else:
        a, b = rng.integers(0, 2, n).astype(np.uint8), rng.integers(0, 2, n).astype(np.uint8)
    offs = list(range(n))
    assert replica._search_one(a, b, offs, 4, 16, feedback) == brute(a, b, offs, 4, 16, feedback)
    shuffled = list(rng.permutation(n))
    assert replica._search_one(a, b, shuffled, 4, 16, feedback) == brute(a, b, shuffled, 4, 16, feedback)
