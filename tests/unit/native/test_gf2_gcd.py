"""gf2_pgcd_ends (the kernel behind rpps.math.gf2.pgcd_ends) gives what the Python loop gives"""
import numpy as np
import pytest

from rpps import _accel
from rpps.math import gf2


def _rows(rng, length, g, n=5):
    """Differences of n+1 frames that share the factor g (a CRC generator)"""
    w = g.bit_length() - 1
    rows = []
    for _ in range(n + 1):
        m = int(rng.integers(0, 1 << 62)) << (length - w - 62) if length - w > 62 else int(rng.integers(0, 1 << (length - w)))
        v = m << w | gf2.pmod(m << w, g)
        rows.append([(v >> (length - 1 - i)) & 1 for i in range(length)])
    D = np.array(rows, np.uint8)
    return D[1:] ^ D[0]


@pytest.mark.parametrize("length", [40, 64, 65, 130, 300])
@pytest.mark.parametrize("g", [0x11021, 0x104C11DB7, 0x1021 | 1 << 16 | 1])
def test_kernel_matches_the_loop(rng, length, g):
    D = _rows(rng, length, g)
    got = gf2.pgcd_ends(D, 4, 3)
    nat, _accel.native = _accel.native, None
    try:
        want = gf2.pgcd_ends(D, 4, 3)
    finally:
        _accel.native = nat
    assert got == want
    if length >= 130: # (messages long enough that the quotients share nothing worth the name)
        assert [h for e, h in got if e == length and gf2.pmod(h, g) == 0]


def test_random_rows_share_nothing_deep(rng):
    D = rng.integers(0, 2, (5, 100)).astype(np.uint8)
    nat, _accel.native = _accel.native, None
    try:
        want = gf2.pgcd_ends(D, 4, 3)
    finally:
        _accel.native = nat
    assert gf2.pgcd_ends(D, 4, 3) == want


@pytest.mark.parametrize("zero", [(0,), (2,), (0, 1), (0, 1, 2, 3, 4)])
def test_rows_of_zeros(rng, zero):
    D = _rows(rng, 130, 0x11021)
    D[list(zero)] = 0
    nat, _accel.native = _accel.native, None
    try:
        want = gf2.pgcd_ends(D, 4, 3)
    finally:
        _accel.native = nat
    assert gf2.pgcd_ends(D, 4, 3) == want
