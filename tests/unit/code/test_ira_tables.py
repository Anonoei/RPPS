"""IRA tables (DVB-S2 style): checks, encoder and dense H equal the loops they replaced"""
import numpy as np
import pytest

from rpps.code.types.ira import ira_checks, ira_encode
from rpps.code import serial


def table_of(rng, rows, m, deg):
    return [rng.integers(0, m, int(rng.integers(deg - 1, deg + 2))).tolist() for _ in range(rows)]


def checks_loop(n, k, table, group):
    m = n - k
    q = m // group
    j = np.arange(group, dtype=np.int64)
    pairs = [(i, int(x)) for i, row in enumerate(table) for x in row]
    i_of = np.array([i for i, _ in pairs], dtype=np.int64)[:, None]
    x_of = np.array([x for _, x in pairs], dtype=np.int64)[:, None]
    c = np.arange(m, dtype=np.int64)
    check = np.concatenate((((x_of + j*q) % m).ravel(), c, c[1:]))
    bit = np.concatenate(((i_of*group + j).ravel(), k + c, k + c[1:] - 1))
    flat = bit[np.argsort(check, kind="stable")]
    ends = np.cumsum(np.bincount(check, minlength=m)).tolist()
    return [flat[a:b] for a, b in zip([0] + ends[:-1], ends)]


def encode_loop(bits, n, k, table, group):
    m = n - k
    q = m // group
    u = np.asarray(bits, dtype=np.uint8).reshape(-1, k)
    p = np.zeros((len(u), m), dtype=np.uint8)
    for i, row in enumerate(table):
        for x in row:
            p[:, (np.asarray(x) + np.arange(group)*q) % m] ^= u[:, i*group:(i+1)*group]
    p = np.bitwise_xor.accumulate(p, axis=1)
    return np.concatenate((u, p), axis=1).reshape(-1).astype(bool)


@pytest.mark.parametrize("group,rows,parity_groups", [(8, 5, 4), (12, 3, 3), (6, 7, 6)])
def test_checks_and_encode_match_the_loops(rng, group, rows, parity_groups):
    k, m = rows*group, parity_groups*group
    n = k + m
    table = table_of(rng, rows, m, 4)
    got, want = ira_checks(n, k, table, group), checks_loop(n, k, table, group)
    assert len(got) == len(want) and all(np.array_equal(a, b) for a, b in zip(got, want))
    for words in (0, 1, 4):
        u = rng.integers(0, 2, words*k).astype(bool)
        assert np.array_equal(ira_encode(u, n, k, table, group), encode_loop(u, n, k, table, group))


def test_a_parity_bit_no_row_reaches_still_encodes(rng):
    table = [[0, 1], [2, 3]] # parity addresses 0..3 plus the accumulator; the rest of m is untouched by the table
    u = rng.integers(0, 2, 2*6).astype(bool)
    assert np.array_equal(ira_encode(u, 12 + 24, 12, table, 6), encode_loop(u, 12 + 24, 12, table, 6))


def test_dense_h_has_a_one_for_every_check_edge(rng):
    n = 30
    checks = [np.sort(rng.choice(n, int(rng.integers(2, 6)), replace=False)) for _ in range(12)]
    H = serial.init("l", {"base": "block", "type": "ldpc", "n": n, "checks": [c.tolist() for c in checks], "k": 18, "systematic": "head"}).encoder.dense()
    want = np.zeros((12, n), dtype=bool)
    for i, c in enumerate(checks):
        want[i, c] = True
    assert np.array_equal(H, want)
