import itertools

import numpy as np

def ira_checks(n, k, table, group=360):
    """Parity checks of a DVB-S2 style irregular repeat-accumulate LDPC code from its address table

    table: one row of parity addresses per group of `group` information bits. Information bit j of group i adds to
    parity bits (x + (j mod group) * q) mod (n-k) for every address x in the row, q = (n-k)/group, and the parity
    bits are accumulated (p[m] ^= p[m-1]). Returns [positions] per check, information bits first.
    """
    m = n - k
    q = m // group
    if q*group != m:
        raise ValueError(f"n-k={m} is not a multiple of the group size {group}")
    if len(table) * group != k:
        raise ValueError(f"{len(table)} table rows of {group} bits do not cover k={k}")
    # Every (check, bit) edge in the order the table gives them, then each check's own parity bit and the one before it
    # (the accumulator); a stable sort by check keeps that order within each check
    edge_check, edge_bit = _edges(table, group, m, q)
    c = np.arange(m, dtype=np.int64)
    check = np.concatenate((edge_check, c, c[1:]))
    bit = np.concatenate((edge_bit, k + c, k + c[1:] - 1))
    flat = bit[np.argsort(check, kind="stable")]
    ends = np.cumsum(np.bincount(check, minlength=m)).tolist()
    return [flat[a:b] for a, b in zip([0] + ends[:-1], ends)] # (np.split takes many times longer over this many)

def _edges(table, group, m, q):
    """(check, information bit) of every edge the address table gives, in table order: each address x of row i joins the
    parity bit (x + j q) mod m to information bit i group + j, for j in a group"""
    x = np.fromiter(itertools.chain.from_iterable(table), dtype=np.int64)
    i = np.repeat(np.arange(len(table), dtype=np.int64), [len(row) for row in table])
    j = np.arange(group, dtype=np.int64)
    return ((x[:, None] + j*q) % m).ravel(), (i[:, None]*group + j).ravel()

def ira_encode(bits, n, k, table, group=360):
    """Systematic encoder for the same construction: [information | parity]"""
    m = n - k
    q = m // group
    u = np.asarray(bits, dtype=np.uint8).reshape(-1, k)
    out = np.zeros((len(u), n), dtype=np.uint8)
    out[:, :k] = u
    check, bit = _edges(table, group, m, q)
    order = np.argsort(check, kind="stable")
    count = np.bincount(check, minlength=m)
    hit = count > 0 # A parity bit no address reaches has nothing to add before the accumulator
    p = np.zeros((len(u), m), dtype=np.uint8)
    if hit.any():
        p[:, hit] = np.bitwise_xor.reduceat(u[:, bit[order]], (np.cumsum(count) - count)[hit], axis=1)
    p = np.bitwise_xor.accumulate(p, axis=1)
    out[:, k:] = p
    return out.reshape(-1).astype(bool)
