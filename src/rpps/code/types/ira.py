import itertools

import numpy as np

def ira_checks(n, k, table, group=360, m1=None):
    """Parity checks of a DVB-S2 style irregular repeat-accumulate LDPC code from its address table

    table: one row of parity addresses per group of `group` information bits. Information bit j of group i adds to
    parity bits (x + (j mod group) * q) mod (n-k) for every address x in the row, q = (n-k)/group, and the parity
    bits are accumulated (p[m] ^= p[m-1]). Returns [positions] per check, information bits first.

    m1: the parity has two parts (ATSC 3.0's type A): the first m1 bits a dual diagonal (accumulated), their groups taken
    in turn as information by further rows of the table that reach the other n - k - m1 bits, which are an identity
    (each its check's one parity bit). An address x below m1 steps by m1/group, one at or above it by (n - k - m1)/group,
    inside its own part. Each part's bits are sent interleaved: bit i of the first by group*(i mod q1) + i div q1.
    """
    if m1 is not None:
        return _checks_two_part(n, k, table, group, int(m1))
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

def _checks_two_part(n, k, table, group, m1):
    m = n - k
    m2 = m - m1
    q1, q2 = m1//group, m2//group
    if q1*group != m1 or q2*group != m2:
        raise ValueError(f"ira: the two parity parts of {m1} and {m2} bits are not multiples of the group size {group}")
    if (k + m1)//group != len(table) or k % group:
        raise ValueError(f"ira: {len(table)} table rows of {group} bits do not cover k={k} and the first {m1} parity bits")
    x = np.fromiter(itertools.chain.from_iterable(table), dtype=np.int64)
    row = np.repeat(np.arange(len(table), dtype=np.int64), [len(r) for r in table])
    if x.max() >= m:
        raise ValueError(f"ira: an address {int(x.max())} past the {m} parity bits")
    j = np.arange(group, dtype=np.int64)
    X = x[:, None]
    check = np.where(X < m1, (X + j*q1) % max(m1, 1), m1 + (X - m1 + j*q2) % m2).ravel()
    # (a row below k/group is information bits; a later one the first parity part's bits, which are sent after the message)
    bit = (row[:, None]*group + j).ravel()
    a = np.arange(m1, dtype=np.int64)
    first = k + group*(a % q1) + a//q1 # the sent place of the first part's bit a
    b = np.arange(m2, dtype=np.int64)
    second = k + m1 + group*(b % q2) + b//q2
    own = np.concatenate((first, second))
    stair = first[:-1] # a < m1 also holds the bit before it
    all_check = np.concatenate((check, np.arange(m, dtype=np.int64), np.arange(1, m1, dtype=np.int64)))
    all_bit = np.concatenate((bit, own, stair))
    flat = all_bit[np.argsort(all_check, kind="stable")]
    ends = np.cumsum(np.bincount(all_check, minlength=m)).tolist()
    return [flat[s:e] for s, e in zip([0] + ends[:-1], ends)]
