"""UMTS turbo code (TS 25.212 4.2.3.2): its interleaver for every size against the standard's steps done on the matrix, and its
encoder against the register diagram, in the order the standard sends the bits"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

import rpps as rp
from rpps.code.types.permutation import permutation

PRIMES = {7: 3, 11: 2, 13: 2, 17: 3, 19: 2, 23: 5, 29: 2, 31: 3, 37: 2, 41: 6, 43: 3, 47: 5, 53: 2, 59: 2, 61: 2, 67: 2, 71: 7,
          73: 5, 79: 3, 83: 2, 89: 3, 97: 5, 101: 2, 103: 5, 107: 2, 109: 6, 113: 3, 127: 3, 131: 2, 137: 3, 139: 2, 149: 2,
          151: 6, 157: 5, 163: 2, 167: 5, 173: 2, 179: 2, 181: 2, 191: 19, 193: 5, 197: 2, 199: 3, 211: 2, 223: 3, 227: 2,
          229: 6, 233: 3, 239: 7, 241: 7, 251: 6, 257: 3}

def standard_interleaver(K):
    """4.2.3.2.3 step by step on the R x C matrix of bit numbers 1..R*C (0 for padding), read by columns"""
    R = 5 if K <= 159 else 10 if 160 <= K <= 200 or 481 <= K <= 530 else 20
    if 481 <= K <= 530:
        p, C = 53, 53
    else:
        p = min(q for q in PRIMES if K <= R*(q + 1))
        C = p - 1 if K <= R*(p - 1) else p if K <= R*p else p + 1
    v = PRIMES[p]
    y = np.arange(1, R*C + 1).reshape(R, C)
    s = [1]
    for j in range(1, p - 1):
        s.append((v*s[j - 1]) % p)
    q = [1]
    while len(q) < R:
        c = q[-1] + 1
        while not (c > 6 and math.gcd(c, p - 1) == 1 and all(c % d for d in range(2, c))):
            c += 1
        q.append(c)
    if K <= 159:
        T = [4, 3, 2, 1, 0]
    elif 160 <= K <= 200 or 481 <= K <= 530:
        T = list(range(9, -1, -1))
    elif 2281 <= K <= 2480 or 3161 <= K <= 3210:
        T = [19, 9, 14, 4, 0, 2, 5, 7, 12, 18, 16, 13, 17, 15, 3, 1, 6, 11, 8, 10]
    else:
        T = [19, 9, 14, 4, 0, 2, 5, 7, 12, 18, 10, 8, 13, 17, 3, 1, 16, 6, 15, 11]
    r = [0]*R
    for i in range(R):
        r[T[i]] = q[i]
    z = np.zeros_like(y)
    for i in range(R):
        U = [s[(j*r[i]) % (p - 1)] for j in range(p - 1)]
        if C == p:
            U.append(0)
        elif C == p + 1:
            U += [0, p]
        else:
            U = [u - 1 for u in U]
        if C == p + 1 and K == R*C and i == R - 1: # (U(p) and U(0) exchanged)
            U[0], U[p] = U[p], U[0]
        z[i] = [y[i][u] for u in U]
    z = z[T] # (permuted row i is original row T(i))
    flat = z.T.reshape(-1)
    return np.array([k - 1 for k in flat if 1 <= k <= K])

@pytest.mark.parametrize("K", [40, 41, 100, 159, 160, 200, 201, 480, 481, 530, 531, 1000, 2281, 2480, 3161, 3210, 5114])
def test_interleaver_is_the_standards_steps_on_the_matrix(K):
    cfg = json.loads((Path(__file__).parents[3]/"config/interleave/block/umts_turbo.json").read_text())["perm"]
    got = permutation({**cfg, "n": K})
    assert np.array_equal(got, standard_interleaver(K)) and len(got) == K

def test_every_size_is_a_permutation():
    cfg = json.loads((Path(__file__).parents[3]/"config/interleave/block/umts_turbo.json").read_text())["perm"]
    for K in range(40, 5115):
        assert len(permutation({**cfg, "n": K})) == K

def rsc(bits):
    """The 8-state constituent encoder of figure 4: (parity z, the three tail (x, z) pairs)"""
    r = [0, 0, 0]
    z = []
    for x in bits:
        a = x ^ r[1] ^ r[2]
        z.append(a ^ r[0] ^ r[2])
        r = [a, r[0], r[1]]
    tail = []
    for _ in range(3):
        x = r[1] ^ r[2] # (the feedback: the switch in its lower position)
        a = 0
        tail.append((x, a ^ r[0] ^ r[2]))
        r = [a, r[0], r[1]]
    assert r == [0, 0, 0]
    return z, tail

@pytest.mark.parametrize("K", [40, 187, 513])
def test_encoder_sends_x_z_zprime_then_the_two_tails(K):
    code = rp.code.load("block/turbo/umts", K=K)
    msg = np.random.default_rng(K).integers(0, 2, K)
    perm = standard_interleaver(K)
    z, t1 = rsc(list(msg))
    z2, t2 = rsc(list(msg[perm]))
    want = []
    for k in range(K):
        want += [msg[k], z[k], z2[k]]
    for x, zz in t1 + t2:
        want += [x, zz]
    got = np.asarray(code.encoder.encode(msg.astype(bool))).astype(int)
    assert got.tolist() == [int(v) for v in want]
