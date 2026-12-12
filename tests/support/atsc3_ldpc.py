"""ATSC 3.0 LDPC encoding (A/322 6.1.3) written as the standard's steps, to compare the definitions with"""
import numpy as np

# Table 6.5 and 6.6: M1 of the type A codes; Table 6.7: Q of the type B codes
M1 = {(64800, 2): 1800, (64800, 3): 1800, (64800, 4): 1800, (64800, 5): 1440, (64800, 7): 1080,
      (16200, 2): 3240, (16200, 3): 1080, (16200, 4): 1080, (16200, 5): 720}

def _address(x, m, m1, m2, q1, q2):
    return (x + m*q1) % m1 if x < m1 else m1 + (x - m1 + m*q2) % m2

def encode_a(bits, table, N, rate, group=360):
    """6.1.3.1 (i) to (viii): the codeword of a type A code, its parity interleaved as the standard says"""
    k, M = N*rate//15, N - N*rate//15
    m1 = M1[(N, rate)]
    m2 = M - m1
    q1, q2 = m1//group, m2//group
    p = np.zeros(M, np.uint8)
    for i in range(k):
        if bits[i]:
            for x in table[i//group]:
                p[_address(x, i % group, m1, m2, q1, q2)] ^= 1
    for i in range(1, m1):
        p[i] ^= p[i - 1]
    lam = np.zeros(N, np.uint8)
    lam[:k] = bits
    for t in range(q1):
        for s in range(group):
            lam[k + group*t + s] = p[q1*s + t]
    for g in range(m1//group): # the interleaved first part's groups, as information
        for s in range(group):
            if lam[k + g*group + s]:
                for x in table[k//group + g]:
                    p[_address(x, s, m1, m2, q1, q2)] ^= 1
    for t in range(q2):
        for s in range(group):
            lam[k + m1 + group*t + s] = p[m1 + q2*s + t]
    return lam.astype(bool)

def encode_b(bits, table, N, rate, q, group=360):
    """6.1.3.2: the codeword of a type B code"""
    k, M = N*rate//15, N - N*rate//15
    p = np.zeros(M, np.uint8)
    for i in range(k):
        if bits[i]:
            for x in table[i//group]:
                p[(x + q*(i % group)) % M] ^= 1
    p = np.bitwise_xor.accumulate(p)
    return np.concatenate((bits[:k].astype(np.uint8), p)).astype(bool)
