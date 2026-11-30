"""Pieces of EN 302 755 the DVB-T2 tests work by themselves: the frequency interleaver's address sequence and the L1
signalling's rate matching"""
import numpy as np

import rpps as rp

FI = {"1k": (10, (0, 4), [4, 3, 2, 1, 0, 5, 6, 7, 8], [3, 2, 5, 0, 1, 4, 7, 8, 6]),
      "2k": (11, (0, 3), [0, 7, 5, 1, 8, 2, 6, 9, 3, 4], [3, 2, 7, 0, 1, 5, 8, 4, 9, 6]),
      "8k": (13, (0, 1, 4, 6), [5, 11, 3, 0, 10, 8, 6, 9, 2, 4, 1, 7], [8, 10, 7, 6, 0, 5, 2, 1, 3, 9, 4, 11]),
      "32k": (15, (0, 1, 2, 12), [6, 5, 0, 10, 8, 1, 11, 12, 2, 9, 4, 3, 13, 7], None)}

def sequence_h(nr, taps, row, n):
    """H(p) of 8.5; row: table 53's "Ri bit positions", for R'i bits Nr-2 down to 0"""
    out, r = [], 0
    for i in range(1 << nr):
        if i == 2:
            r = 1
        elif i > 2:
            top = 0
            for t in taps:
                top ^= (r >> t) & 1
            r = (r >> 1) | (top << (nr - 2))
        h = (i % 2) << (nr - 1)
        for j in range(nr - 1):
            h += ((r >> (nr - 2 - j)) & 1) << row[j]
        if h < n:
            out.append(h)
    assert sorted(out) == list(range(n))
    return np.array(out)

L1 = {"pre": ([7, 3, 6, 5, 2, 4, 1, 8, 0],
              [27, 13, 29, 32, 5, 0, 11, 21, 33, 20, 25, 28, 18, 35, 8, 3, 9, 31, 22, 24, 7, 14, 17, 4, 2, 26, 16, 34, 19,
               10, 12, 23, 1, 6, 30, 15]),
      "bpsk": ([18, 17, 16, 15, 14, 13, 12, 11, 4, 10, 9, 8, 3, 2, 7, 6, 5, 1, 19, 0],
               [6, 4, 18, 9, 13, 8, 15, 20, 5, 17, 2, 24, 10, 22, 12, 3, 16, 23, 1, 14, 0, 21, 19, 7, 11]),
      "16qam": ([18, 17, 16, 15, 14, 13, 12, 11, 4, 10, 9, 8, 7, 3, 2, 1, 6, 5, 19, 0],
                [6, 4, 13, 9, 18, 8, 15, 20, 5, 17, 2, 22, 24, 7, 12, 1, 16, 23, 14, 0, 21, 10, 19, 11, 3]),
      "64qam": ([18, 17, 16, 4, 15, 14, 13, 12, 3, 11, 10, 9, 2, 8, 7, 1, 6, 5, 19, 0],
                [6, 15, 13, 10, 3, 17, 21, 8, 5, 19, 2, 23, 16, 24, 7, 18, 1, 12, 20, 0, 4, 14, 9, 11, 22])}

def padded(k_sig, k_bch, order):
    """7.3.2.2 steps 1-3: the BCH information positions padded with zeros"""
    groups = [list(range(j, min(j + 360, k_bch))) for j in range(0, k_bch, 360)]
    n_pad = len(groups) - 1 if k_sig <= 360 else (k_bch - k_sig)//360
    out = [j for g in order[:n_pad] for j in groups[g]]
    last = groups[order[n_pad]]
    more = 360 - k_sig if k_sig <= 360 else k_bch - k_sig - 360*n_pad
    return set(out + last[len(last) - more:])

def punctured(n_punc, k_ldpc, order):
    """7.3.2.5: the parity positions (of the codeword) not sent"""
    q = len(order)
    out = []
    for g in order[:n_punc//360]:
        out += range(g, 360*q, q)
    if n_punc % 360:
        out += list(range(order[n_punc//360], 360*q, q))[:n_punc % 360]
    return {k_ldpc + p for p in out}

def l1_frame(u, k_sig, rate, k_bch, k_ldpc, s_order, p_order, n_punc):
    """One L1 block as sent: padding, BCH, LDPC, puncturing, the padding removed"""
    pad = padded(k_sig, k_bch, s_order)
    assert len(pad) == k_bch - k_sig
    msg = np.zeros(k_bch, bool)
    msg[[j for j in range(k_bch) if j not in pad]] = u
    word = np.asarray(rp.code.load(f"block/bch/dvbs2_short_{rate}").encoder.encode(msg))
    word = np.asarray(rp.code.load(f"block/ldpc/dvbs2_16200_{rate}").encoder.encode(word))
    assert len(word) == 16200
    gone = pad | punctured(n_punc, k_ldpc, p_order)
    return word[[j for j in range(16200) if j not in gone]]
