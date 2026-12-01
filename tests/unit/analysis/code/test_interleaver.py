"""Blind interleavers: block size and shape, Forney branches, column delays (rpps.analysis.code.interleave)"""
import numpy as np
import pytest

from rpps.analysis.code import interleave as IL
from rpps.analysis.code.block.linear import deficiency
from rpps.code.types import permutation
from rpps.code.types.interleave import rowcol

H15 = np.array([[(i + 1) >> j & 1 for i in range(15)] for j in range(4)], np.uint8) # Hamming (15, 11)

def hamming_words(rng, W):
    from rpps.math.gf2 import nullspace
    G = nullspace(H15)
    return ((rng.integers(0, 2, (W, len(G))).astype(np.int32) @ G.astype(np.int32)) % 2).astype(np.uint8)

def test_block_interleaver_size_and_shape():
    """12 Hamming words a block, written as 12 rows of 15, read by columns"""
    rng = np.random.default_rng(0)
    words = hamming_words(rng, 12*1500) # a rank test at L = 180 needs 180 + 48 rows
    N = 180
    perm = rowcol(N, 15)
    blocks = words.reshape(-1, N)[:, perm]
    bits = np.concatenate((rng.integers(0, 2, 37).astype(np.uint8), blocks.reshape(-1)))
    r = IL.block_search(bits, max_size=200, max_code=40)
    assert r.size == 180 and r.offset % 180 == 37 % 180 and r.code == 15 and (r.rows, r.cols) == (12, 15)

@pytest.mark.parametrize("rule", [{"kind": "zigzag", "n": 180, "rails": 4},
                                  {"kind": "diagonal", "rows": 12, "cols": 15, "step": 1},
                                  {"kind": "stepped", "rows": 12, "cols": 15, "load_step": 5, "fetch_step": 4}],
                         ids=lambda r: r["kind"])
def test_block_interleaver_read_by_a_matrix_rule(rule):
    rng = np.random.default_rng(3)
    words = hamming_words(rng, 12*1500)
    blocks = words.reshape(-1, 180)[:, permutation(rule)]
    bits = np.concatenate((rng.integers(0, 2, 37).astype(np.uint8), blocks.reshape(-1)))
    r = IL.block_search(bits, max_size=200, max_code=40)
    assert r.size == 180 and r.offset % 180 == 37 and r.code == 15
    b = bits[r.offset:]
    back = b[:len(b)//180*180].reshape(-1, 180)
    if r.rule is not None: # (the shape reported reads the words back)
        back = back[:, np.argsort(permutation(r.rule))]
    else:
        back = back[:, np.argsort(rowcol(180, r.cols))]
    assert deficiency(back.reshape(-1), 15) == 4
    if rule["kind"] == "zigzag":
        assert r.rule == rule

def test_random_bits_have_no_block_interleaver():
    assert IL.block_search(np.random.default_rng(4).integers(0, 2, 60000).astype(np.uint8), max_size=200, max_code=40) is None

def test_forney_found_by_the_code_coming_back():
    rng = np.random.default_rng(1)
    u = rng.integers(0, 2, 40000)
    c0 = np.convolve(u, [1, 0, 0, 1, 1])[:len(u)] % 2
    c1 = np.convolve(u, [1, 1, 1, 0, 1])[:len(u)] % 2
    coded = np.stack((c0, c1), axis=1).reshape(-1).astype(np.uint8)
    I, M = 4, 3
    sym = coded[:len(coded)//(I*8)*(I*8)].reshape(-1, 8)
    out = np.zeros_like(sym)
    for j in range(I): # branch j delays by j M symbols
        x = sym[j::I]
        out[j::I] = np.concatenate((np.zeros((j*M, 8), np.uint8), x))[:len(x)]
    tx = out.reshape(-1)
    assert np.array_equal(IL.forney_undo(tx, I, M)[(I - 1)*I*M*8:], coded[:len(tx) - (I - 1)*I*M*8])
    r = IL.forney_search(tx, [(4, 3, 8), (4, 2, 8), (3, 3, 8), (12, 17, 8)])
    assert r[0][1] == (4, 3, 8) and r[0][0] > 3*max(t[0] for t in r if t[1] != (4, 3, 8))

def test_a_column_sent_a_row_late():
    rng = np.random.default_rng(2)
    rows, cols, F = 15, 20, 300
    frames = hamming_words(rng, F*cols).reshape(F, cols, rows).transpose(0, 2, 1) # columns are codewords
    R = frames.reshape(F*rows, cols).copy()
    R[1:, 7] = R[:-1, 7].copy() # column 7 one row late
    R[:-2, 12] = R[2:, 12].copy() # column 12 two rows early
    d, held, H = IL.column_delays(R.reshape(-1), rows, cols)
    want = np.zeros(cols, int)
    want[7], want[12] = 1, -2
    assert np.array_equal(d, want) and np.all(held > 0.99)
