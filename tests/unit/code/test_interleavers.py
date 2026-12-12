"""Block interleavers of the shipped standards"""
import numpy as np
import pytest

import rpps as rp
from rpps.code.types.permutation import permutation
from support.signals import bits

# --- block interleavers ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("ncbps,nbpsc", [(48, 1), (96, 2), (192, 4), (288, 6)])
def test_wifi_interleaver(ncbps, nbpsc, rng):
    il = rp.code.load("interleave/ieee80211a_ofdm", ncbps=ncbps, nbpsc=nbpsc).encoder
    s = max(nbpsc//2, 1)
    k = np.arange(ncbps)
    i = (ncbps//16)*(k % 16) + k//16                   # 17-17
    j = s*(i//s) + (i + ncbps - (16*i)//ncbps) % s     # 17-18
    x = bits(rng, ncbps)
    y = il.encode(x)
    assert np.array_equal(y[j], x)
    assert np.array_equal(il.decode(y), x)

def test_p25_tsbk_interleave():
    order = [d for r in range(12) for d in (2*r, 2*r + 1, 26 + 2*r, 27 + 2*r, 50 + 2*r, 51 + 2*r, 74 + 2*r, 75 + 2*r)] + [24, 25]
    il = rp.code.load("interleave/p25_tsbk").encoder
    rx = np.arange(98*2) # Dibits as pairs of positions
    assert np.array_equal(il.decode(rx).reshape(98, 2)[:, 0]//2, order)

@pytest.mark.parametrize("D", [40, 57])
def test_lte_subblock(D):
    P = [1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31, 0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30]
    R = -(-D//32)
    y = [None]*(R*32 - D) + list(range(D))
    want = [y[r*32 + P[c]] for c in range(32) for r in range(R)]
    want = [v for v in want if v is not None]
    il = rp.code.load("interleave/lte_subblock", length=D).encoder
    assert list(il.encode(np.arange(D))) == want

def test_block_interleaver_rejects_non_permutation():
    with pytest.raises(ValueError):
        rp.code.types.block_interleaver(rp.logger.Logger(), [0, 1, 1])

def test_a_filled_forney_interleaver_starts_as_a_running_one(rng):
    """"fill": "random": the delay lines hold units rather than zeros, the same each time, cut anywhere, and the
    deinterleaver reads what it did (its trim takes the start-up off)"""
    code = rp.code.load("interleave/forney/dvbsh").encoder
    row = 126*48
    bits = rng.integers(0, 2, row*260).astype(bool)
    sent = code.encode(bits)
    assert 0.45 < sent[row - 126:row].mean() < 0.55 # (the last branch: nothing of the input has come through it)
    state = {}
    cut = np.concatenate([code.encode(bits[a:a + row*37], state=state) for a in range(0, len(bits), row*37)])
    assert np.array_equal(cut, sent)
    back = code.decode(sent)
    assert np.array_equal(back[:row*20], bits[:row*20])

# ---- triangular and S-random

def test_triangular_writes_rows_of_one_to_m_and_reads_columns():
    p = permutation({"kind": "triangular", "n": 10})
    # rows: [0] [1 2] [3 4 5] [6 7 8 9]; columns: 0 1 3 6 | 2 4 7 | 5 8 | 9
    assert p.tolist() == [0, 1, 3, 6, 2, 4, 7, 5, 8, 9]
    q = permutation({"kind": "triangular", "n": 6, "decreasing": True})
    # rows: [0 1 2] [3 4] [5]; columns: 0 3 5 | 1 4 | 2
    assert q.tolist() == [0, 3, 5, 1, 4, 2]
    with pytest.raises(ValueError):
        permutation({"kind": "triangular", "n": 11})

@pytest.mark.parametrize("n,spread", [(100, None), (500, 12), (40, 3)])
def test_s_random_keeps_close_items_apart_and_repeats_with_its_seed(n, spread):
    p = permutation({"kind": "s_random", "n": n, "seed": 7, "spread": spread} if spread else {"kind": "s_random", "n": n, "seed": 7})
    S = spread or int(np.sqrt(n/2))
    assert sorted(p.tolist()) == list(range(n))
    assert all(abs(int(p[i]) - int(p[j])) >= S for i in range(n) for j in range(max(0, i - S + 1), i))
    again = permutation({"kind": "s_random", "n": n, "seed": 7, "spread": spread} if spread else {"kind": "s_random", "n": n, "seed": 7})
    assert np.array_equal(p, again)
    assert not np.array_equal(p, permutation({"kind": "s_random", "n": n, "seed": 8, **({"spread": spread} if spread else {})}))
