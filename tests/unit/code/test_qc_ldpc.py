"""Quasi-cyclic LDPC codes from their base matrices"""
import numpy as np
import pytest

import rpps as rp
from rpps.base import Mod
from rpps.base.types import Rep
from support.signals import hard

# ---- a quasi-cyclic LDPC code from its base matrix

@pytest.mark.parametrize("rate,k", [("1_2", 324), ("2_3", 432), ("3_4", 486), ("5_6", 540)])
def test_ieee80211n_ldpc_from_shifts(rate, k, rng):
    c = rp.code.load(f"block/ldpc/ieee80211n_648_{rate}")
    assert c.encoder.num == k and c.encoder.den == 648
    msg = rng.integers(0, 2, 2*k).astype(bool)
    enc = rp.Data(msg) * c
    assert len(enc) == 2*648
    assert not c.decoder.syndrome(np.asarray(enc.data).reshape(2, 648)).any() # every check holds
    llr = (1 - 2*np.asarray(enc.data).astype(np.float32))*2.0 + rng.normal(size=len(enc)).astype(np.float32)*0.8
    dec = enc.derive(llr, rp.Category.SYMBOL, rp.dtype.LLR, Mod, rep=Rep.CHANNEL) / c
    assert np.array_equal(hard(dec), msg) and (dec.errors >= 0).all()

def test_qc_checks_lift_shifts():
    from rpps.code.types.ldpc import qc_checks
    n, checks = qc_checks([[0, -1, 1], [2, 0, -1]], 3)
    assert n == 9 and len(checks) == 6
    assert checks[0].tolist() == [0, 7] and checks[1].tolist() == [1, 8] and checks[2].tolist() == [2, 6] # shift 1: row r -> column (r + 1) % 3
    assert checks[3].tolist() == [2, 3] # shift 2 of block 0: row 0 -> column 2

# ---- several circulants in one block

def test_qc_checks_with_several_circulants():
    from rpps.code.types.ldpc import qc_checks
    z, base = 5, [[[0, 2], -1, 3], [[], [1, 4, 6], None]]
    n, checks = qc_checks(base, z)
    I = np.eye(z, dtype=int)
    P = lambda s: np.roll(I, s, axis=1) # row r has its 1 at column (r + s) % z
    O = 0*I
    H = np.block([[(P(0) + P(2)) % 2, O, P(3)], [O, (P(1) + P(4) + P(6)) % 2, O]])
    got = np.zeros((len(checks), n), int)
    for i, c in enumerate(checks):
        got[i, c] = 1
        assert len(set(c.tolist())) == len(c)
    assert np.array_equal(got, H)

def test_qc_shifts_listed_twice_cancel():
    """Mod 2, as a sum of permutation matrices is: 7 is the shift 2 of a 5 x 5 block"""
    from rpps.code.types.ldpc import qc_checks
    a, b = qc_checks([[[0, 2, 7], 1]], 5)[1], qc_checks([[0, 1]], 5)[1]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    with pytest.raises(ValueError, match="zero block"):
        qc_checks([[[-1, 2]]], 5)

def test_a_code_with_several_circulants_encodes_and_decodes(rng):
    obj = {"base": "block", "type": "ldpc", "z": 31, "systematic": "head",
           "shifts": [[[1, 5], 7, [2, 11], 0, -1], [3, [9, 20], 4, 6, 0]]}
    c = rp.code.init("m", obj)
    msg = rng.integers(0, 2, 20*c.encoder.num).astype(bool)
    x = c.encoder.encode(msg)
    assert not c.decoder.syndrome(x.reshape(20, -1)).any()
    llr = 2*((1.0 - 2.0*x) + 0.4*rng.standard_normal(len(x)))/0.16
    got, errs = c.decoder.decode(llr, status=True)
    assert (errs >= 0).mean() > 0.9 and (got.reshape(20, -1) == msg.reshape(20, -1)).all(axis=1).mean() > 0.9
