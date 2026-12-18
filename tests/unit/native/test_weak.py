"""The kernels of the weak signal decoders (rpps._native.stack_decode, osd_search; rs_soft's trials on cyclic_decode)
against the Python reference"""
import numpy as np
import pytest

import rpps as rp
from support.native import both


def same(ref, got):
    for a, b in zip(ref, got):
        assert np.array_equal(a, b)

@pytest.mark.parametrize("K, n, termination", [(32, 2, "zero"), (7, 2, "zero"), (64, 3, "zero"), (12, 2, "truncated")])
def test_stack_decode(K, n, termination, rng):
    gen = rng.integers(0, 2, (n, K)).tolist()
    for g in gen:
        g[0] = g[-1] = 1
    code = rp.code.init("s", {"base": "block", "type": "sequential", "constraint": K, "generator": gen, "length": 30,
                              "termination": termination, "nodes": 60}).decoder
    tx = code.encode(rng.integers(0, 2, 30*40).astype(bool))
    for sigma in (0.5, 1.0, 3.0): # Frames that finish, and frames that spend the budget
        L = 2*(1 - 2.0*tx + sigma*rng.standard_normal(len(tx)))/sigma**2
        same(*both(lambda: code.decode(L, status=True)))
    same(*both(lambda: code.decode(tx, status=True))) # Hard bits: equal metrics everywhere

@pytest.mark.parametrize("order", [0, 1, 2, 3])
@pytest.mark.parametrize("ref", ["block/golay/23_12", "block/ldpc/ft8_174_91", "block/hamming/7_4"])
def test_osd_search(ref, order, rng):
    if ref.endswith("174_91") and order == 3:
        ref = "block/ldpc/gallager_96_48"
    code = rp.code.load(ref, decoder="osd").decoder
    code.order = order
    code.check = None
    tx = code.encode(rng.integers(0, 2, code.num*6).astype(bool))
    for L in (2*(1 - 2.0*tx + rng.standard_normal(len(tx))), rng.normal(0, 1, len(tx)),
              tx ^ (rng.random(len(tx)) < 0.08), np.zeros(len(tx))):
        same(*both(lambda: code.decode(L, status=True)))

def test_rs_soft_trials(rng):
    code = rp.code.init("r", {"base": "block", "type": "rs_soft", "n": 31, "k": 15, "m": 5, "poly": 0x25, "trials": 80,
                              "chase": 3, "margin": 8, "puncture": [30]}).decoder
    tx = code.encode(rng.integers(0, 2, 15*5*12).astype(bool))
    L = 2*(1 - 2.0*tx + 0.75*rng.standard_normal(len(tx)))/0.75**2
    ref, got = both(lambda: code.decode(L, status=True))
    same(ref, got)
    assert (ref[1] >= 0).any()
