"""Punctured and shortened codes and the sparse systematic encoder, with the kernels and with the Python loops"""
import numpy as np
import pytest

import rpps as rp
from rpps.code import serial
from rpps.code.types.sparse import Substitution
from support.native import both

LDPC = {"base": "block", "type": "ldpc", "gallager": {"n": 600, "seed": 3}}

@pytest.mark.parametrize("schedule", ["layered", "flooding"])
@pytest.mark.parametrize("keys", [{"puncture": list(range(3, 600, 10))}, {"shorten": 40, "puncture": [599, 598]}])
def test_arranged_ldpc(keys, schedule, rng):
    code = serial.init("c", {**LDPC, "schedule": schedule, **keys})
    u = rng.integers(0, 2, 12*code.encoder.num).astype(bool)
    x = code.encoder.encode(u)
    llr = 2*((1.0 - 2.0*x) + 0.6*rng.standard_normal(len(x)))/0.36
    ref, got = both(lambda: code.decoder.decode(llr, status=True))
    assert np.array_equal(ref[0], got[0]) and np.array_equal(ref[1], got[1])

def test_ar4ja(rng):
    code = rp.code.load("block/ldpc/ccsds_ar4ja_1024_1_2")
    u = rng.integers(0, 2, 4*1024).astype(bool)
    x = code.encoder.encode(u)
    llr = 2*((1.0 - 2.0*x) + 0.75*rng.standard_normal(len(x)))/0.75**2
    ref, got = both(lambda: code.decoder.decode(llr, status=True))
    assert np.array_equal(ref[0], got[0]) and np.array_equal(ref[1], got[1]) and np.array_equal(got[0], u)

def test_sparse_encoder(rng):
    inner = rp.code.load("block/ldpc/ccsds_ar4ja_1024_2_3").encoder.inner
    u = rng.integers(0, 2, (3, inner.num))
    ref, got = both(lambda: Substitution(inner.N, inner.checks, inner.info).encode(u))
    assert np.array_equal(ref, got)
