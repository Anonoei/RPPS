"""Checksum search on frames"""
import numpy as np
import pytest

import rpps as rp
from rpps.analysis.framing import checksum
from rpps.link.checksum import lfsr_keys


def bits(a):
    return np.unpackbits(np.asarray(a, np.uint8)).astype(bool)

def frames(rng, field, n=24, size=6, head=1):
    out = []
    for _ in range(n):
        body = rng.integers(0, 256, size).astype(np.uint8)
        pre = rng.integers(0, 256, head).astype(np.uint8)
        out.append(np.concatenate((bits(pre), bits(body), field(body))))
    return out

def digest(body, gen=0x98, key=0x3e):
    keys = lfsr_keys(gen, key, 8, 8*len(body))
    return bits([int(np.bitwise_xor.reduce(keys[bits(body)]))])

CASES = {"sum8": (lambda b: bits([int(b.sum()) & 255]), "sum8"),
         "xor8": (lambda b: bits([int(np.bitwise_xor.reduce(b))]), "xor8"),
         "negated": (lambda b: bits([-int(b.sum()) & 255]), "sum8"),
         "seeded": (lambda b: bits([(int(b.sum()) + 0x5a) & 255]), "sum8"),
         "nibbles": (lambda b: bits([int((b >> 4).sum() + (b & 15).sum()) & 255]), "nibblesum8"),
         "lfsr": (digest, "lfsr")}

@pytest.mark.parametrize("case", CASES)
def test_found_with_its_coverage(case, rng):
    field, name = CASES[case]
    F = frames(rng, field)
    fit = checksum.search(F)
    assert fit is not None and fit.algorithm == name and fit.start == 8, fit
    assert fit.hits == fit.frames == len(F)
    fresh = frames(rng, field, n=5)
    assert all(fit.check(f) for f in fresh)
    bad = fresh[0].copy()
    bad[12] ^= True
    assert not fit.check(bad)

@pytest.mark.parametrize("seed", range(4))
def test_nothing_in_random_frames(seed):
    rng = np.random.default_rng(seed)
    assert checksum.search([rng.integers(0, 2, 56).astype(bool) for _ in range(24)]) is None

def test_a_fits_definition_loads(config_layer, tmp_path, rng):
    field, _ = CASES["lfsr"]
    F = frames(rng, field, head=0)
    fit = checksum.search(F)
    fit.guess.save("mine", tmp_path)
    config_layer(tmp_path)
    c = rp.link.load("crc/guess/mine").encoder
    assert all(c.syndrome(f) == 0 for f in F)
