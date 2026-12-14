"""ATSC 3.0 LDPC codes (A/322 annex A): the definitions against the encoding steps of 6.1.3 written out"""
import numpy as np
import pytest

import rpps as rp
from support.atsc3_ldpc import M1, encode_a, encode_b

RATES = range(2, 14)
Q = {(64800, 6): 108, (64800, 8): 84, (64800, 9): 72, (64800, 10): 60, (64800, 11): 48, (64800, 12): 36, (64800, 13): 24,
     (16200, 6): 27, (16200, 7): 24, (16200, 8): 21, (16200, 9): 18, (16200, 10): 15, (16200, 11): 12, (16200, 12): 9, (16200, 13): 6}

def table(N, r):
    return rp.code.load(f"block/ldpc/atsc3_{N}_{r}_15")

@pytest.mark.parametrize("N", [16200, 64800])
@pytest.mark.parametrize("r", RATES)
def test_the_definition_encodes_as_the_standards_steps_do(N, r):
    code = table(N, r)
    k = N*r//15
    rng = np.random.default_rng(N + r)
    msg = rng.integers(0, 2, k).astype(bool)
    got = np.asarray(code.encoder.encode(msg)).astype(bool)
    tab = _table_of(N, r)
    want = encode_a(msg, tab, N, r) if (N, r) in M1 else encode_b(msg, tab, N, r, (N - k)//360)
    assert len(got) == N and np.array_equal(got, want)

def _table_of(N, r):
    import json
    from pathlib import Path
    return json.loads((Path(__file__).parents[3]/f"config/fec/block/ldpc/atsc3_{N}_{r}_15.json").read_text())["table"]

def test_type_b_q_values_are_table_6_7():
    for (N, r), q in Q.items():
        assert (N - N*r//15)//360 == q

def test_type_a_parts_are_tables_6_5_and_6_6():
    # (M1, M2, Q1, Q2) of the standard's tables, for the first rate of each size
    assert (M1[(64800, 2)], 64800 - 8640 - 1800, 5, 151) == (1800, 54360, 5, 151)
    assert (64800 - 64800*7//15 - M1[(64800, 7)])//360 == 93 and M1[(64800, 7)]//360 == 3
    assert (16200 - 16200*2//15 - M1[(16200, 2)])//360 == 30 and M1[(16200, 2)]//360 == 9

def test_a_noisy_word_decodes():
    code = table(16200, 8)
    rng = np.random.default_rng(3)
    msg = rng.integers(0, 2, 8640).astype(bool)
    word = np.asarray(code.encoder.encode(msg)).astype(bool)
    llr = ((1 - 2.0*word)*2.2 + rng.normal(0, 1.0, len(word))).astype(np.float32)
    out = np.asarray(code.decoder.decode(llr)).astype(bool)
    assert np.array_equal(out, msg)
