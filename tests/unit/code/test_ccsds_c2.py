"""The CCSDS (8160,7136) LDPC code of rate 223/255 (131.0-B-5 7.3): its encoder against the generator circulants of annex C"""
import numpy as np
import pytest

import rpps as rp
from support.ccsds_c2 import ROWS
from support.signals import as_data_bits, as_llr, hard


@pytest.fixture(scope="module")
def code():
    return rp.code.load("block/ldpc/ccsds_c2")

def first_row(i, j):
    return np.array([int(c) for c in bin(int(ROWS[(i, j)], 16))[2:].zfill(512)], bool)[1:]

@pytest.mark.parametrize("i", range(1, 15))
def test_a_message_bit_gives_the_parity_the_standards_circulant_rows_shift_to(code, i):
    """Row r of block i of the generator is its first row, shifted right r (annex C): the parity of a lone message bit"""
    for r in (0 if i > 1 else 50, 100, 510):
        m = np.zeros(7136, bool)
        m[(i - 1)*511 + r - 18] = True # (18 zero bits come before the message)
        word = np.asarray(code.encoder.encode(m)).astype(bool)
        want = np.concatenate([np.roll(first_row(i, j), r) for j in (1, 2)])
        assert np.array_equal(word[7136:7136 + 1022], want)
        assert not word[:7136][~m].any() and not word[-2:].any() # (systematic, two zero bits after)

def test_the_word_is_8160_bits_and_every_check_of_the_matrix_holds(code):
    rng = np.random.default_rng(1)
    m = rng.integers(0, 2, 7136).astype(bool)
    word = np.asarray(code.encoder.encode(m)).astype(bool)
    assert len(word) == 8160 and np.array_equal(word[:7136], m)
    inner = code.encoder.inner
    full = np.concatenate((np.zeros(18, bool), word[:8158]))
    assert not (inner.dense().astype(np.uint8) @ full.astype(np.uint8) % 2).any() # (the matrix's 1022 rows and the two extra)
    assert inner.dense().shape == (1024, 8176)

def test_it_decodes_a_noisy_word(code):
    rng = np.random.default_rng(2)
    m = rng.integers(0, 2, 7136*2).astype(bool)
    word = np.asarray(code.encoder.encode(m)).astype(bool)
    llr = (1 - 2.0*word)*2.0 + rng.normal(0, 1.0, len(word)) # (Es/N0 about 3 dB on the 8160-bit words)
    soft = as_data_bits(word, rep=rp.base.types.Rep.CHANNEL)
    noisy = soft.derive(llr.astype(np.float32), rp.Category.SYMBOL, rp.dtype.LLR, type(as_llr(soft, 1.0)), rep=rp.base.types.Rep.CHANNEL)
    assert np.mean(hard(noisy / code) != m) < 1e-3
