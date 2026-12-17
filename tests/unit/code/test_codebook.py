"""The codebook code: a table of code words (wM-Bus's 3-out-of-6)"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from support.signals import Mod, as_data_bits, as_llr, hard


def load():
    return rp.code.load("block/codebook/wmbus_3of6")

def sent_words(nibbles):
    return (rp.Data(np.asarray(nibbles, bool).reshape(-1)) * load()).data.reshape(-1, 6).astype(int)

def test_3_of_6_is_the_table_of_the_standard():
    sent = sent_words([[0, 0, 0, 0], [0, 0, 0, 1], [1, 0, 1, 0], [1, 1, 1, 1]])
    assert ["".join(map(str, r)) for r in sent] == ["010110", "001101", "100110", "101001"]
    assert all(r.sum() == 3 for r in sent)

def test_words_are_found_on_hard_bits_and_on_noisy_llrs():
    words, rng = load(), np.random.default_rng(1)
    msg = rng.integers(0, 2, 4*500).astype(bool)
    sent = (rp.Data(msg) * words).data
    assert np.array_equal(hard(as_data_bits(sent, rep=Rep.CHANNEL) / words), msg)
    noisy = as_llr(as_data_bits(sent, rep=Rep.CHANNEL), 4.0)
    noisy = noisy.derive(noisy.data + rng.normal(0, 1.0, len(sent)).astype(np.float32), rp.Category.SYMBOL, rp.dtype.LLR, Mod, rep=Rep.CHANNEL)
    assert np.mean(hard(noisy / words) != msg) < 0.02

def test_a_table_must_be_a_code():
    from rpps.code.types.codebook import codebook
    with pytest.raises(ValueError):
        codebook(None, ["00", "01", "10"])
    with pytest.raises(ValueError):
        codebook(None, ["00", "00"])
