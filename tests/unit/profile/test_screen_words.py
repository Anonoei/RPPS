"""What `try`'s screen runs many words at a time says what one at a time does"""
import numpy as np
import pytest

import rpps as rp

def _llr(x):
    return rp.Data(np.asarray(x, np.float32), Fs=1.0).derive(np.asarray(x, np.float32), rp.base.Category.CODE,
                                                             rp.base.dtype.LLR, rp.base.Mod, rep=rp.base.Rep.CHANNEL)

@pytest.mark.parametrize("op", [rp.code.Place(1920, 480), rp.code.Place(500, 0),
                                rp.code.scram.load("additive/lte_pbch", pci=77)], ids=str)
def test_words_as_one_at_a_time(op):
    words = np.random.default_rng(0).standard_normal((3, 480)).astype(np.float32)
    assert op.batch_key(480) is not None
    got = op.decode_words(words)
    for word, y in zip(words, got):
        one = rp.Data(word, Fs=1.0, flush=True)
        one = one.derive(word, rp.base.Category.CODE, rp.base.dtype.LLR, rp.base.Mod, rep=rp.base.Rep.CHANNEL) / op
        np.testing.assert_allclose(y, np.asarray(one.data), rtol=1e-6)

def test_a_header_of_a_payload_and_its_check_screens():
    h = rp.load("header/link/lte_mib", mask=0x5555)
    assert h.screens(40) and not h.screens(39)
    rng = np.random.default_rng(1)
    rows = rng.integers(0, 2, (4, 40)).astype(bool)
    for row in rows[:2]: # (two with the check they ask for)
        row[24:] = np.asarray(h.fcs.field(row[:24]), bool) ^ np.asarray([(0x5555 >> i) & 1 for i in range(15, -1, -1)], bool)
    assert h.passes(rows).tolist() == [True, True, False, False]
