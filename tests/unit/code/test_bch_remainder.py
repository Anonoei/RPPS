"""The kernel tells a clean BCH word by its remainder before any syndrome: the same words and counts as without it"""
import numpy as np
import pytest

import rpps as rp
from rpps import _accel


@pytest.mark.parametrize("name", ["block/bch/dvbs2_1_2", "block/bch/dvbs2_3_5", "block/bch/dvbs2_1_4"])
def test_clean_damaged_and_hopeless_words_match_the_reference(name, monkeypatch):
    if _accel.native is None:
        pytest.skip("no kernels")
    code = rp.code.load(name).decoder
    rng = np.random.default_rng(0)
    words = []
    for flips in (0, 0, 1, 2, code.t, code.t + 1, 200, 0):
        cw = np.array(code.encode(rng.integers(0, 2, code.num)), dtype=bool)
        cw[rng.choice(len(cw), flips, replace=False)] ^= True
        words.append(cw)
    words.append(np.zeros(code.den, bool)) # (the zero word is a codeword)
    x = np.concatenate(words)
    got, errors = code.decode(x, status=True)
    monkeypatch.setattr(_accel, "native", None)
    want, want_errors = code.decode(x, status=True)
    assert np.array_equal(got, want) and np.array_equal(errors, want_errors)
    assert list(errors[:5]) == [0, 0, 1, 2, code.t] and errors[5] == -1
