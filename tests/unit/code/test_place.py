"""`rp.code.Place`: soft bits received of a part of a longer code word, put where they belong among erasures"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from rpps.errors import ConfigError, StreamError


def llr(x):
    d = rp.Data(np.asarray(x, np.float32), flush=True)
    return d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL)


def test_the_soft_bits_go_to_their_place_in_the_word_and_the_rest_says_nothing(rng):
    x = rng.standard_normal(6).astype(np.float32)
    out = np.asarray((llr(x) / rp.code.Place(20, 9)).data)
    assert out.shape == (20,) and np.array_equal(out[9:15], x) and not out[:9].any() and not out[15:].any()


def test_the_word_is_as_long_as_it_says_the_output_is_soft_bits_still():
    out = llr(np.ones(4)) / rp.code.Place(4)
    assert out.REP == Rep.CHANNEL and out.DT.name == "LLR"


def test_a_part_that_does_not_fit_is_refused():
    with pytest.raises(StreamError, match="fit"):
        llr(np.ones(8)) / rp.code.Place(10, 5)


def test_it_only_receives():
    with pytest.raises(ConfigError, match="receive"):
        rp.Data(np.zeros(4, bool), flush=True) * rp.code.Place(8)
