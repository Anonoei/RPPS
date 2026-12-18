"""A transmitter's output a block at a time (rpps.profile.runner.Runner.blocks) is what a call gives, joined"""
import numpy as np
import pytest

import rpps as rp
from rpps.profile import blocks


def _both(name, bits, limit, **params):
    x = np.random.default_rng(3).integers(0, 2, bits).astype(bool)
    whole = rp.profile.load(name, **params).tx()(rp.Data(x, Fs=50.0, sps=1, flush=True))
    runner = rp.profile.load(name, **params).tx()
    got = list(runner.blocks(rp.Data(x, Fs=50.0, sps=1, flush=True), limit=limit))
    return whole, got

@pytest.mark.parametrize("limit", [1 << 16, 100003])
def test_a_follow_transmission_in_blocks_is_the_call_joined(limit):
    whole, got = _both("gps/l2c", 238, limit, prn=3)
    assert len(got) > 3 and max(len(g) for g in got) <= 4*limit
    joined = blocks.join(got)
    assert np.array_equal(np.asarray(joined.data), np.asarray(whole.data))

def test_a_small_transmission_is_one_block():
    whole, got = _both("gps/l2c", 238, 1 << 40, prn=3)
    assert len(got) == 1 and np.array_equal(np.asarray(got[0].data), np.asarray(whole.data))
