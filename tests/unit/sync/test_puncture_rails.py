"""rp.sync.Puncture(rails=True): offset QPSK with one rail a symbol early"""
import numpy as np
import pytest

import rpps as rp


def received(rng, early, offset=0, bits=12000):
    """A k=7 rate 1/2 code's bits, 2% of them wrong, `early`'s rail one symbol ahead of the other, `offset` bits cut off"""
    data = rng.integers(0, 2, bits).astype(bool)
    coded = np.asarray((rp.Data(data, flush=True) * rp.code.load("conv/k7_171_133/1_2")).data)
    x = coded.copy()
    if early is not None: # that rail's bit belongs to the symbol after
        x[early + 2::2] = x[early:-2:2].copy()
    x ^= rng.random(len(x)) < 0.02
    return x[offset:], data

def decode(x, cuts):
    stage = rp.sync.Puncture(rp.code.load("conv/k7_171_133/1_2"), rails=True)
    stream, out = None, []
    for a, b in zip(cuts[:-1], cuts[1:]):
        d = rp.Data(x[a:b], stream=stream, flush=b == len(x))
        stream = d.stream
        out.append(np.asarray((d + stage).data))
    return np.concatenate(out), stream.est["puncture"]

@pytest.mark.parametrize("early, offset", [(None, 0), (None, 1), (0, 0), (0, 1), (1, 0), (1, 1)])
def test_a_rail_a_symbol_early_is_put_right(early, offset):
    x, _ = received(np.random.default_rng(3), early, offset)
    y, est = decode(x, [0, len(x)])
    k, n = rp.code.coding.mismatch(rp.code.load("conv/k7_171_133/1_2"), y[:8000])
    assert k/n < 0.2 # (channel errors alone; a wrong rail or offset disagrees on half)
    cut, _ = decode(x, [0, 7, 8, 3001, 9000, len(x)])
    np.testing.assert_array_equal(cut, y)
