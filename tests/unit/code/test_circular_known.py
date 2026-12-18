"""circular_buffer "known": the first bits of some streams are known zeros, skipped and given back as certain"""
import numpy as np

import rpps as rp


def test_known_bits_are_skipped_and_certain():
    plain = rp.code.load("block/ratematch/lte_turbo", K=40, E=132).encoder
    known = rp.code.load("block/ratematch/lte_turbo", K=40, E=132, F=6).encoder
    x = np.arange(3*44) % 2 == 0
    assert len(known.encode(x)) == 132
    back = known.decode(np.where(known.encode(x), -1.0, 1.0))
    assert (back[:6] > 100).all() and (back[44:50] > 100).all() and not (back[88:94] > 100).any()
    assert plain.decode(np.ones(132))[:6].max() < 100
