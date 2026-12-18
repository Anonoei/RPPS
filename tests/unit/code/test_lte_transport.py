"""An LTE transport block over its turbo code blocks (code_blocks over chain, 36.212 5.1.2, 5.1.4.1)"""
import numpy as np
import pytest

import rpps as rp


def blocks(B, G=None):
    return rp.code.load("block/segmented/lte_transport", B=B, G=G or 3*B)

@pytest.mark.parametrize("B,sizes,filler", [(200, [200], 0), (30, [40], 10), (6144, [6144], 0),
                                            (6145, [3072, 3136], 15), (20000, [4992, 4992, 5056, 5056], 0)])
def test_the_blocks_are_the_standards(B, sizes, filler):
    """K- blocks first, then K+, the filler in the first (a size is the block less its filler: the check's 24 bits stay)"""
    code = blocks(B).encoder
    got = [b.encoder.num + (filler if i == 0 else 0) for i, b in enumerate(code.blocks)]
    assert got == sizes

@pytest.mark.parametrize("B", [30, 200, 6145, 13000])
def test_a_transport_block_round_trips_through_noise(B):
    rng = np.random.default_rng(B)
    code = blocks(B, 2*B + 400)
    msg = rng.integers(0, 2, B).astype(bool)
    sent = code.encoder.encode(msg)
    llr = np.where(sent, -3.0, 3.0) + rng.normal(0, 0.8, len(sent))
    got, status = code.decoder.decode(llr, status=True)
    assert np.array_equal(got, msg) and (np.asarray(status) >= 0).all()

def test_filler_is_not_sent_and_decodes_as_certain():
    """The first block's filler is neither in the bits sent nor in doubt: the code at E = all non-null bits is clean"""
    code = rp.code.load("block/chain/lte_turbo_block", K=48, E=3*52 - 16, F=8)
    msg = np.random.default_rng(3).integers(0, 2, 40).astype(bool)
    sent = code.encoder.encode(msg)
    assert len(sent) == 3*52 - 16 # every bit but the 16 nulls of d0 and d1
    assert np.array_equal(code.decoder.decode(np.where(sent, -5.0, 5.0)), msg)
