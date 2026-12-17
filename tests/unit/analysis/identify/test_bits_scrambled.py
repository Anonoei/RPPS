"""identify.bits on a scrambler over data with constant bits: its taps are parity checks there, not a block code"""
import numpy as np
import pytest

import rpps as rp


@pytest.fixture(scope="module")
def stream():
    hdlc = rp.link.load("frame/hdlc")
    frames = [f"frame {i:04d}: the quick brown fox jumps over the lazy dog".encode() for i in range(400)]
    coded = np.concatenate([(rp.Data(f) * hdlc).data for f in frames])
    return np.asarray((rp.Data(coded) * rp.load("scramble/feedthrough/v35")).data).astype(np.uint8)

@pytest.mark.kernels
@pytest.mark.parametrize("at, inverted", [(0, 0), (1000, 0), (1000, 1), (5000, 0)])
def test_found_wherever_the_bits_start(stream, at, inverted):
    found = rp.analysis.identify.bits(stream[at:at + 2**16] ^ inverted)
    assert [h.kind for h, _ in found] == ["scrambler", "hdlc"]
    assert found[0][0].params["taps"] == [20, 3]

@pytest.mark.kernels
def test_a_block_code_is_still_one():
    data = np.random.default_rng(1).integers(0, 2, 2**15).astype(bool)
    coded = np.asarray((rp.Data(data) * rp.load("fec/block/golay/24_12")).data).astype(np.uint8)
    assert [h.kind for h, _ in rp.analysis.identify.bits(coded)][0] != "scrambler"
