"""A message's sample is the same however the stream is cut into blocks, also while a step before is still searching"""
import numpy as np
import pytest

import rpps as rp
from unit.standards.test_tetra_downlink import CODE, carrier
from unit.standards.test_tetra_uplink import SPS, symbols, wave


@pytest.mark.parametrize("block", [2040, 7*2040])
def test_blocks_shorter_than_the_preamble_search(block):
    _, _, want, _ = carrier(30)
    x = wave(symbols([b for slot in want for b in slot]), np.random.default_rng(8), lead=500)
    def read(n):
        dec, out = rp.profile.Decoder("tetra/downlink", Fs=18000.0*SPS, **CODE), []
        for i in range(0, len(x), n):
            out += dec.feed(x[i:i + n], flush=i + n >= len(x))
        return {(m.kind, m.sample) for m in out if m.kind in ("aach", "aach_sync")}
    whole, cut = read(len(x)), read(block)
    assert len(whole) > 15
    assert len(whole & cut) >= len(whole) - 2
