"""Blocks of several channels (rpps.base, Several channels): PerChannel, weights and channel estimates"""
import numpy as np
import pytest
from tests.support.mimo import cn, cuts, in_blocks

import rpps as rp
from rpps.base.rpps import join_weights
from rpps.errors import StreamError


def test_per_channel_stage_any_block_cut(rng):
    x = cn(rng, (4000, 3)).astype(np.complex64)
    op = rp.PerChannel(rp.signal.sample.down.Decimate(4))
    out = (rp.Data(x, Fs=1e6) + op)
    assert out.data.shape == (1000, 3) and out.Fs == 250e3
    one = rp.Data(x[:, 1], Fs=1e6) + rp.signal.sample.down.Decimate(4)
    assert np.allclose(out.data[:, 1], one.data, atol=1e-5)
    again, _, _, last = in_blocks(x, cuts(len(x), rng, 300), lambda d: d + op, Fs=1e6)
    assert np.allclose(again, out.data, atol=1e-5)
    assert last.meta.pos + len(last) == 1000 and len(op.streams(last)) == 3

def test_per_channel_pipes_and_weights(rng):
    qam = [rp.symbol.load("psk/bpsk"), rp.symbol.load("psk/qpsk")]
    s = cn(rng, (49, 2)).astype(np.complex64)
    d = rp.Data(s, sps=1)
    d.weights = rng.random((49, 2)).astype(np.float32)
    make = lambda: rp.symbol.Interleave("block/ieee80211a_ofdm", ncbps=48, nbpsc=1)
    op = rp.PerChannel(make())
    out = d/op
    assert out.data.shape == (48, 2) and out.weights.shape == (48, 2)
    one = rp.Data(s[:, 1], sps=1)
    one.weights = d.weights[:, 1]
    one = one/make()
    assert np.array_equal(out.data[:, 1], one.data) and np.array_equal(out.weights[:, 1], one.weights)
    with pytest.raises(StreamError, match="different numbers"):
        rp.Data(s, sps=1)/rp.PerChannel(*qam)

@pytest.mark.parametrize("x", [np.zeros(8, np.complex64), np.zeros((8, 3), np.complex64)])
def test_per_channel_wants_its_channels(x):
    with pytest.raises(StreamError, match="takes a block"):
        rp.Data(x, sps=1) + rp.PerChannel(rp.wave.Stagger(), rp.wave.Stagger())

def test_weights_of_several_channels_join():
    w = join_weights([(np.full((2, 3), 0.5), 2), (None, 1), (np.array([0.25]), 1)])
    assert w.shape == (4, 3) and np.all(w[2] == 1) and np.all(w[3] == 0.25)
    assert join_weights([(np.ones(2), 2), (np.ones((1, 2)), 1)]).shape == (3, 2)

def test_only_stages_with_csi_carry_it(rng):
    d = rp.Data(cn(rng, 8).astype(np.complex64), sps=1)
    d.csi = np.ones((8, 1, 1), np.complex64)
    assert d.copy().csi is d.csi and (d + rp.signal.channel.PhaseOffset(0.1)).csi is None
    kept = d/rp.symbol.Pilots({"data": 3, "runs": [{"at": 0, "n": 1, "value": 1}]})
    assert len(kept.csi) == len(kept) == 3
