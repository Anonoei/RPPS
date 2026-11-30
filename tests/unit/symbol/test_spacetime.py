"""Space-time block codes, layer mapping and joint demapping against theory for independent Rayleigh fading"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError, StreamError
from tests.support.mimo import cn, received, rayleigh_ber, cuts, in_blocks

CODES = [n for names in rp._config.ls("spacetime").values() for n in names]

def block_fading(rng, code, blocks, R):
    """A channel constant over each block of the code: (blocks T, R, P)"""
    return np.repeat(cn(rng, (blocks, R, code.P)), code.T, axis=0)

@pytest.mark.parametrize("name", CODES)
@pytest.mark.parametrize("R", [1, 3])
def test_codes_invert_over_any_channel(rng, name, R):
    st = rp.symbol.SpaceTime(name)
    c = st.code
    s = cn(rng, 40*c.K).astype(np.complex64)
    x = (rp.Data(s, sps=1, flush=True)*st).data
    assert x.shape == (40*c.T, c.P)
    power = c.P if name.endswith("_unit") else 1 # (as sent: every port a symbol's power)
    assert np.isclose(np.mean(np.sum(np.abs(x)**2, axis=1)), power*np.mean(np.abs(s)**2), rtol=0.1) # else a slot's: one
    h = block_fading(rng, c, 40, R)
    out = received(x, h, rng, 0.0)/st
    assert np.allclose(out.data, s, atol=1e-5)
    # The weight is the noise variance over the symbol's: measured with noise
    n0 = 0.1
    errs = []
    for _ in range(60):
        o = received(x, h, rng, n0)/st
        errs.append(np.abs(o.data - s)**2*o.weights)
    assert np.isclose(np.mean(errs), n0, rtol=0.05)

@pytest.mark.parametrize("R", [1, 2])
def test_alamouti_follows_diversity_theory(rng, R):
    st, m = rp.symbol.SpaceTime("alamouti"), rp.symbol.load("psk/qpsk")
    blocks, bers, expected = 400_000, [], []
    for ebn0 in ((8.0, 14.0) if R == 1 else (5.0, 11.0)):
        g = 10**(ebn0/10)
        bits = rng.integers(0, 2, 4*blocks).astype(bool)
        x = (rp.Data(bits, flush=True)*m*st).data
        llr = received(x, block_fading(rng, st.code, blocks, R), rng, 1/(2*g))/st/m
        ber = np.mean(llr.bits() != bits)
        theory = rayleigh_ber(g/2, 2*R) # (the power split over two ports: half on each branch)
        assert ber == pytest.approx(theory, rel=0.12 if theory > 1e-4 else 0.45)
        bers.append(ber)
        expected.append(theory)
    # Diversity order: the slope over 6 dB, as the theory's for 2R branches (which tends to 2R)
    assert np.log10(bers[0]/bers[1]) > 0.9*np.log10(expected[0]/expected[1])

@pytest.mark.parametrize("step", [1, 7])
def test_spacetime_any_block_cut(rng, step):
    st = rp.symbol.SpaceTime("orthogonal_4_three_quarters", step=step)
    c = st.code
    s = cn(rng, c.K*step*30).astype(np.complex64)
    x = (rp.Data(s, sps=1, flush=True)*st).data
    again = in_blocks(s, cuts(len(s), rng, 40), lambda d: d*st, sps=1)[0]
    assert np.allclose(again, x, atol=1e-6)
    # Slots `step` apart: the channel is constant along them, any between
    h = np.repeat(cn(rng, (30, step, 2, c.P))[:, None], c.T, axis=1).reshape(-1, 2, c.P).astype(np.complex64)
    y = np.einsum("nrp,np->nr", h, x).astype(np.complex64)
    out, w, _, _ = in_blocks(y, cuts(len(y), rng, 40), lambda d: d/st, csi=h, sps=1)
    assert np.allclose(out, s, atol=1e-4) and len(w) == len(s)

def test_spacetime_slots_apart_keep_stream_order(rng):
    """step: symbol k of block j is item k*step + j of its group, slot t item t*step + j"""
    st = rp.symbol.SpaceTime("alamouti", step=3)
    s = (np.arange(6) + 1).astype(np.complex64)
    x = (rp.Data(s, sps=1, flush=True)*st).data*np.sqrt(2)
    assert np.allclose(x[:3, 0], s[:3]) and np.allclose(x[:3, 1], s[3:]) and np.allclose(x[3:, 0], -np.conj(s[3:]))

def test_spacetime_needs_the_channel():
    with pytest.raises(StreamError, match="csi"):
        rp.Data(np.ones(4, np.complex64), sps=1)/rp.symbol.SpaceTime("alamouti")

@pytest.mark.parametrize("matrix, match", [
    ([["s0", "s1"], ["s1", "s0"]], "not orthogonal"),
    ([["s0", "s0"]], "one entry"),
    ([["s0", "s2"]], "without gaps"),
    ([["s0", "0"]], "sends nothing"),
    ([["s0 s1", "s1"]], "can't read")])
def test_bad_designs_are_named(matrix, match):
    with pytest.raises(ConfigError, match=match):
        rp.symbol.load_spacetime({"matrix": matrix})

def test_terms_with_coefficients():
    c = rp.symbol.SpaceTimeCode([["-0.5js0"]], normalize=False)
    assert c.A[0, 0, 0] == -0.5j and c.scale == 1.0
    assert rp.symbol.SpaceTimeCode([["2s0"]]).scale == 0.5

@pytest.mark.parametrize("layers, group", [(1, 1), (2, 1), (3, 4)])
def test_layers_round_trip_any_block_cut(rng, layers, group):
    op = rp.symbol.Layers("round_robin", layers=layers, group=group)
    n = layers*group*50
    s = cn(rng, n).astype(np.complex64)
    y = (rp.Data(s, sps=1, flush=True)*op).data
    assert y.shape == ((n//layers, layers) if layers > 1 else (n,))
    if layers > 1:
        assert np.array_equal(y[:group, 1], s[group:2*group])
    assert np.array_equal(in_blocks(s, cuts(n, rng, 30), lambda d: d*op, sps=1)[0], y)
    w = rng.random(y.shape).astype(np.float32)
    back, bw, _, _ = in_blocks(y, cuts(len(y), rng, 30), lambda d: d/op, weights=w, sps=1)
    assert np.array_equal(back, s)
    assert np.array_equal(bw, op.map.join(w.reshape(len(y), layers)))

def test_layer_pattern():
    m = rp.symbol.load_layers({"layers": 2, "pattern": [0, 1, 1, 0]})
    y = m.split(np.arange(8))
    assert y[:, 0].tolist() == [0, 3, 4, 7] and np.array_equal(m.join(y), np.arange(8))
    with pytest.raises(ConfigError, match="equally often"):
        rp.symbol.load_layers({"layers": 2, "pattern": [0, 0, 1]})

def test_max_likelihood_demap(rng):
    """2 x 2 spatial multiplexing: exact without noise, receive diversity 2 with it, any block cut"""
    m = rp.symbol.load("psk/qpsk")
    n, bers = 100_000, []
    for ebn0 in (8.0, 14.0):
        n0 = 10**(-ebn0/10)/2
        op = rp.symbol.SpatialDemap(m, 2, noise=n0)
        bits = rng.integers(0, 2, 4*n).astype(bool)
        x = (rp.Data(bits, flush=True)*op).data
        assert x.shape == (n, 2)
        h = cn(rng, (n, 2, 2))
        assert np.array_equal((received(x, h, rng, 0.0)/op).bits(), bits)
        bers.append(np.mean((received(x, h, rng, n0)/op).bits() != bits))
    assert np.log10(bers[0]/bers[1])/0.6 > 1.5 # (zero forcing has order 1)
    y = received(x[:2000], h[:2000], rng, n0)
    ref = (y/op).data
    got = in_blocks(y.data, cuts(2000, rng), lambda d: d/op, csi=y.csi, sps=1)[0]
    assert np.allclose(got, ref, atol=1e-4)
    with pytest.raises(ValueError, match="combinations"):
        rp.symbol.SpatialDemap(rp.symbol.generate("256QAM"), 3)

def test_layers_of_the_demapper_follow_its_map(rng):
    m = rp.symbol.generate("16QAM")
    op = rp.symbol.SpatialDemap(m, rp.symbol.load_layers("round_robin", layers=2, group=3))
    bits = rng.integers(0, 2, 4*600).astype(bool)
    x = (rp.Data(bits, flush=True)*op).data
    ref = (rp.Data(bits, flush=True)*m*rp.symbol.Layers("round_robin", layers=2, group=3)).data
    assert np.allclose(x, ref)
    assert np.array_equal((received(x, cn(rng, (len(x), 2, 2)), rng, 0.0)/op).bits(), bits)
