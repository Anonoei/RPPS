"""Per-port channel estimation from resource maps and layouts, and the linear detectors against theory"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError, StreamError
from tests.support.mimo import cn, received, rayleigh_ber, cuts, in_blocks

N, CP = 64, 16
DATA_PILOTS = [-21, -7, 7, 21]

def ofdm_map(kind):
    """A two-port OFDM map: two training symbols, then data with pilots both ports send. kind: how the training tells the
    ports apart: "time" (a symbol each), "frequency" (every other carrier), "cover" (a sign over the two symbols)"""
    seq = {"sequence": "dvbt_pilot", "index": "k + 26"}
    train = {
        "time": [{"role": "null", "symbols": [0, 1]},
                 {"role": "training", "symbols": {"param": "port"}, **seq}],
        "frequency": [{"role": "null", "symbols": [0, 1]},
                      {"role": "training", "symbols": [0, 1], "where": "(i + port) % 2 == 0", **seq}],
        "cover": [{"role": "training", "symbols": 0, **seq},
                  {"role": "training", "symbols": 1, **seq, "boost": "1 - 2*port"}]}[kind]
    return {"n_fft": N, "cp": CP, "carriers": {"from": -26, "to": 26}, "null": [0], "frame": 12,
            "params": {"port": {"default": 0, "type": "int"}},
            "cells": train + [{"role": "pilot", "symbols": {"from": 2}, "carriers": DATA_PILOTS, "values": [1, 1, 1, -1]}]}

def maps(kind, ports=2):
    return [rp.symbol.load_map(ofdm_map(kind), port=p) for p in range(ports)]

TAPS = 4

def multipath(x, h, rng, n0, cfo=0.0):
    """(samples, R) received for ports' samples x (samples, P) through h (R, P, taps)"""
    y = np.stack([sum(np.convolve(x[:, p], h[r, p])[:len(x)] for p in range(h.shape[1])) for r in range(h.shape[0])], axis=1)
    y = y*np.exp(2j*np.pi*cfo*np.arange(len(x)))[:, None]
    return (y + cn(rng, y.shape, n0)).astype(np.complex64)

def transmit(m, qam, bits):
    layers = rp.Data(bits, flush=True)*qam*rp.symbol.Layers("round_robin", layers=len(m))
    grids = layers*rp.PerChannel(*[rp.symbol.Carriers(o) for o in m])
    return (grids + rp.PerChannel(rp.wave.OFDMTx(**m[0].timing()))).data

def receiver(m, method, n0):
    ops = (rp.PerChannel(rp.wave.OFDMRx(**m[0].timing())), rp.sync.PortEstimator(m, span=(-2, TAPS + 1), snr=30),
           rp.symbol.Carriers(m[0]), rp.sync.SpatialEqualizer(method, noise=n0), rp.symbol.Layers("round_robin", layers=len(m)),
           rp.symbol.load("psk/qpsk"))
    rx, est, car, eq, lay, qam = ops
    return lambda d: ((d + rx + est)/car + eq)/lay/qam

@pytest.mark.parametrize("kind", ["time", "frequency", "cover"])
def test_ofdm_two_by_two_any_block_cut(rng, kind):
    m, n0, frames = maps(kind), 1e-3, 3
    qam = rp.symbol.load("psk/qpsk")
    n = m[0].data_cells(0, 12*frames)*2*2
    bits = rng.integers(0, 2, n).astype(bool)
    x = transmit(m, qam, bits)
    assert x.shape == (frames*m[0].frame_samples, 2)
    h = np.zeros((2, 2, TAPS), complex)
    h[:] = cn(rng, (2, 2, TAPS), 1/TAPS)
    h[:, :, 0] += np.array([[1, 0.2], [-0.3j, 1]])
    y = multipath(x, h, rng, n0, cfo=2e-5) # (a carrier offset both share: followed from the pilots)
    out = receiver(m, "mmse", n0)(rp.Data(y, Fs=1e6, flush=True))
    ber = np.mean(out.bits() != bits)
    assert ber < 0.02, ber # (worst of 25 channels: 0.006)
    llr = in_blocks(y, cuts(len(y), rng), receiver(m, "mmse", n0), Fs=1e6)[0] # (the demapper estimates noise per block)
    assert len(llr) == len(out.data) and np.mean((llr < 0) != (out.data < 0)) < 1e-4

@pytest.mark.parametrize("kind", ["time", "frequency", "cover"])
def test_port_estimates_are_the_channel(rng, kind):
    m = maps(kind)
    c = [rp.symbol.Carriers(o) for o in m]
    n = m[0].data_cells(0, 12)*2
    s = cn(rng, n).astype(np.complex64)
    x = (rp.Data(s, sps=1, flush=True)*rp.symbol.Layers()*rp.PerChannel(*c) + rp.PerChannel(rp.wave.OFDMTx(**m[0].timing()))).data
    h = cn(rng, (3, 2, TAPS), 1/TAPS) # three antennas
    y = rp.Data(multipath(x, h, rng, 1e-6), Fs=1e6, flush=True)
    grid = y + rp.PerChannel(rp.wave.OFDMRx(**m[0].timing())) + rp.sync.PortEstimator(m, span=(-2, TAPS + 1), snr=40)
    H = np.fft.fft(h, N, axis=2).transpose(2, 0, 1) # (bins, R, P)
    got = grid.csi.reshape(-1, N, 3, 2)
    bins = m[0].bins
    err = np.mean(np.abs(got[:, bins] - H[bins])**2)/np.mean(np.abs(H[bins])**2)
    assert err < 3e-3, err
    data = grid/c[0]
    assert data.data.shape == (n//2, 3) and data.csi.shape == (n//2, 3, 2)
    eq = data + rp.sync.SpatialEqualizer("zf")
    assert eq.data.shape == (n//2, 2) and eq.weights.shape == (n//2, 2)
    assert np.mean(np.abs((eq/rp.symbol.Layers()).data - s)**2) < 0.02

def test_scattered_pilots_by_windows(rng):
    """No training: each port's comb pilots, a window of symbols at a time, the channel moving slowly between them"""
    d = {"n_fft": N, "cp": CP, "carriers": {"from": -26, "to": 26}, "null": [0], "period": 4,
         "params": {"port": {"default": 0, "type": "int"}},
         "cells": [{"role": "null", "where": "(k + 26) % 4 == 2*(l % 2)"},
                   {"role": "pilot", "where": "(k + 26) % 4 == 2*((l + port) % 2)", "sequence": "dvbt_pilot", "index": "k + 26"},
                   {"role": "null", "where": "(k + 26) % 4 == 2*((l + 1 - port) % 2)"}]}
    m = [rp.symbol.load_map(d, port=p) for p in range(2)]
    symbols = 80
    n = m[0].data_cells(0, symbols)*2
    s = cn(rng, n).astype(np.complex64)
    c = [rp.symbol.Carriers(o) for o in m]
    grids = (rp.Data(s, sps=1, flush=True)*rp.symbol.Layers()*rp.PerChannel(*c)).data
    H = np.fft.fft(cn(rng, (2, 2, TAPS), 1/TAPS), N, axis=2).transpose(2, 0, 1)
    drift = 1 + 0.2*np.arange(len(grids)//N)/symbols
    y = np.einsum("krp,skp->skr", H, grids.reshape(-1, N, 2))*drift[:, None, None]
    y = (y + cn(rng, y.shape, 1e-6)).reshape(-1, 2).astype(np.complex64)
    est = rp.sync.PortEstimator(m, span=(-2, TAPS + 1), snr=40)
    grid = rp.Data(y, sps=1, flush=True) + est
    truth = H[None]*drift[:, None, None, None]
    err = np.abs(grid.csi.reshape(-1, N, 2, 2) - truth)[:, m[0].bins]**2
    assert np.mean(err[4:-4]) < 2e-3, np.mean(err[4:-4])
    csi = in_blocks(y, cuts(len(y), rng), lambda d: d + est, sps=1)[2]
    assert np.allclose(csi, grid.csi, atol=1e-5)

def test_a_window_of_pilots_can_hold_for_its_own_symbols(rng):
    """`interpolate=False`: each window's channel is for its own symbols, not blended with its neighbours' (a frame that
    follows one with no pilots in it: TDD's downlink after its uplink)"""
    d = {"n_fft": N, "cp": CP, "carriers": {"from": -26, "to": 26}, "null": [0], "period": 4,
         "params": {"port": {"default": 0, "type": "int"}},
         "cells": [{"role": "null", "where": "(k + 26) % 4 == 2*(l % 2)"},
                   {"role": "pilot", "where": "(k + 26) % 4 == 2*((l + port) % 2)", "sequence": "dvbt_pilot", "index": "k + 26"},
                   {"role": "null", "where": "(k + 26) % 4 == 2*((l + 1 - port) % 2)"}]}
    m = [rp.symbol.load_map(d, port=p) for p in range(2)]
    symbols = 80
    s = cn(rng, m[0].data_cells(0, symbols)*2).astype(np.complex64)
    grids = (rp.Data(s, sps=1, flush=True)*rp.symbol.Layers()*rp.PerChannel(*[rp.symbol.Carriers(o) for o in m])).data
    H = cn(rng, (symbols//4, 2, 2))
    y = np.einsum("srp,skp->skr", np.repeat(H, 4, axis=0)[:len(grids)//N], grids.reshape(-1, N, 2))
    y = y.reshape(-1, 2).astype(np.complex64)
    truth = np.repeat(H, 4, axis=0)[:len(y)//N]
    errors = {}
    for hold in (True, False):
        grid = rp.Data(y, sps=1, flush=True) + rp.sync.PortEstimator(m, span=(-2, TAPS + 1), snr=40, interpolate=not hold)
        got = grid.csi.reshape(-1, N, 2, 2)[:, m[0].bins]
        errors[hold] = np.mean(np.abs(got - truth[:, None])[4:-4]**2)
    assert errors[True] < 1e-3 < errors[False]


def test_estimator_before_any_training_erases(rng):
    m = maps("cover")
    y = cn(rng, (N, 2)).astype(np.complex64)
    out = rp.Data(y, sps=1, flush=True) + rp.sync.PortEstimator(m)
    assert len(out) == N
    out = rp.Data(cn(rng, (0, 2)).astype(np.complex64), sps=1) + rp.sync.PortEstimator(m)
    assert out.csi.shape == (0, 2, 2)

def test_estimator_checks_its_maps():
    with pytest.raises(ConfigError, match="one per transmit port"):
        rp.sync.PortEstimator("dvbt/2k")
    other = ofdm_map("time")
    other["cells"][-1] = {"role": "pilot", "symbols": {"from": 2}, "carriers": [-5, 5], "value": 1}
    with pytest.raises(ConfigError, match="data cells"):
        rp.sync.PortEstimator([maps("time")[0], rp.symbol.load_map(other, port=1)])

def layouts(data=200):
    a = np.exp(1j*np.pi*np.array([0, 1, 0, 0, 1, 1, 0, 1]*2))
    b = a*np.tile([1, -1], 8)
    return [rp.symbol.Layout([rp.symbol.Run(0, v)], data=data) for v in (a, b)]

def test_single_carrier_training_any_block_cut(rng):
    L = layouts()
    qam = rp.symbol.load("psk/qpsk")
    frames, n0 = 20, 1e-3
    bits = rng.integers(0, 2, 2*2*200*frames).astype(bool)
    layers = rp.Data(bits, flush=True)*qam*rp.symbol.Layers()
    x = (layers*rp.PerChannel(*[rp.symbol.Pilots(l) for l in L])).data
    assert x.shape == (216*frames, 2)
    H = np.repeat(np.array([np.array([[1, .4j], [.3, 1]]) + 0.3*cn(rng, (2, 2)) for _ in range(frames)]), 216, axis=0)
    y = received(x, H, rng, n0).data
    def run():
        est, pil, eq, lay = rp.sync.PortTraining(L), rp.symbol.Pilots(L[0], repeat=True), rp.sync.SpatialEqualizer("zf"), rp.symbol.Layers()
        return lambda d: ((d + est)/pil + eq)/lay/qam
    out = run()(rp.Data(y, sps=1, flush=True))
    assert np.mean(out.bits() != bits) < 2e-3
    llr = in_blocks(y, cuts(len(y), rng, 100), run(), sps=1)[0] # (the demapper estimates noise per block: signs)
    assert np.mean((llr < 0) != (out.data < 0)) < 1e-4

def test_training_layouts_must_tell_ports_apart():
    L = layouts()
    with pytest.raises(ConfigError, match="tell them apart"):
        rp.sync.PortTraining([L[0], L[0]])

def test_per_column_weights_and_erasures(rng):
    """A channel that can't be inverted gives weights near 0, not an error; one layer gives a 1-D block"""
    h = np.zeros((2, 2, 2), complex)
    h[1] = np.eye(2)
    out = received(np.ones((2, 2)), h, rng, 0.0) + rp.sync.SpatialEqualizer("zf")
    assert np.all(out.weights[0] < 1e-6) and np.allclose(out.weights[1], 1) and np.allclose(out.data[1], 1)
    h[:] = np.array([[1, 2], [1j, 2j]]) # rank one: the layers can't be told apart
    assert np.all((received(np.ones((2, 2)), h, rng, 0.0) + rp.sync.SpatialEqualizer("zf")).weights < 1e-6)
    h = np.broadcast_to(np.diag([1.0, 2, 3]), (4, 3, 3))
    out = received(np.ones((4, 3)), h, rng, 0.0) + rp.sync.SpatialEqualizer("zf")
    assert np.allclose(out.data, 1) and np.allclose(out.weights, [1, 4, 9])
    out = received(np.ones((5, 1)), cn(rng, (5, 3, 1)), rng, 0.0) + rp.sync.SpatialEqualizer("mrc")
    assert out.data.shape == (5,) and out.weights.shape == (5,) and np.allclose(out.data, 1, atol=1e-5)
    with pytest.raises(StreamError, match="one layer"):
        received(np.ones((5, 2)), cn(rng, (5, 3, 2)), rng, 0.0) + rp.sync.SpatialEqualizer("mrc")
    with pytest.raises(StreamError, match="receive channels"):
        received(np.ones((5, 3)), cn(rng, (5, 2, 3)), rng, 0.0) + rp.sync.SpatialEqualizer("zf")
    with pytest.raises(ValueError, match="noise"):
        rp.sync.SpatialEqualizer("mmse")

@pytest.mark.parametrize("R", [1, 2, 4])
def test_mrc_follows_theory(rng, R):
    m, eq, n = rp.symbol.load("psk/qpsk"), rp.sync.SpatialEqualizer("mrc"), 500_000
    ebn0 = {1: 10.0, 2: 7.0, 4: 2.0}[R]
    g = 10**(ebn0/10)
    bits = rng.integers(0, 2, 2*n).astype(bool)
    x = (rp.Data(bits, flush=True)*m).data[:, None]
    llr = received(x, cn(rng, (n, R, 1)), rng, 1/(2*g)) + eq
    assert np.mean((llr/m).bits() != bits) == pytest.approx(rayleigh_ber(g, R), rel=0.1)

@pytest.mark.parametrize("R", [2, 3])
def test_linear_detectors_follow_theory(rng, R):
    """Two layers: zero forcing has the diversity of R - 1 combined branches; MMSE does no worse"""
    m, n, L = rp.symbol.load("psk/qpsk"), 400_000, 2
    for ebn0 in (6.0, 12.0) if R == 2 else (4.0, 8.0):
        g = 10**(ebn0/10)
        n0 = 1/(2*g)
        bits = rng.integers(0, 2, 2*L*n).astype(bool)
        x = (rp.Data(bits, flush=True)*m*rp.symbol.Layers()).data
        y = received(x, cn(rng, (n, R, L)), rng, n0)
        ber = {k: np.mean(((y + rp.sync.SpatialEqualizer(k, noise=n0))/rp.symbol.Layers()/m).bits() != bits)
               for k in ("zf", "mmse")}
        assert ber["zf"] == pytest.approx(rayleigh_ber(g, R - L + 1), rel=0.1)
        assert ber["mmse"] < 1.02*ber["zf"]

def test_mmse_weights_are_its_noise(rng):
    n, n0 = 200_000, 0.2
    x = np.exp(0.5j*np.pi*rng.integers(0, 4, (n, 2)))
    h = np.broadcast_to(np.array([[1, 0.7], [0.5j, 0.8], [0.1, -0.2]]), (n, 3, 2))
    out = received(x, h, rng, n0) + rp.sync.SpatialEqualizer("mmse", noise=n0)
    assert np.allclose(np.mean(out.data*np.conj(x), axis=0), 1, atol=0.01) # unbiased
    assert np.allclose(np.mean(np.abs(out.data - x)**2*out.weights, axis=0), n0, rtol=0.03)


def test_the_first_ports_of_an_estimate(rng):
    """`PortSubset(2)`: a four-port estimate as a two-port one, for a code that has two (what a receiver that does not know
    the cell's ports tries); the symbols go through as they are"""
    x = cn(rng, 30)
    h = cn(rng, (30, 1, 4))
    d = rp.Data(x, sps=1, flush=True)
    d.csi = h
    out = d + rp.sync.PortSubset(2)
    assert np.array_equal(out.csi, h[..., :2]) and np.array_equal(out.data, d.data)
    with pytest.raises(ConfigError, match="ports"):
        d + rp.sync.PortSubset(5)


def test_windows_without_interpolation_go_out_as_they_are_solved_and_so_a_restart_loses_none():
    m = rp.symbol.load_map("lte/subframe", n_rb=6, n_fft=128, pci=0, ports=1, port=0)
    est = rp.sync.PortEstimator([m], block=14, interpolate=False)
    x = (np.random.default_rng(1).standard_normal(14*128) + 0j).astype(np.complex64)
    out = rp.Data(x, flush=False, sps=1) + est
    assert len(out.data) == len(x) # (a subframe's window is out with the subframe, not when the next one is in)
