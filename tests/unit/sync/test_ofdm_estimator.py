"""OFDM synchronization and channel estimation from resource maps, the prefix transform's time structure, bursts' tails
and the scrambler seed read from data"""
import numpy as np
import pytest

import rpps as rp

N, CP = 128, 16

def scattered(**more):
    """A pilot every 4th carrier of every symbol, moving by one a symbol, and one at each edge"""
    return {"n_fft": N, "cp": CP, "carriers": {"from": -50, "to": 50}, "frame": 8,
            "cells": [{"role": "pilot", "where": "(k + 50 - (l % 4)) % 4 == 0", "sequence": "dvbt_pilot", "index": "k + 50",
                       "boost": "4/3"},
                      {"role": "pilot", "carriers": [-50, -17, 23, 50], "value": 1.3333}], **more}

BURST = {"n_fft": 64, "cp": 16, "carriers": {"from": -26, "to": 26}, "null": [0], "cps": [32, 0], "head": 2,
         "cells": [{"role": "training", "symbols": [0, 1], "sequence": "ieee80211a_ofdm", "index": "k + 26"},
                   {"role": "pilot", "symbols": {"from": 2}, "carriers": [-21, -7, 7, 21], "value": 1}]}

def make(m, rng, symbols):
    c = rp.symbol.Carriers(m)
    n = c.map.data_cells(0, symbols)
    x = ((2*rng.integers(0, 2, n) - 1) + 1j*(2*rng.integers(0, 2, n) - 1)).astype(np.complex64)/np.float32(np.sqrt(2))
    grid = rp.Data(x, sps=1, flush=True)*c
    return x, c, np.asarray((grid + rp.wave.OFDMTx(**c.map.timing())).data)

def noisy(x, rng, snr, cfo=0.0, echoes=(1, 0, 0, 0.5j, 0, 0, -0.25)):
    y = np.convolve(x, echoes)*1.0
    y = y*np.exp(2j*np.pi*cfo*np.arange(len(y)))
    sd = np.sqrt(np.mean(np.abs(x)**2)/10**(snr/10)/2)
    return (y + sd*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))).astype(np.complex64)

def through(x, stages, cuts):
    """Samples through stages, in blocks (one stream)"""
    out, w, stream, at = [], [], None, 0
    for n in cuts:
        d = rp.Data(x[at:at + n], Fs=1e6, stream=stream, flush=at + n >= len(x))
        stream, at = d.stream, at + n
        for s in stages:
            d = d + s
        out.append(np.asarray(d.data))
        w.append(d.weights)
    weights = np.concatenate([v for v in w if v is not None]) if any(v is not None for v in w) else None
    return np.concatenate(out), weights, stream

def cuts_of(n, rng):
    sizes, total = [0], 0
    while total < n:
        sizes.append(int(rng.integers(1, 700)))
        total += sizes[-1]
    return sizes


def test_prefix_structure_any_cut(rng):
    m = rp.symbol.load_map(BURST)
    X = (rng.standard_normal((9, 64)) + 1j*rng.standard_normal((9, 64))).astype(np.complex64).reshape(-1)
    tx, _, _ = through(X, [rp.wave.OFDMTx(**m.timing())], [len(X)])
    assert len(tx) == sum(m.length(l) for l in range(9))
    assert np.allclose(through(X, [rp.wave.OFDMTx(**m.timing())], cuts_of(len(X), rng))[0], tx, atol=1e-5)
    for back in (0, 5):
        ref, _, _ = through(tx, [rp.wave.OFDMRx(**m.timing(), back=back)], [len(tx)])
        got, _, _ = through(tx, [rp.wave.OFDMRx(**m.timing(), back=back)], cuts_of(len(tx), rng))
        assert np.allclose(got, ref, atol=1e-5)
        # (a window `back` early reads the symbol before it where a prefix is shorter than that: the repeated training)
        skip = [1] if back else []
        keep = [l for l in range(9) if l not in skip]
        assert np.allclose(ref.reshape(9, 64)[keep], X.reshape(9, 64)[keep], atol=1e-4)


def test_pilot_align_finds_shift_and_pattern_phase(rng):
    x, c, wave = make(scattered(), rng, 40)
    for shift, skip in ((0, 0), (5, 2), (-9, 7)):
        y = noisy(wave, rng, 15, cfo=shift/N)[skip*(N + CP):]
        stages = [rp.wave.OFDMRx(N, CP, back=2), rp.sync.PilotAlign(c.map, shifts=12)]
        grid, _, stream = through(y, stages, [len(y)])
        est = stream.est["pilot_align"]
        assert est["found"] and est["shift"] == shift and est["phase"] == skip % 4
        again = through(y, [rp.wave.OFDMRx(N, CP, back=2), rp.sync.PilotAlign(c.map, shifts=12)], cuts_of(len(y), rng))[0]
        assert np.allclose(again, grid, atol=1e-5)


def test_pilot_align_gates_noise(rng):
    y = (rng.standard_normal(N*40) + 1j*rng.standard_normal(N*40)).astype(np.complex64)
    out, _, stream = through(y, [rp.wave.OFDMRx(N, CP), rp.sync.PilotAlign(scattered(), shifts=12)], [len(y)])
    assert not len(out) and "found" not in stream.est["pilot_align"]


def test_equalizer_scattered_pilots(rng):
    x, c, wave = make(scattered(), rng, 64)
    y = noisy(wave, rng, 25, cfo=0.004/N)
    stages = lambda: [rp.wave.OFDMRx(N, CP, back=2), rp.sync.PilotEqualizer(c.map)]
    grid, w, _ = through(y, stages(), [len(y)])
    again, w2, _ = through(y, stages(), cuts_of(len(y), rng))
    assert len(grid) == len(again) == 64*N and np.allclose(again, grid, atol=1e-4) and np.allclose(w2, w, rtol=1e-3, atol=1e-5)
    d = rp.Data(grid, sps=1, flush=True)
    d.weights = w
    got = d/c
    assert np.mean(np.abs(got.data[:len(x)] - x)**2*got.weights[:len(x)]) < 10**(-21/10) # about the noise
    h = np.abs(np.fft.fft([1, 0, 0, 0.5j, 0, 0, -0.25], N)[c.map.bins])**2
    assert np.corrcoef(w.reshape(64, N)[30, c.map.bins], h)[0, 1] > 0.95 # the weights are |H|^2


def test_equalizer_training_then_pilots(rng):
    x, c, wave = make(BURST, rng, 200)
    # A carrier offset left over, and a sample clock fast enough for the phase across the carriers to wrap
    y = noisy(wave, rng, 28, cfo=0.002/64, echoes=(1, 0.3j))
    t = np.arange(int(len(y)/1.00002))*1.00002
    y = (np.interp(t, np.arange(len(y)), y.real) + 1j*np.interp(t, np.arange(len(y)), y.imag)).astype(np.complex64)
    stages = lambda: [rp.wave.OFDMRx(**c.map.timing(), back=4), rp.sync.PilotEqualizer(c.map, span=(-4, 12))]
    grid, w, _ = through(y, stages(), [len(y)])
    again, _, _ = through(y, stages(), cuts_of(len(y), rng))
    assert np.allclose(again, grid, atol=1e-4)
    got = rp.Data(grid, sps=1, flush=True)/c
    n = min(len(got), len(x))
    assert np.mean((got.data[:n].real > 0) != (x[:n].real > 0)) < 0.002


def test_frame_sync(rng):
    m = rp.symbol.load_map({"n_fft": 128, "cp": 16, "cps": [48], "carriers": {"from": -50, "to": 50}, "null": [0],
                            "frame": 12, "cells": [
                                {"role": "null", "symbols": 0},
                                {"role": "training", "symbols": 1, "order": 4,
                                 "phases": {"n": 100, "each": "(i*i + 3*i) % 7 % 4"}}]})
    x, c, wave = make(m, rng, 12*8)
    lead = 900
    y = np.concatenate((np.zeros(lead), wave, np.zeros(200)))
    y = noisy(y, rng, 15, cfo=3.3/128, echoes=(1, 0, 0.4))
    stages = lambda: [rp.sync.OFDMFrameSync(m, shifts=8)]
    out, _, stream = through(y, stages(), [len(y)])
    est = stream.est["ofdm_frame"]
    assert abs(est["cfo"] - 3.3) < 0.02 and (est["start"] - lead) % m.frame_samples == 0
    assert len(out) == 8*m.frame_samples
    assert np.allclose(through(y, stages(), cuts_of(len(y), rng))[0], out, atol=1e-4)
    # The frames are the sent ones, but for a phase
    ref = np.convolve(wave, [1, 0, 0.4])[:len(wave)]
    for at in range(3*m.frame_samples + 300, 4*m.frame_samples - 150, 150):
        a, b = ref[at:at + 150], out[at:at + 150]
        assert abs(np.vdot(a, b))/np.linalg.norm(a)/np.linalg.norm(b) > 0.93
    assert not len(through(noisy(np.zeros_like(wave) + 1e-3, rng, 0), stages(), [4000, len(wave) - 4000])[0])


def test_cp_modes(rng):
    _, _, wave = make(scattered(), rng, 40)
    best, scores = rp.sync.cp_modes(noisy(wave, rng, 10), [(128, 8), (128, 16), (256, 32)])
    assert best == (128, 16) and scores[best] > 3


def test_scrambler_seed_read_from_data(rng):
    data = rng.integers(0, 2, 500).astype(bool)
    data[:7] = False
    sent = (rp.Data(data)*rp.code.scram.load("additive/ieee80211a_ofdm", seed=41)).bits()
    for soft in (False, True):
        x = np.where(sent, -3.0, 3.0) if soft else sent
        d = rp.code.scram.load("additive/ieee80211a_ofdm")
        d.recover_from(7)
        out, ctx, at = [], None, 0
        for n in (0, 3, 2, 1, 100, 394):
            block = rp.base.Mod(x[at:at + n], rp.base.types.Category.CODE, rp.dtype.LLR, ctx) if soft else \
                rp.Data(x[at:at + n], ctx=ctx)
            at += n
            block.flush = at >= len(x)
            y = block/d
            ctx = y.ctx
            out.append(np.asarray(y.data) < 0 if soft else y.bits())
        assert np.array_equal(np.concatenate(out), data)


def test_scrambler_seed_recovery_refused():
    with pytest.raises(rp.errors.ConfigError):
        rp.code.scram.load("additive/ieee80211a_ofdm").recover_from(6)
    with pytest.raises(rp.errors.ConfigError):
        rp.code.scram.load("additive/dvb_energy").recover_from(15)


def test_burst_tail(rng):
    x = 0.01*(rng.standard_normal(4000) + 1j*rng.standard_normal(4000)).astype(np.complex64)
    x[1000:2010] += 1
    def run(tail, cuts):
        stage, stream, at, out = rp.sync.Burst(win=100, settle=8, tail=tail), None, 0, []
        for n in cuts:
            d = rp.Data(x[at:at + n], Fs=1e6, stream=stream, flush=at + n >= len(x))
            stream, at = d.stream, at + n
            out += [(b.meta.pos, len(b)) for b in d + stage]
        return out
    assert run(0, [4000])[0][0] == 1000
    (pos, n), = run(0, [4000])
    assert run(60, [4000]) == [(pos, n + 60)] and run(60, [999, 1, 1030, 1970]) == [(pos, n + 60)]
