"""OFDM: carriers (symbol), IFFT and prefix (wave) and the pilot equalizer (sync)"""
import numpy as np
import pytest

import rpps as rp


def layout(pilots=(-21, -7, 7, 21)):
    """64 carriers, 52 used, the pilots' sign alternating from one OFDM symbol to the next (a resource map made inline)"""
    return {"n_fft": 64, "cp": 16, "carriers": {"from": -26, "to": 26}, "null": [0], "period": 2,
            "cells": [{"role": "pilot", "carriers": list(pilots), "value": 1, "where": "l % 2 == 0"},
                      {"role": "pilot", "carriers": list(pilots), "value": -1, "where": "l % 2 == 1"}]}

# --- OFDM: carriers (symbol) + IFFT/prefix (wave) + pilot equalizer (sync) ---
def bits_for_ofdm(rng, mod, n_ofdm, carriers):
    return rng.integers(0, 2, mod.bits_per_symbol*carriers.data_per_symbol*n_ofdm).astype(bool)

def ofdm_tx(bits, qam, carriers):
    return rp.Data(bits) * qam * carriers + rp.wave.OFDMTx(64, 16)

def ofdm_rx(wave, qam, carriers):
    return (wave + rp.wave.OFDMRx(64, 16) + rp.sync.PilotEqualizer(carriers)) / carriers / qam

def test_ofdm_round_trip(rng):
    carriers, qam = rp.symbol.Carriers(layout()), rp.symbol.QAM(16)
    bits = bits_for_ofdm(rng, qam, 20, carriers)
    wave = ofdm_tx(bits, qam, carriers)
    assert len(wave) == 20*80 and wave.REP == rp.Rep.SAMPLES
    fft = wave + rp.wave.OFDMRx(64, 16)
    assert fft.REP == rp.Rep.SYMBOLS and len(fft) == 20*64
    assert np.array_equal(ofdm_rx(wave, qam, carriers).bits(), bits)

def test_ofdm_equalizes_mild_multipath_and_a_phase_offset(rng):
    carriers, qam = rp.symbol.Carriers(layout()), rp.symbol.QAM(16)
    bits = bits_for_ofdm(rng, qam, 60, carriers)
    wave = ofdm_tx(bits, qam, carriers)
    rx = wave + rp.signal.channel.Multipath([1.0, 0.3j, -0.15], [0, 1, 2]) + rp.signal.channel.PhaseOffset(0.8) + rp.signal.channel.AWGN(35, power=None, seed=2)
    assert np.mean(ofdm_rx(rx, qam, carriers).bits() != bits) < 0.01

def test_ofdm_with_more_pilots_handles_a_longer_delay_spread(rng):
    # The channel changes faster across carriers the longer its echoes: the pilots have to sample it often enough
    pilots = tuple(k for k in range(-24, 25, 3) if k != 0)
    carriers, qam = rp.symbol.Carriers(layout(pilots)), rp.symbol.QAM(16)
    bits = bits_for_ofdm(rng, qam, 60, carriers)
    wave = ofdm_tx(bits, qam, carriers)
    rx = wave + rp.signal.channel.Multipath([1.0, 0.5j, -0.3], [0, 3, 9]) + rp.signal.channel.AWGN(35, power=None, seed=2)
    assert np.mean(ofdm_rx(rx, qam, carriers).bits() != bits) < 0.02

def test_ofdm_streams_in_chunks(rng):
    """Any cut of the transmit symbols and of the received samples gives the same output (the equalizer finds the pilots'
    sign from the stream position)"""
    carriers, qam = rp.symbol.Carriers(layout()), rp.symbol.QAM(4)
    bits = bits_for_ofdm(rng, qam, 12, carriers)
    syms = (rp.Data(bits) * qam).data
    whole = (rp.Data(syms, flush=True, sps=1) * carriers + rp.wave.OFDMTx(64, 16)).data
    ctx, s, outs = None, None, []
    tx = rp.wave.OFDMTx(64, 16)
    for a, b in ((0, 100), (100, 101), (101, 300), (300, len(syms))):
        d = rp.Data(syms[a:b], ctx=ctx, sps=1, stream=s)
        s = d.stream
        out = d * carriers
        ctx = out.ctx
        outs.append((out + tx).data)
    assert np.allclose(np.concatenate(outs), whole, atol=1e-6)
    rx, eq, s, got = rp.wave.OFDMRx(64, 16), rp.sync.PilotEqualizer(carriers), None, []
    for a, b in ((0, 77), (77, 78), (78, 500), (500, len(whole))):
        d = rp.Data(whole[a:b], stream=s)
        s = d.stream
        got.append((d + rx + eq).data)
    ref = (rp.Data(whole) + rp.wave.OFDMRx(64, 16) + rp.sync.PilotEqualizer(carriers)).data
    assert np.allclose(np.concatenate(got), ref, atol=1e-5)

# --- a signed repetition (a covered training symbol) ---
COVER = [1, -1, 1, 1, -1, -1, -1]

def covered(**more):
    return {"n_fft": 64, "cp": 8, "cps": [48], "covers": [{"block": 16, "signs": COVER}], "carriers": {"from": -28, "to": 28},
            "null": [0], "head": 3, "period": 1,
            "cells": [{"role": "reserved", "symbols": 0, "carriers": list(range(-28, 0, 4)) + list(range(4, 29, 4)), "value": 1, **more}]}

def test_a_cover_signs_the_repeated_blocks_and_is_taken_off(rng):
    m = rp.symbol.load_map(covered())
    tx = rp.wave.OFDMTx(**m.timing())
    grids = np.stack([m.grid(0)] + [rng.standard_normal(64) + 0j for _ in range(2)]).astype(np.complex64)
    x = np.asarray((rp.Data(grids.reshape(-1), Fs=1.0) + tx).data)
    assert len(x) == 112 + 72 + 72
    blocks = x[:112].reshape(7, 16)
    assert np.allclose(blocks, np.array(COVER)[:, None]*blocks[0], atol=1e-5) # the sixteen samples repeat, signed
    assert np.allclose(x[:112], m.waveform(0), atol=1e-6)
    back = np.asarray((rp.Data(x, Fs=1.0) + rp.wave.OFDMRx(**m.timing())).data).reshape(3, 64)
    assert np.allclose(back, grids, atol=1e-5) # (the carrier values come back, the signs off)

def test_a_covered_symbol_does_not_depend_on_how_the_input_is_cut(rng):
    m = rp.symbol.load_map(covered())
    grids = np.stack([m.grid(0)] + [rng.standard_normal(64) + 0j for _ in range(3)]).astype(np.complex64)
    vals = grids.reshape(-1)
    whole = np.asarray((rp.Data(vals, Fs=1.0) + rp.wave.OFDMTx(**m.timing())).data)
    tx, s, outs = rp.wave.OFDMTx(**m.timing()), None, []
    for a, b in ((0, 40), (40, 41), (41, 100), (100, len(vals))):
        d = rp.Data(vals[a:b], Fs=1.0, stream=s)
        s = d.stream
        outs.append(np.asarray((d + tx).data))
    assert np.allclose(np.concatenate(outs), whole, atol=1e-6)
    rx, s, got = rp.wave.OFDMRx(**m.timing(), back=3), None, []
    for a, b in ((0, 60), (60, 61), (61, 150), (150, len(whole))):
        d = rp.Data(whole[a:b], Fs=1.0, stream=s)
        s = d.stream
        got.append(np.asarray((d + rx).data))
    ref = np.asarray((rp.Data(whole, Fs=1.0) + rp.wave.OFDMRx(**m.timing(), back=3)).data)
    assert np.allclose(np.concatenate(got), ref, atol=1e-5)

def test_a_cover_must_fit_its_symbol():
    import pytest

    from rpps.errors import ConfigError
    with pytest.raises(ConfigError):
        rp.symbol.load_map({**covered(), "covers": [{"block": 16, "signs": [1, -1, 1]}]})
    with pytest.raises(ConfigError):
        rp.symbol.load_map({**covered(), "cps": [], "covers": [{"block": 16, "signs": COVER}]})


@pytest.mark.parametrize("kw", [{}, {"cps": (20, 16), "frame": 3}, {"frame": 2, "gap": 7}, {"shift": 0.5}],
                         ids=["plain", "own_prefixes", "gap", "shift"])
def test_several_channels_are_transformed_each_alone(kw):
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((64*7, 3)) + 1j*rng.standard_normal((64*7, 3))).astype(np.complex64)
    one = lambda v: np.asarray((rp.Data(v, Fs=1.0, flush=True) + rp.wave.OFDMTx(64, 16, **kw)).data)
    np.testing.assert_allclose(one(x), np.stack([one(x[:, c].copy()) for c in range(3)], axis=1), atol=1e-6)
