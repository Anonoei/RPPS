"""Differential phase coding of symbols"""
import numpy as np
import pytest

import rpps as rp
from rpps.symbol import Differential


def hard(d):
    return np.asarray(d.data) < 0

def symbols_like(sym, ctx=None):
    d = rp.Data(b"\x00")
    return d.derive(np.asarray(sym, np.complex64), rp.Category.SYMBOL, rp.dtype.SYMBOLS, rp.base.Mod, {} if ctx is None else ctx)

@pytest.mark.parametrize("name", ["bpsk", "qpsk", "qpsk_axes", "8psk"])
def test_round_trip(name):
    rng = np.random.default_rng(0)
    c, diff = rp.symbol.load(name), Differential()
    bits = rng.integers(0, 2, c.bits_per_symbol*300).astype(bool)
    sym = rp.Data(bits) * c * diff
    assert np.allclose(np.abs(sym.data), 1, atol=1e-6)
    assert np.array_equal(hard(sym / diff / c), bits)

def test_dbpsk_is_a_phase_flip_per_one():
    diff, c = Differential(), rp.symbol.load("bpsk")
    bits = rp.Data(np.packbits(np.array([0, 1, 1, 0, 1, 0, 0, 0], dtype=np.uint8)))
    s = (bits * c * diff).data
    flips = np.sign((s[1:]*np.conj(s[:-1])).real) < 0
    assert flips.tolist() == [True, True, False, True, False, False, False]

def test_pi_over_4_dqpsk_moves_by_odd_multiples_of_45_degrees():
    rng = np.random.default_rng(1)
    c, diff = rp.symbol.load("qpsk"), Differential() # the points at 45, 135, 225, 315 degrees are the phase changes
    sym = (rp.Data(rng.integers(0, 256, 50).astype(np.uint8)) * c * diff).data
    step = np.degrees(np.angle(sym[1:]*np.conj(sym[:-1]))) % 360
    assert set(np.round(step).astype(int)) <= {45, 135, 225, 315}

def test_constant_phase_and_gain_cancel_after_the_first_symbol():
    rng = np.random.default_rng(2)
    c, diff = rp.symbol.load("qpsk"), Differential()
    bits = rng.integers(0, 2, 2*400).astype(bool)
    tx = rp.Data(bits) * c * diff
    rx = symbols_like(0.37*np.exp(1j*1.9)*tx.data)
    got = hard(rx / diff / c)
    assert np.array_equal(got[2:], bits[2:]) # the first symbol's reference is the phase 0 the transmitter started from

def test_joining_mid_stream_is_right_from_the_second_symbol():
    rng = np.random.default_rng(3)
    c, diff = rp.symbol.load("bpsk"), Differential()
    bits = rng.integers(0, 2, 200).astype(bool)
    tx = (rp.Data(bits) * c * diff).data
    got = hard(symbols_like(tx[57:]) / diff / c)
    assert np.array_equal(got[1:], bits[58:])

def test_any_block_cut():
    rng = np.random.default_rng(4)
    c, diff = rp.symbol.load("qpsk_axes"), Differential()
    bits = rng.integers(0, 2, 2*257).astype(bool)
    sym = (rp.Data(bits) * c).data
    ref = (symbols_like(sym) * diff).data
    for cuts in ([257], [100, 100, 57], [1]*30 + [227], [0, 5, 252]):
        ctx, outs, i = None, [], 0
        for b in cuts:
            r = symbols_like(sym[i:i + b], ctx) * diff
            ctx = dict(r.ctx)
            outs.append(r.data)
            i += b
        assert np.allclose(np.concatenate(outs), ref, atol=1e-5)
        ctx, outs, i = None, [], 0
        for b in cuts:
            r = symbols_like(ref[i:i + b], ctx) / diff
            ctx = dict(r.ctx)
            outs.append(r.data)
            i += b
        assert np.allclose(np.concatenate(outs), sym, atol=1e-5)

def test_soft_values_feed_a_decoder():
    """The product detector weights each symbol by its reliability: DQPSK into a K=7 Viterbi decoder at Eb/N0 7 dB decodes
    to about 1e-5 (dividing by the previous symbol gave 5e-3)"""
    rng = np.random.default_rng(5)
    c, v = rp.symbol.load("psk/qpsk_axes"), rp.code.load("conv/k7_133_171/1_2")
    m = rng.integers(0, 2, 40000).astype(bool)
    s = np.asarray((rp.Data(v.encoder.encode(m)) * c * Differential()).data)
    var = 10**(-7.0/10)
    y = (s*np.exp(0.4j) + np.sqrt(var/2)*(rng.standard_normal(len(s)) + 1j*rng.standard_normal(len(s)))).astype(np.complex64)
    out = v.decoder.decode(c.llr(np.asarray((symbols_like(y) / Differential()).data))).astype(bool)
    assert np.mean(out[100:39800] != m[100:39800]) < 3e-4

# ---- lag

@pytest.mark.parametrize("lag", [1, 3, 64])
def test_lag_codes_from_the_symbol_that_far_back(lag):
    rng = np.random.default_rng(6)
    c, diff = rp.symbol.load("qpsk"), Differential(lag=lag)
    bits = rng.integers(0, 2, 2*200).astype(bool)
    points = np.asarray((rp.Data(bits) * c).data).astype(np.complex128)
    ref = np.ones(len(points) + lag, complex)
    for n, p in enumerate(points):
        ref[n + lag] = ref[n]*p/abs(p)
    sent = rp.Data(bits) * c * diff
    assert np.allclose(sent.data, ref[lag:], atol=1e-5)
    rx = symbols_like(0.5*np.exp(2.1j)*np.asarray(sent.data))
    assert np.array_equal(hard(rx / diff / c)[2*lag:], bits[2*lag:]) # the first `lag` refer to the phase 0

@pytest.mark.parametrize("lag", [1, 2, 7, 300])
def test_lag_any_block_cut(lag):
    rng = np.random.default_rng(7)
    c, diff = rp.symbol.load("qpsk_axes"), Differential(lag=lag)
    sym = np.asarray((rp.Data(rng.integers(0, 2, 2*257).astype(bool)) * c).data)
    sent = np.asarray((symbols_like(sym) * diff).data)
    decoded = np.asarray((symbols_like(sent) / diff).data)
    assert np.allclose(decoded[lag:], sym[lag:], atol=1e-5)
    for cuts in ([100, 100, 57], [1]*30 + [227], [0, 5, 252], [256, 1]):
        for x, how, ref in ((sym, lambda d: d * diff, sent), (sent, lambda d: d / diff, decoded)):
            ctx, outs, i = None, [], 0
            for b in cuts:
                r = how(symbols_like(x[i:i + b], ctx))
                ctx = dict(r.ctx)
                outs.append(r.data)
                i += b
            assert np.allclose(np.concatenate(outs), ref, atol=1e-5)

def test_lag_as_a_profile_step():
    rx, tx, _ = rp.profile.steps._transform._symbol_differential("differential", {"symbol": "differential", "lag": 4}, rp.Rep.SYMBOLS, {})
    assert rx[0][1].lag == tx[0][1].lag == 4

@pytest.mark.parametrize("lag", [0, -1, 1.5])
def test_lag_is_a_count_of_symbols(lag):
    with pytest.raises(ValueError):
        Differential(lag=lag)

def test_switched_off_it_passes_the_symbols():
    x = np.exp(1j*np.arange(20)).astype(np.complex64)
    op = rp.symbol.Differential(lag=4, on=False)
    assert np.array_equal((rp.Data(x, sps=1) / op).data, x)
    op.control(on=True)
    assert np.allclose((rp.Data(x, sps=1) / op).data[4:], x[4:]*np.conj(x[:-4]))
