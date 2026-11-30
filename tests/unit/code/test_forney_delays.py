"""The Forney interleaver with any delay per branch ("delays")"""
import numpy as np
import pytest

import rpps as rp
from support.blocks import cuts

DELAYS = [5, 0, 3, 3, 11]

def make(delays=DELAYS, symbol=8):
    return rp.code.init("f", {"base": "interleave", "type": "forney", "delays": delays, "symbol": symbol})

def by_hand(sym, delays):
    """Symbol n is on branch n % I; a branch delays its own symbols"""
    I = len(delays)
    out = np.zeros_like(sym)
    for n in range(len(sym)):
        m = n - delays[n % I]*I
        if m >= 0:
            out[n] = sym[m]
    return out

def test_delays_are_each_branches_own(rng):
    il = make()
    x = rng.integers(0, 256, 5*60)
    y = il.encoder.encode(x, symbols=True)
    assert np.array_equal(y, by_hand(x, DELAYS))
    assert np.array_equal(il.decoder.decode(y, symbols=True), by_hand(y, [11 - d for d in DELAYS]))

def test_together_a_constant_delay(rng):
    il = make().encoder
    assert il.delay == 11*5
    x = rng.integers(0, 256, 5*80)
    z = il.decode(il.encode(x, symbols=True), symbols=True)
    assert np.array_equal(z[il.delay:], x[:-il.delay]) and not z[:il.delay].any()

def test_forneys_own_increments_are_delays(rng):
    a = rp.code.load("interleave/forney/12_17")
    b = make([17*j for j in range(12)])
    x = rng.integers(0, 2, 8*12*300).astype(bool)
    assert np.array_equal(a.encoder.encode(x), b.encoder.encode(x))
    assert np.array_equal(a.decoder.decode(x), b.decoder.decode(x))
    assert b.encoder.delay == a.encoder.delay

@pytest.mark.parametrize("symbol", [1, 8])
def test_operator_any_block_cut(rng, symbol):
    il = make(symbol=symbol)
    n = 5000*symbol
    x = rng.integers(0, 2, n).astype(bool)
    llr = rng.standard_normal(n)
    for decode, data in ((False, x), (True, x), (True, llr)):
        ref = il.decoder.decode(data) if decode else il.encoder.encode(data)
        for cut in (*cuts(n), [0, 3, n - 3]):
            ctx, out, i = {}, [], 0
            for b in cut:
                part = data[i:i + b]
                if part.dtype.kind == "f":
                    d = rp.Data(np.zeros(1, bool)).derive(part, rp.Category.SYMBOL, rp.dtype.LLR, rp.base.Mod, ctx, rep=rp.Rep.CHANNEL)
                else:
                    d = rp.Data(np.zeros(1, bool))
                    d = d.derive(part, d.CAT, d.DT, type(d), ctx)
                r = d/il if decode else d*il
                ctx, i = dict(r.ctx), i + b
                out.append(np.asarray(r.data))
            assert np.array_equal(np.concatenate(out), ref), (decode, cut[:3])

@pytest.mark.parametrize("extra", [{"I": 5}, {"M": 2}])
def test_delays_or_increments(extra):
    with pytest.raises(ValueError, match="not both"):
        rp.code.init("f", {"base": "interleave", "type": "forney", "delays": DELAYS, **extra})
    with pytest.raises(ValueError, match="0 or more"):
        make([1, -1])

@pytest.mark.parametrize("symbol", [63, 126])
def test_symbols_wider_than_an_integer_move_whole(rng, symbol):
    il = make(symbol=symbol)
    bits = rng.integers(0, 2, 5*30*symbol).astype(bool)
    sent = np.asarray(il.encoder.encode(bits))
    want = np.stack([by_hand(column, DELAYS) for column in bits.reshape(-1, symbol).T], axis=1)
    assert sent.dtype == bool and np.array_equal(sent.reshape(-1, symbol), want)
    back = np.asarray(il.decoder.decode(sent))
    assert np.array_equal(back[il.encoder.delay*symbol:], bits[:-il.encoder.delay*symbol])
