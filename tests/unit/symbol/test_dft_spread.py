"""DFT spreading (transform precoding)"""
import json

import numpy as np
import pytest

import rpps as rp
from rpps.base import Mod
from rpps.base.types import Rep


def syms(rng, n):
    return np.asarray((rp.Data(rng.integers(0, 2, 2*n).astype(bool)) * rp.symbol.load("qpsk")).data, np.complex64)

def data(x, ctx=None, weights=None):
    kw = {} if ctx is None else {"ctx": ctx}
    d = rp.Data(x, **kw).derive(x, rp.Category.SYMBOL, rp.dtype.SYMBOLS, Mod, rep=Rep.SYMBOLS)
    if ctx is not None:
        d = d.derive(d.data, rp.Category.SYMBOL, rp.dtype.SYMBOLS, Mod, ctx, rep=Rep.SYMBOLS)
    d.weights = weights
    return d

def test_round_trip_and_unit_power(rng):
    op = rp.symbol.DFTSpread(48)
    x = syms(rng, 48*20)
    y = data(x) * op
    assert np.isclose(np.mean(np.abs(y.data)**2), 1, atol=0.05)
    assert np.allclose(y.data[:48], np.fft.fft(x[:48])/np.sqrt(48), atol=1e-5)
    assert np.allclose((y / op).data, x, atol=1e-5)

@pytest.mark.parametrize("size", [1, 7, 48, 100])
def test_any_block_cut(size, rng):
    op = rp.symbol.DFTSpread(12)
    x = syms(rng, 12*40)
    weights = rng.uniform(0.1, 2, len(x)).astype(np.float32)
    whole = data(x, weights=weights) / op
    out, w, ctx = [], [], None
    for i in range(0, len(x), size):
        o = data(x[i:i + size], ctx, weights[i:i + size]) / op
        ctx = o.ctx
        out.append(o.data)
        if o.weights is not None:
            w.append(o.weights)
    assert np.allclose(np.concatenate(out), whole.data, atol=1e-5)
    assert np.allclose(np.concatenate(w), whole.weights, atol=1e-5)

def test_a_blocks_weight_is_the_harmonic_mean(rng):
    op = rp.symbol.DFTSpread(4)
    out = data(syms(rng, 8), weights=np.array([1, 1, 1, 1, 2, 2, 0.5, 0.5], np.float32)) / op
    assert np.allclose(out.weights, [1]*4 + [4/5]*4)

def test_a_profile_precodes_its_ofdm(config_layer, tmp_path):
    """The OFDM template with its data cells spread: it loops back, and its envelope peaks less"""
    base = rp._config.read(rp._config.find("profile", "template/ofdm_burst"))
    cells = rp.symbol.load_map("template/ofdm_burst").data_per_symbol
    steps = [dict(s) for s in base["steps"]]
    at = next(i for i, s in enumerate(steps) if s.get("symbol") == "carriers")
    steps.insert(at + 1, {"symbol": "dft", "size": cells})
    d = tmp_path/"profile"/"mine"
    d.mkdir(parents=True)
    (d/"scfdma.json").write_text(json.dumps({**{k: v for k, v in base.items() if k != "base"}, "steps": steps}))
    config_layer(tmp_path)
    got = rp.profile.check("mine/scfdma", loopback=True)
    assert got.ok, str(got)
    assert got.loopback["messages"] == {"pdu": (1, 1)}

def test_spread_ofdm_peaks_less(rng):
    cells = rp.symbol.load_map("template/ofdm_burst").data_per_symbol
    carriers = rp.symbol.Carriers("template/ofdm_burst")
    x = syms(rng, cells*200)
    def papr(values):
        t = np.fft.ifft(values.reshape(-1, 64), axis=1)
        p = np.abs(t)**2
        return np.percentile(p.max(axis=1)/p.mean(axis=1), 99)
    plain = (data(x) * carriers).data[-64*100:]
    spread = (data(x) * rp.symbol.DFTSpread(cells) * rp.symbol.Carriers("template/ofdm_burst")).data[-64*100:]
    assert papr(spread) < papr(plain)
