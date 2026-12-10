"""SignalID.symbol_steps: the profile steps from a capture's samples to a signal's symbols"""
import numpy as np
import pytest

import rpps as rp

@pytest.mark.parametrize("mod, up", [("bpsk", 1), ("qpsk", 8), ("16qam", 1)])
def test_the_steps_give_the_symbols(mod, up):
    rng = np.random.default_rng(4)
    c = rp.symbol.load_or_generate(mod)
    send = rp.profile.Profile("t", {"steps": [{"wave": "shape", "pulse": "rrc/0p35", "sps": 4},
                                              {"symbol": "constellation", "name": mod}]}).tx()
    x = np.asarray(send(rp.Data(rng.integers(0, 2, c.bits_per_symbol*30000).astype(bool), sps=1, flush=True)).data)
    x = 0.5*x/np.sqrt(np.mean(np.abs(x)**2))
    Fs = 4e6
    if up > 1: # (the same signal narrow in a wide capture)
        X, wide = np.fft.fft(x), np.zeros(up*len(x), complex)
        half = len(x)//2
        wide[:half], wide[half - len(x):] = X[:half], X[half:]
        x, Fs = np.fft.ifft(wide)*up, Fs*up
    x = x*np.exp(2j*np.pi*(5.3e6 if up > 1 else 800.0)/Fs*np.arange(len(x)))
    x = (x + 0.01*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    signal = max(rp.analysis.identify.signals(rp.source.Memory(x, Fs=Fs), blind=False), key=lambda s: s.signal.width)
    steps, sps, why = signal.symbol_steps()
    assert why is None and signal.det.mod == mod, signal.text()
    assert abs(sps - 4*up) < 0.01 and any(s.get("signal") == "resample" for s in steps) == (up > 1)
    y = np.asarray(rp.profile.Profile("t", {"steps": steps}).rx()(rp.Data(x, Fs=Fs, sps=sps, flush=True)).data)[3000:-100]
    points = np.asarray(c.points)/np.sqrt(np.mean(np.abs(c.points)**2))
    y = y/np.sqrt(np.mean(np.abs(y)**2))
    assert len(y) > 10000 and np.mean(np.min(np.abs(y[:, None] - points[None])**2, axis=1)) < 0.02

def test_without_a_linear_modulation_it_says_why():
    steps, sps, why = rp.analysis.identify.SignalID().symbol_steps()
    assert steps is None and sps is None and "no linear modulation" in why
