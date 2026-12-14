"""Operators work a long block in pieces (rpps.base.pieces): the same values, without full-length temporaries"""
import tracemalloc

import numpy as np
import pytest

import rpps as rp

OPS = {"fir": lambda: rp.signal.filters.low_pass(31, 2e5, fs=1e6), "fm": lambda: rp.wave.FMDemod(gain=0.5)}

def _x(n):
    rng = np.random.default_rng(0)
    return (rng.standard_normal(n) + 1j*rng.standard_normal(n)).astype(np.complex64)

def _run(op, x):
    return (rp.Data(x, Fs=1e6, sps=4, flush=True) + op).data

@pytest.mark.parametrize("name", OPS)
def test_pieces_give_the_same_values(name, monkeypatch):
    x = _x(10000)
    want = _run(OPS[name](), x)
    monkeypatch.setattr(rp.base.settings.memory, "CHUNK", 997)
    np.testing.assert_array_equal(_run(OPS[name](), x), want)

@pytest.mark.parametrize("name", OPS)
def test_a_long_block_is_not_copied_whole_several_times(name, monkeypatch):
    if name == "fir" and rp._accel.native is None:
        pytest.skip("without the kernels the filter is FFT blocks, not worked in pieces (their rounding differs)")
    monkeypatch.setattr(rp.base.settings.memory, "CHUNK", 1 << 14)
    x, op = _x(1 << 21), OPS[name]()
    _run(op, x[:64]) # (what is made once)
    tracemalloc.start()
    try:
        _run(op, x)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2.5*x.nbytes, f"{peak/x.nbytes:.1f} times the input"
