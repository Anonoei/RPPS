"""How a radio's gain is found, and a change while receiving noted (rpps.source.Device)"""
import types

import numpy as np
import pytest

import rpps as rp
from rpps.analysis.spectrum.boxes import Finder

@pytest.mark.parametrize("gain, goal, headroom", [("auto", "snr", 0.0), ("auto-clip", "clip", 6.0)])
def test_a_search_spans_bursts(gain, goal, headroom, monkeypatch):
    pysdrlib = pytest.importorskip("pysdrlib")
    sdr = pysdrlib.device("sim", realtime=False)
    sdr.open()
    try:
        said = {}
        monkeypatch.setattr(sdr, "find_gain", lambda **kw: said.update(kw))
        next(iter(rp.source.Device(sdr, cf=1e8, Fs=1e6, rx_gain=gain)(4096)))
        assert said == {"goal": goal, "count": 100_000, "headroom_db": headroom}
    finally:
        sdr.close()

@pytest.mark.parametrize("gain, how", [("track", {"seconds": 0.1}), ("track-clip", {"seconds": 0.1, "headroom_db": 6.0})])
def test_tracking_searches_as_auto_does(gain, how, monkeypatch):
    pysdrlib = pytest.importorskip("pysdrlib")
    sdr = pysdrlib.device("sim", realtime=False)
    sdr.open()
    try:
        said = []
        monkeypatch.setattr(sdr, "set_rx_gain_mode", lambda mode, **kw: said.append((mode, kw)))
        next(iter(rp.source.Device(sdr, cf=1e8, Fs=1e6, rx_gain=gain)(4096)))
        assert said == [(gain, how)]
    finally:
        sdr.close()

@pytest.mark.parametrize("said, hz", [("auto", 0.6e6), (7e5, 7e5), (None, None)])
def test_the_lo_is_moved_off_when_asked(said, hz, monkeypatch):
    pysdrlib = pytest.importorskip("pysdrlib")
    sdr = pysdrlib.device("sim", realtime=False)
    sdr.open()
    try:
        moved = []
        monkeypatch.setattr(sdr, "set_rx_lo_offset", moved.append, raising=False)
        next(iter(rp.source.Device(sdr, cf=1e8, Fs=1e6, lo_offset=said)(4096)))
        assert moved == ([] if hz is None else [hz])
    finally:
        sdr.close()

def test_a_new_floor_keeps_what_was_found():
    rng = np.random.default_rng(0)
    n = 1 << 18
    x = (rng.standard_normal(n) + 1j*rng.standard_normal(n)).astype(np.complex64)
    x += 4*np.exp(2j*np.pi*0.2*np.arange(n))*(1 + 0.5*rng.standard_normal(n)).astype(np.float32)
    f = Finder(1e6, nfft=1024, frames=64, hold=0.0)
    f.step(x[:n//2])
    before = f.survey
    f.refloor()
    assert f.survey is before and f.step(np.zeros(0, np.complex64)) is None # (nothing held until new samples)
    louder = f.step(10*x[n//2:])
    assert louder is not None and not [s for s in louder if s.width > 0.9e6]
