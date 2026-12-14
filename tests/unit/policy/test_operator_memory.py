"""No operator holds many times its block while it works on it: every stage that builds without arguments, by its peak
allocation over a block. A ratchet: those over LIMIT are listed at about what they hold today; lower one when it is mended
(rpps.base.pieces), add none"""
import importlib
import pkgutil
import tracemalloc

import numpy as np
import pytest

import rpps as rp

pytestmark = pytest.mark.skipif(rp._accel.native is None, reason="the Python references are not held to this")

LIMIT = 4.0 # times the block's bytes (complex64)
KNOWN = {"sync.acquire.Acquire": 60, # (a workspace of its own, not the block's)
         "sync.agc.AGC": 8, "sync.agc.PeakAGC": 8, "sync.loops.agc.PeakAGC": 6, "sync.runs.RunTiming": 10,
         "sync.startstop.StartStop": 5, "wave.analog.SSBDemod": 7, "wave.fm.FM": 7, "wave.ofdm.OFDMTx": 9,
         "wave.vestigial.VSB": 17, "wave.vestigial.VSBMatched": 7}

for _m in pkgutil.walk_packages(rp.__path__, "rpps."):
    if not (_m.name.startswith("rpps.ui") or _m.name.endswith("__main__") or "_native" in _m.name):
        importlib.import_module(_m.name)

def _stages(cls=rp.Stage):
    for sub in cls.__subclasses__():
        yield sub
        yield from _stages(sub)

def _buildable():
    out = {}
    for c in _stages():
        if c.__module__.startswith("rpps."):
            try:
                c()
            except Exception: # (it wants arguments)
                continue
            out[f"{c.__module__.removeprefix('rpps.')}.{c.__name__}"] = c
    return dict(sorted(out.items()))

STAGES = _buildable()

def _x(n):
    rng = np.random.default_rng(0)
    return (rng.standard_normal(n) + 1j*rng.standard_normal(n)).astype(np.complex64)

@pytest.mark.parametrize("name", STAGES)
def test_an_operator_holds_little_more_than_its_block(name, monkeypatch):
    monkeypatch.setattr(rp.base.settings.memory, "CHUNK", 1 << 12)
    x, op = _x(1 << 17), STAGES[name]()
    try:
        rp.Data(x[:4096], Fs=1e6, sps=4) + op
    except Exception:
        pytest.skip("does not take plain samples")
    tracemalloc.start()
    try:
        rp.Data(x, Fs=1e6, sps=4, flush=True) + op
        peak = tracemalloc.get_traced_memory()[1]/x.nbytes
    finally:
        tracemalloc.stop()
    assert peak <= KNOWN.get(name, LIMIT), f"{name} held {peak:.1f} times its block"

def test_the_known_are_operators_still():
    assert set(KNOWN) <= set(STAGES)
