"""The shipped definitions unselected (rp.select_paths without "builtin"): the searches try one's own and what those use,
and everything still loads by name"""
import json

import numpy as np
import pytest

import rpps as rp
from rpps import _config
from rpps.analysis.chain import Chain
from rpps.ui.workbench import Workbench, profiles
from tests.support.signals import rrc_psk

FRONT = {"params": {"sps": {"default": 4}}, "steps": [
    {"wave": "shape", "pulse": "rrc/0p35", "sps": {"param": "sps"}}, {"sync": "timing"},
    {"sync": "carrier", "constellation": "qpsk"}, {"symbol": "constellation", "name": "qpsk"}]}

@pytest.fixture
def mine(tmp_path):
    """A folder with one profile made of shipped definitions, the only one selected"""
    (tmp_path/"profile"/"test").mkdir(parents=True)
    (tmp_path/"profile"/"test"/"front.json").write_text(json.dumps(FRONT))
    rp.add_config_path(tmp_path, "mine")
    rp.select_paths(["mine"])
    yield tmp_path
    rp.select_paths(None)
    _config.remove_config_path(tmp_path)

def signal(rng, offset=0.05):
    x = rrc_psk(160000, 4)*np.exp(2j*np.pi*offset*np.arange(160000))
    return (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def test_the_search_tries_ones_own_and_what_it_uses(mine, rng):
    assert _config.ls("profile", blind=True) == {"test": ["front"]}
    x = signal(rng)
    found, = rp.analysis.identify.signals(rp.source.Memory(x, Fs=1e6), seconds=len(x)/1e6)
    assert found.det.mod == "qpsk" and found.det.baud == pytest.approx(250e3, rel=0.01)

def test_the_workbench_opens_it_and_searches(mine, rng, tmp_path):
    signal(rng, 0.0)[:80000].tofile(tmp_path/"q.cf32")
    assert "test/front" in profiles()
    with Workbench(tmp_path/"q.cf32", fs=1e6, sps=4) as w:
        w.start_from("test/front")
        assert w.layers[-1]["rep"] == "bits" and len(w.layers[-1]["data"]) > 30000
        w.search()

def test_bits_are_searched(mine, rng):
    with Chain(rng.integers(0, 2, 20000).astype(np.uint8), "bits") as c:
        c.build()

def test_the_monitors_processes_search_as_this_one_does(mine, tmp_path, monkeypatch):
    """Set in code, not by the environment: they are told"""
    monkeypatch.delenv("RPPS_SELECT_PATHS", raising=False)
    rp.use_shipped(False)
    try:
        mon = rp.analysis.Monitor(1e6, tmp_path/"run", jobs=1)
        try:
            theirs = mon.identifier.pool.submit(_config.state).result(timeout=120)
        finally:
            mon.close()
        assert theirs == _config.state()
    finally:
        rp.use_shipped(True)
