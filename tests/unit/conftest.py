import os

os.environ.setdefault("MPLBACKEND", "Agg")
# Each xdist worker is one process: BLAS and RPPS's own pools stay at one thread, so `-n auto` doesn't oversubscribe
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RPPS_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pytest

import rpps as rp
from rpps import _accel, _config

_config.current.STRICT = True # A loader or step builder reading a key its declaration lacks fails the test

def pytest_xdist_auto_num_workers(config):
    """`-n auto`: half the cores, so the machine stays usable while the suite runs; every core on CI (where `CI` is set,
    as GitHub does). RPPS_TEST_WORKERS chooses"""
    n = os.environ.get("RPPS_TEST_WORKERS")
    cores = os.cpu_count() or 2
    return int(n) if n else cores if os.environ.get("CI") else max(1, cores//2)

@pytest.hookimpl(trylast=True) # (after -m and -k have chosen)
def pytest_collection_modifyitems(config, items):
    """RPPS_TEST_SHARD=1/2: every second test from the first, so CI's jobs share a run without timings to keep"""
    if not (shard := os.environ.get("RPPS_TEST_SHARD")):
        return
    k, n = map(int, shard.split("/"))
    mine = items[k - 1::n]
    config.hook.pytest_deselected(items=[x for i, x in enumerate(items) if i % n != k - 1])
    items[:] = mine

@pytest.fixture
def rng():
    return np.random.default_rng(1234)

@pytest.fixture(autouse=True)
def _process_state():
    """A test leaves the config layers and the kernel switch as it found them (restored here, and the test fails)"""
    extra, native, blind = list(_config.current._EXTRA), _accel.native, _config.current._BLIND
    yield
    left = [name for name, same in (("rpps._config.current._EXTRA", _config.current._EXTRA == extra), ("rpps._accel.native", _accel.native is native),
                                    ("rpps._config.current._BLIND", _config.current._BLIND == blind)) if not same]
    _config.current._EXTRA[:], _accel.native, _config.current._BLIND = extra, native, blind
    assert not left, f"the test left {' and '.join(left)} changed"

@pytest.fixture
def config_layer(_process_state):
    """config_layer(path): search `path` before the shipped definitions, for this test only"""
    extra = list(_config.current._EXTRA)
    yield rp.add_config_path
    _config.current._EXTRA[:] = extra

@pytest.fixture
def without_shipped(tmp_path_factory, monkeypatch):
    """No definitions at all: the shipped ones off (rp.use_shipped) and one empty folder searched, here and in processes
    started. -> the folder"""
    empty = tmp_path_factory.mktemp("no_definitions")
    shipped = _config.current._SHIPPED
    monkeypatch.setenv("RPPS_CONFIG_SHIPPED", "0")
    monkeypatch.setenv("RPPS_CONFIG", str(empty))
    rp.use_shipped(False)
    rp.add_config_path(empty)
    yield empty
    _config.remove_config_path(empty)
    rp.use_shipped(shipped)

os.environ.setdefault("RPPS_CONFIG_CACHE", "0") # (nor on a snapshot it built)
