"""Large allocations of a known size fail before they are made (rpps._memory)"""
import numpy as np
import pytest

import rpps as rp
from rpps import _memory
from rpps.errors import OutOfMemory

@pytest.fixture
def budget(monkeypatch):
    monkeypatch.setattr(rp.base.settings.memory, "FLOOR", 0)
    monkeypatch.setenv("RPPS_MAX_MEMORY", "1K")

def test_need(budget, monkeypatch):
    _memory.need(1024, "this", "do less")
    with pytest.raises(OutOfMemory, match="do less"):
        _memory.need(1025, "this", "do less")
    assert issubclass(OutOfMemory, MemoryError)
    monkeypatch.setenv("RPPS_MAX_MEMORY", "0")
    _memory.need(2**60, "this", "do less")
    monkeypatch.setenv("RPPS_MAX_MEMORY", "much")
    with pytest.raises(ValueError, match="RPPS_MAX_MEMORY"):
        _memory.need(1, "this", "do less")

def test_small_sizes_are_not_looked_at(monkeypatch):
    monkeypatch.setattr(_memory, "available", lambda: pytest.fail("looked"))
    _memory.need(1024, "this", "do less")

def test_sources_check(budget, tmp_path):
    path = tmp_path/"x.cf32"
    np.zeros(1000, np.complex64).tofile(path)
    src = rp.source.File("cf32", path)
    with pytest.raises(OutOfMemory, match="read in blocks"):
        src.peek(1000)
    assert len(src.peek(100)) == 100
    with pytest.raises(OutOfMemory, match="read in blocks"):
        src.read(1000)
    with pytest.raises(OutOfMemory, match="collect"):
        src(64).collect()
    with pytest.raises(OutOfMemory, match="record to a file"):
        rp.source.Memory.capture(src, 1000)

def test_available_is_what_the_tightest_limit_leaves(tmp_path):
    assert _memory.available() is None or _memory.available() > 0
    own = tmp_path/"cgroup"
    own.write_text("0::/a/b\n")
    for g, limit, used in (("a", "1000", "300"), ("a/b", "max", "200")):
        d = tmp_path/g
        d.mkdir()
        (d/"memory.max").write_text(limit + "\n")
        (d/"memory.current").write_text(used + "\n")
        (d/"memory.stat").write_text("inactive_file 100\n")
    assert _memory._cgroup(tmp_path, own) == 800
