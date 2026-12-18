"""Large allocations of a known size fail before they are made (rpps._memory)"""
import gc
import weakref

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

def test_as_many_processes_as_memory_holds(monkeypatch):
    monkeypatch.delenv("RPPS_MAX_MEMORY", raising=False)
    monkeypatch.setattr(_memory, "available", lambda: 10_000)
    assert [_memory.fits(6, each) for each in (1000, 3000, 50_000)] == [6, 3, 1]
    monkeypatch.setattr(_memory, "available", lambda: None)
    assert _memory.fits(6, 3000) == 6
    monkeypatch.setenv("RPPS_MAX_MEMORY", "2K")
    assert _memory.fits(6, 1000) == 2
    monkeypatch.setenv("RPPS_MAX_MEMORY", "0")
    assert _memory.fits(6, 1000) == 6

def test_whether_memory_holds_more(monkeypatch):
    monkeypatch.delenv("RPPS_MAX_MEMORY", raising=False)
    monkeypatch.setattr(_memory, "available", lambda: 1000)
    assert _memory.holds(500, coming=100, spare=400) and not _memory.holds(501, coming=100, spare=400)
    monkeypatch.setenv("RPPS_MAX_MEMORY", "2K")
    assert _memory.holds(1048, used=1000) and not _memory.holds(1049, used=1000)
    monkeypatch.setenv("RPPS_MAX_MEMORY", "0")
    assert _memory.holds(2**60)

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

@pytest.fixture
def codes(monkeypatch):
    """An empty code cache and a clock of its own"""
    from rpps.code import coding
    monkeypatch.setattr(coding, "_CODES", type(coding._CODES)())
    monkeypatch.setattr(coding, "_ALIVE", type(coding._ALIVE)())
    now = [0.0]
    monkeypatch.setattr(coding.time, "monotonic", lambda: now[0])
    return coding, now

A, B, C = "block/rs/204_188", "conv/k7_171_133/1_2", "conv/k7_171_133/3_4"

def test_loaded_codes_age_off_by_last_use(codes, monkeypatch):
    coding, _ = codes
    monkeypatch.setattr(rp.code.settings.coding, "KEPT", 2)
    first = coding.cached(A)
    coding.cached(B)
    assert coding.cached(A) is first # (used: now the newest)
    coding.cached(C)
    assert list(coding._CODES) == [A, C]

def test_loaded_codes_unused_for_a_while_are_dropped(codes, monkeypatch):
    coding, now = codes
    monkeypatch.setattr(rp.code.settings.coding, "IDLE", 60.0)
    held = coding.cached(A)
    gone = weakref.ref(coding.cached(B))
    now[0] = 50.0
    coding.cached(B)
    now[0] = 100.0
    coding.cached(C)
    assert list(coding._CODES) == [B, C] # (A: 100 s unused, B: 50)
    assert coding.cached(A) is held # (dropped but still held: the same one, not a second copy)
    now[0] = 200.0
    coding.cached(C)
    gc.collect()
    assert list(coding._CODES) == [C] and gone() is None # (nothing held B: it was freed)

def test_release_is_not_run_too_often(monkeypatch):
    now, calls = [100.0], []
    monkeypatch.setattr(_memory, "_trimmed", None)
    monkeypatch.setattr(_memory.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(_memory.sys, "platform", "linux")
    monkeypatch.setattr(_memory.ctypes, "CDLL", lambda name: type("C", (), {"malloc_trim": lambda self, n: calls.append(n)})())
    _memory.release()
    _memory.release()
    now[0] += rp.base.settings.memory.TRIM
    _memory.release()
    assert len(calls) == 2
