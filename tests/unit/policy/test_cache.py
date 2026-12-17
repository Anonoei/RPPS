"""Caches have a size in bytes, and a full one does not push out what it is asked for next (rpps._cache)"""
import ast
import threading
from pathlib import Path

import numpy as np
import pytest

import rpps
from rpps import _cache, _memory
from rpps.base import settings

SRC = Path(rpps.__file__).resolve().parent
# Count-bounded `lru_cache`s that remain: what they hold is a number or a short name, a lookup on a hot path
SCALAR = {"sync/pattern_search.py", "math/prob.py", "math/spectral.py", "analysis/identify/_scans.py",
          "_config/files.py", "_config/params.py"}

@pytest.fixture
def small(monkeypatch):
    """A cache class of 1000 bytes, that grows at most 4 times"""
    monkeypatch.setattr(settings.cache, "SMALL", 1000)
    monkeypatch.setattr(settings.cache, "TOTAL", _cache.total() + 10**6)
    monkeypatch.setattr(settings.cache, "WINDOW", 16)
    monkeypatch.setattr(settings.cache, "GHOSTS", 256)
    made = []
    def make(size=100):
        calls = []
        @_cache.cached("SMALL", size=lambda v: size)
        def f(k):
            calls.append(k)
            return k
        made.append(f)
        return f, calls
    yield make
    for f in made:
        _cache._all.remove(f)

def test_an_entry_is_kept_by_its_arguments(small):
    f, calls = small()
    assert [f(1), f(1), f(2), f(1)] == [1, 1, 2, 1] and calls == [1, 2]
    assert f.cache_info().hits == 2

def test_the_least_recently_used_goes_first(small):
    f, calls = small(size=300) # (three fit)
    for k in (1, 2, 3, 1, 4): # 2 goes: 1 was used after it
        f(k)
    calls.clear()
    f(1), f(3), f(4)
    assert calls == []
    f(2)
    assert calls == [2]

def test_an_entry_over_its_share_does_not_push_out_the_rest(small):
    f, calls = small()
    f(1), f(2)
    g, gcalls = small(size=900)
    g(1), g(1)
    assert gcalls == [1, 1] and g.cache_info().entries == 0 and g.cache_info().skipped == 2
    f(1), f(2)
    assert calls == [1, 2]

def test_a_cache_asked_for_what_it_pushed_out_grows(small):
    f, calls = small(size=100) # holds 10; asked for 12 in turn, which a plain least-recently-used would miss every time
    for _ in range(40):
        for k in range(12):
            f(k)
    info = f.cache_info()
    assert info.grown >= 1 and info.limit > 1000 and not info.stopped
    calls.clear()
    for k in range(12):
        f(k)
    assert calls == []

def test_a_cache_that_cannot_grow_keeps_what_it_has_and_stops_taking(small, monkeypatch):
    monkeypatch.setattr(settings.cache, "CEILING", 1.0)
    f, calls = small(size=100)
    for _ in range(60): # 20 in turn for room for 10
        for k in range(20):
            f(k)
    info = f.cache_info()
    assert info.stopped and info.entries == 10
    evicted = info.evicted
    for _ in range(10):
        for k in range(20):
            f(k)
    assert f.cache_info().evicted == evicted # (nothing more is pushed out, then made again)
    assert f.cache_info().hits > 0 and f.cache_info().hits >= info.hits + 10*10 # (the ten it holds are hit each round)

def test_all_the_caches_together_stay_under_the_total(small, monkeypatch):
    f, _ = small(size=100)
    other, _ = small(size=100)
    for k in range(10):
        other(k)
    monkeypatch.setattr(settings.cache, "TOTAL", _cache.total() + 300) # (room for three more)
    for k in range(50):
        f(k)
    assert _cache.total() <= settings.cache.TOTAL and f.cache_info().entries <= 3

def test_what_is_asked_once_each_is_not_thrashing(small):
    f, _ = small(size=100)
    for k in range(500):
        f(k)
    info = f.cache_info()
    assert info.refaults == 0 and info.grown == 0 and not info.stopped and info.entries == 10

def test_clear_all_starts_again(small):
    f, calls = small()
    f(1)
    assert _cache.clear_all() >= 100 and f.cache_info().entries == 0
    f(1)
    assert calls == [1, 1]

def test_an_allocation_that_does_not_fit_empties_the_caches_first(small, monkeypatch):
    f, _ = small()
    f(1)
    monkeypatch.setattr(settings.memory, "FLOOR", 0)
    monkeypatch.delenv("RPPS_MAX_MEMORY", raising=False)
    have = [50, 5000] # (little, then what the caches gave back)
    monkeypatch.setattr(_memory, "available", lambda: have.pop(0) if len(have) > 1 else have[0])
    monkeypatch.setattr(_memory, "release", lambda: None)
    _memory.need(1000, "this", "do less")
    assert f.cache_info().entries == 0

def test_keyword_arguments_are_part_of_the_key(small):
    @_cache.cached("SMALL")
    def g(a, b=0):
        return a + b
    try:
        assert (g(1, b=2), g(1, b=3), g(1, b=2)) == (3, 4, 3) and g.cache_info().hits == 1
    finally:
        _cache._all.remove(g)

def test_sizes():
    assert _cache.sizeof(np.zeros(100, np.float32)) == 400
    assert _cache.sizeof((np.zeros(100, np.float32),)*3) >= 1200
    assert _cache.sizeof({"a": np.zeros(1000, np.uint8)}) >= 1000

def test_threads_share_one_cache(small):
    f, _ = small(size=10)
    def run():
        for k in range(300):
            assert f(k % 50) == k % 50
    threads = [threading.Thread(target=run) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert f.cache_info().used <= 1000

def test_every_budget_a_cache_names_is_a_setting():
    import importlib
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "_cache.cached":
                assert hasattr(settings.cache, node.args[0].value), f"{path.name}: {node.args[0].value}"
    importlib.import_module("rpps")

def test_no_cache_is_without_a_size_in_bytes():
    """`functools.cache` and `lru_cache(maxsize=None)` hold what they are given for ever; an `lru_cache` counts entries, not
    bytes. Use rpps._cache.cached, unless the entries are numbers or names (SCALAR)"""
    bad = []
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC).as_posix()
        if rel == "_cache.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            for dec in getattr(node, "decorator_list", []):
                text = ast.unparse(dec)
                if text in ("functools.cache", "cache") or "maxsize=None" in text:
                    bad.append(f"{rel}:{dec.lineno} {text}")
                elif "lru_cache" in text and rel not in SCALAR:
                    bad.append(f"{rel}:{dec.lineno} {text}")
    assert not bad, bad

def test_a_cache_keyed_by_length_stays_in_its_budget(monkeypatch):
    """The keystream of a scrambler is kept by name and length: every length a search tries is a new entry"""
    from rpps.analysis.framing import marked
    monkeypatch.setattr(settings.cache, "BIG", 2**20)
    marked._keystream.cache_clear()
    for n in range(10_000, 10_000 + 400*3000, 3000): # (each entry its own length; 400 of them, 60 MB in all)
        assert len(marked._keystream("additive/ccsds", n)) == n
    info = marked._keystream.cache_info()
    assert info.used <= 2**20 and info.evicted > 0 and info.refaults == 0 and not info.stopped
