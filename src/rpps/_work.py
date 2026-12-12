"""Counters of the work whose count is the cost: definitions loaded, profiles and steps built, operators copied,
scans run, solves made

A regression in repeated work (a definition read 15,000 times where 300 are needed) is exact in a count and noisy in
a time, so the benchmarks (tools/bench_work.py) read these. Off unless `counting()` is active: `count` is then one
test of a module flag. Counts are of this process (a worker process counts its own, and is not read back).

    with _work.counting() as c:
        p.rx(x)
    c["profile_builds"]
"""
from collections import Counter
from contextlib import contextmanager

_COUNTS = None

def count(name, n=1):
    """Add n to the counter `name`, when counting"""
    if _COUNTS is not None:
        _COUNTS[name] += n

def on():
    """True when counting (to skip work done only to count: `if _work.on(): _work.count(...)`)"""
    return _COUNTS is not None

@contextmanager
def counting():
    """Count what runs inside the block: yields the Counter (read it after the block, or in it)"""
    global _COUNTS
    saved, _COUNTS = _COUNTS, Counter()
    try:
        yield _COUNTS
    finally:
        _COUNTS = saved
