"""Caches with a size in bytes, that do not push out what they are about to be asked for again

`functools.lru_cache` counts entries: one holding a 2 MB table counts as much as one holding a name. Here a cache has a
budget in bytes (`rpps.base.settings.cache`, by name) and takes the entries it is given until they are over it, the
oldest used going first. Three things keep a full cache from costing more than none:

- An entry over `SHARE` of the budget is not kept: it would push out everything else, and is made again the next time.
- A cache remembers the keys of what it pushed out (not the values). A miss on one of them is a *refault*: the cache
  was too small for what is asked. When `THRASH` of a window's misses are refaults it grows (`GROW` times, at most
  `CEILING` times its budget). All the caches together hold at most `TOTAL`.
- Where it is at its ceiling it stops taking new entries and keeps what it holds, which is still hit: a cache that only
  takes and drops makes everything it is asked for twice as slow as no cache.

`info()` says how each is doing, `clear_all()` empties them (`_memory.need` does it before it gives up on a
size that does not fit)."""
import sys
import threading
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np

from .base import settings

_all = []
_lock = threading.Lock()
_KW = object() # (between the positional and the keyword arguments of a key)

def sizeof(value):
    """Bytes `value` holds: an array's data, a container's elements (the first `SAMPLE` of many, the rest taken as
    like them), else what Python says"""
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, dict):
        value = [x for kv in value.items() for x in kv]
    if isinstance(value, (tuple, list, set, frozenset)):
        n, sample = len(value), settings.cache.SAMPLE
        items = list(value) if n <= sample else [x for _, x in zip(range(sample), value)]
        each = sum(sizeof(x) for x in items)/len(items) if items else 0
        return int(sys.getsizeof(value) + each*n)
    return sys.getsizeof(value)

class Cache:
    """What `cached` makes of a function: called as it is, `cache_clear()` and `cache_info()` as `functools.lru_cache`'s"""
    def __init__(self, fn, budget, size, name):
        self.fn, self.budget, self.size, self.name = fn, budget, size or sizeof, name
        self.data = OrderedDict() # key -> (value, bytes), the least recently used first
        self.ghosts = OrderedDict() # keys of what was pushed out
        self.lock = threading.RLock()
        self.__wrapped__ = fn
        self.__doc__, self.__name__ = fn.__doc__, fn.__name__
        self.cache_clear()
        with _lock:
            _all.append(self)

    def base(self):
        return int(getattr(settings.cache, self.budget))

    def cache_clear(self):
        with self.lock:
            self.data.clear()
            self.ghosts.clear()
            self.used = self.hits = self.misses = self.refaults = self.skipped = self.evicted = self.grown = 0
            self.limit, self.window, self.window_refaults, self.stopped = self.base(), 0, 0, False

    def __call__(self, *args, **kw):
        key = args + (_KW, *sorted(kw.items())) if kw else args
        hit = self.data.get(key) # (no lock on a hit: a dict read and a move are each one step under the GIL)
        if hit is not None:
            try:
                self.data.move_to_end(key)
            except KeyError: # (pushed out by another thread just now: still the value)
                pass
            self.hits += 1
            return hit[0]
        value = self.fn(*args, **kw) # (outside the lock: another thread may make it too, once)
        with self.lock:
            self._take(key, value)
        return value

    def _take(self, key, value):
        if key in self.data:
            return
        self.misses += 1
        self.window += 1
        if refault := key in self.ghosts:
            self.refaults += 1
            self.window_refaults += 1
            del self.ghosts[key]
        if self.window >= settings.cache.WINDOW:
            self._judge()
        n = int(self.size(value))
        if self.stopped or n > settings.cache.SHARE*self.limit:
            self.skipped += 1
            return
        while (self.used + n > self.limit or (self.data and total() + n > settings.cache.TOTAL)) and self.data:
            old, (_, freed) = self.data.popitem(last=False)
            self.used -= freed
            self.evicted += 1
            self.ghosts[old] = None
            if len(self.ghosts) > settings.cache.GHOSTS:
                self.ghosts.popitem(last=False)
        if total() + n > settings.cache.TOTAL: # (the others hold the rest: not this one's to take)
            self.skipped += 1
            return
        self.data[key] = (value, n)
        self.used += n

    def _judge(self):
        """After a window of misses: asked for again what it pushed out too often -> grow, or stop taking more"""
        s = settings.cache
        thrashing = self.window_refaults >= s.THRASH*self.window
        self.window = self.window_refaults = 0
        if not thrashing:
            return
        more = min(int(self.limit*s.GROW), int(s.CEILING*self.base()))
        if more > self.limit:
            self.limit, self.grown = more, self.grown + 1
        else:
            self.stopped = True # (what it holds stays, and is hit: taking new ones would only push those out)

    def cache_info(self):
        with self.lock:
            return SimpleNamespace(name=self.name, hits=self.hits, misses=self.misses, entries=len(self.data), used=self.used,
                                   limit=self.limit, evicted=self.evicted, refaults=self.refaults, skipped=self.skipped,
                                   grown=self.grown, stopped=self.stopped)

def cached(budget, size=None):
    """`@cached("TABLE")`: the function's results are kept up to the bytes `rpps.base.settings.cache.TABLE` (SMALL, TABLE
    or BIG) says, by their arguments (hashable). size: bytes of a result [`sizeof`]. Results are shared: not to be written to"""
    def make(fn):
        return Cache(fn, budget, size, f"{fn.__module__.removeprefix('rpps.')}.{fn.__qualname__}")
    return make

def total():
    """Bytes the caches hold together"""
    return sum(c.used for c in list(_all))

def info():
    """[cache_info() of each cache], the largest first"""
    with _lock:
        caches = list(_all)
    return sorted((c.cache_info() for c in caches), key=lambda i: -i.used)

def clear_all():
    """Empty every cache and let each begin again at its own budget; -> the bytes freed"""
    with _lock:
        caches = list(_all)
    freed = 0
    for c in caches:
        freed += c.used
        c.cache_clear()
    return freed
