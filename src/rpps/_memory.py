"""Failing early when what is asked for can't fit in memory

Linux hands out more than it has and kills the process when the pages are used, so a `MemoryError` often never comes.
`need` is called where a size is known before the allocation (a capture read whole), and only for large ones. What
is available means physical memory: what would only fit by swapping counts as not fitting.

`fits` is how many processes to start: the system kills one that finds no memory, so no more are started than hold.

$RPPS_MAX_MEMORY: a budget of your own in bytes, or with K, M, G ("4G"); 0 turns the checks off.
"""
import ctypes
import os
import sys
import time
from pathlib import Path

from . import _env, _strings
from .base import settings
from .errors import OutOfMemory

_s = _strings.of(__name__)

def _meminfo():
    """The physical memory free or reclaimable (swap is not counted); None where it can't be read"""
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in (
                "total", "avail", "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_extended")]
        s = Status()
        s.length = ctypes.sizeof(s)
        return int(s.avail) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)) else None
    try:
        info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        return int(info["MemAvailable"].split()[0])*1024
    except (OSError, KeyError, ValueError):
        return None

def _cgroup(root=Path("/sys/fs/cgroup"), own=Path("/proc/self/cgroup")):
    """What the tightest limit on this process's control group (v2: a container, systemd's MemoryMax) leaves; None
    without one"""
    try:
        path = next(line[3:] for line in own.read_text().splitlines() if line.startswith("0::"))
    except (OSError, StopIteration):
        return None
    left = None
    group = root/path.strip().lstrip("/")
    for g in (group, *group.parents):
        try:
            limit = (g/"memory.max").read_text().strip()
            if limit != "max":
                stat = dict(line.split() for line in (g/"memory.stat").read_text().splitlines())
                used = int((g/"memory.current").read_text()) - int(stat.get("inactive_file", 0)) # (a cache it can drop)
                free = max(int(limit) - used, 0)
                left = free if left is None else min(left, free)
        except (OSError, ValueError):
            pass
        if g == root:
            break
    return left

def _budget():
    v = _env.get("RPPS_MAX_MEMORY", "").strip().upper().removesuffix("B")
    if not v:
        return None
    unit = {"K": 2**10, "M": 2**20, "G": 2**30}.get(v[-1], 1)
    try:
        return int(float(v[:-1] if unit > 1 else v)*unit)
    except ValueError:
        raise ValueError(_s.rpps_max_memory_is_bytes_or(env_get_rpps_max_memory=_env.get('RPPS_MAX_MEMORY'))) from None

def available():
    """Bytes that can still be allocated; None when unknown"""
    known = [v for v in (_meminfo(), _cgroup()) if v is not None]
    return min(known) if known else None

_trimmed = None # when `release` last ran

def release():
    """Give the memory the C library has freed but kept back to the system (glibc's malloc_trim; elsewhere nothing), at
    most once every `settings.memory.TRIM` seconds. Called where something large was dropped"""
    global _trimmed
    now = time.monotonic()
    if not sys.platform.startswith("linux") or (_trimmed is not None and now - _trimmed < settings.memory.TRIM):
        return
    _trimmed = now
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None) # (musl has none)
    if trim is not None:
        trim(0)

def fits(wanted, each, spare=0):
    """How many of `wanted` things of `each` bytes (processes) can be had at once, of what is available (or of
    $RPPS_MAX_MEMORY) with `spare` bytes left; at least one"""
    budget = _budget()
    if budget == 0:
        return wanted
    have = available() if budget is None else budget
    return wanted if have is None else max(1, min(wanted, int(max(have - spare, 0)//max(each, 1))))

def holds(more, used=0, coming=0, spare=0):
    """Whether `more` bytes can be had: of what is free, with `coming` bytes promised and not yet taken, and `spare`
    left; under $RPPS_MAX_MEMORY, with the `used` taken of it (what is coming among them)"""
    budget = _budget()
    if budget is not None:
        return budget == 0 or used + more <= budget
    have = available()
    return have is None or more + coming + spare <= have

def need(size, what, hint):
    """Raise OutOfMemory when `size` more bytes (for `what`) can't be had; `hint` says what to do instead. Sizes under
    `rpps.base.settings.memory.FLOOR` are not looked at, so it costs nothing where nothing large is asked for"""
    size = int(size)
    if size < settings.memory.FLOOR:
        return
    budget = _budget()
    if budget == 0:
        return
    have = available() if budget is None else budget
    if have is not None and size > have:
        from . import _cache
        if _cache.clear_all(): # (what was kept to be quick goes before what is asked for fails)
            release()
            have = available() if budget is None else budget
    if have is not None and size > have:
        of = "available" if budget is None else "RPPS_MAX_MEMORY allows"
        raise OutOfMemory(_s.needs_gib_gib(what=what, size=size / 2 ** 30, have=have / 2 ** 30, of=of, hint=hint))
