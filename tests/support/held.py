"""What an object holds on to, by where it is: to find what a long stream makes grow"""
import logging
import types
from collections import deque

import numpy as np

SKIP = (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType, str, bytes, int, float, complex, bool,
        type(None), logging.Logger, logging.LoggerAdapter, logging.Handler) # (a log kept is the test's, not the object's)

def held(obj):
    """{path: size} of every array (its bytes) and container (its length) reachable from `obj` through attributes and
    containers, each object once"""
    out, seen, todo = {}, set(), [(obj, "")]
    while todo:
        o, path = todo.pop()
        if isinstance(o, SKIP) or id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, np.ndarray):
            if o.base is None:
                out[path] = o.nbytes
            else:
                todo.append((o.base, path + ".base"))
            continue
        if isinstance(o, bytearray):
            out[path] = len(o)
        elif isinstance(o, dict):
            out[path] = len(o)
            todo += [(v, f"{path}[{k!r}]"[:300]) for k, v in o.items()]
        elif isinstance(o, (list, tuple, set, frozenset, deque)):
            out[path] = len(o)
            todo += [(v, f"{path}[{i}]") for i, v in enumerate(o)]
        names = getattr(o, "__dict__", {}).copy()
        for cls in type(o).__mro__:
            slots = cls.__dict__.get("__slots__", ())
            for n in (slots,) if isinstance(slots, str) else slots:
                if hasattr(o, n):
                    names[n] = getattr(o, n)
        todo += [(v, f"{path}.{n}") for n, v in names.items()]
    return out

def total(sizes):
    return sum(sizes.values())

def grown(before, after, least=1):
    """[(path, before, after)] of what is `least` larger, the most grown first"""
    rows = [(k, before.get(k, 0), v) for k, v in after.items() if v - before.get(k, 0) >= least]
    return sorted(rows, key=lambda r: r[1] - r[2])
