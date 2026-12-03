"""What is worked out from a window of symbols, kept: the symbols are the same for every step that reads them

A search reads the same first window again and again: the configured scans and then the blind tools on it (`AcquireFEC` asks
twice), each turning it to bit streams under every map, the frames behind a sync marker looked for in each stream, the
Viterbi output of the tail. Each is a function of the symbols (the bits) and a few arguments, so it is kept by what the
symbols hold (a digest of them), a few at a time, and the next step takes it instead of working it out again.
"""
import hashlib
import threading
from collections import OrderedDict

import numpy as np

from .. import settings

_LOCK = threading.Lock()
_KEPT: OrderedDict = OrderedDict()

def digest(x):
    """What an array holds, in 16 bytes (its values and their type: the same symbols, whichever array they were in)"""
    x = np.ascontiguousarray(x)
    h = hashlib.blake2b(x.tobytes(), digest_size=16)
    h.update(str(x.dtype).encode())
    return h.digest()

def upright(bits):
    """(bits, inverted): the bits, or their inverse when the first is a 1: a stream and its inverse (a half turn of QPSK)
    give one array, for what inverting does not change"""
    bits = np.asarray(bits, dtype=np.uint8)
    return (bits ^ 1, True) if len(bits) and bits[0] else (bits, False)

def keep(key, make):
    """The value kept under `key`, else `make()` (kept, and handed to the next ask as it is: a caller that changes it
    takes a copy)"""
    with _LOCK:
        if key in _KEPT:
            _KEPT.move_to_end(key)
            return _KEPT[key]
    value = make()
    with _LOCK:
        _KEPT[key] = value
        while len(_KEPT) > settings.window.KEPT:
            _KEPT.popitem(last=False)
    return value

def forget():
    """Drop everything kept"""
    with _LOCK:
        _KEPT.clear()
