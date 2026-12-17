"""A long block worked a piece at a time, so its temporaries stay a piece long: for an operator whose output sample takes a
fixed stretch of its input"""
import numpy as np

from . import settings


def in_pieces(fn, x, n, over, dtype):
    """The n outputs `fn(x)` gives, where output i takes x[i : i + over + 1] alone and fn(a stretch) gives its len - over
    outputs: made settings.memory.CHUNK at a time into one array of `dtype`"""
    C = settings.memory.CHUNK
    if n <= C:
        return np.asarray(fn(x[:n + over]), dtype)
    out = np.empty(n, dtype)
    for a in range(0, n, C):
        out[a:a + C] = fn(x[a:min(a + C, n) + over])
    return out
