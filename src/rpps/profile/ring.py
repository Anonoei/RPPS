"""Blocks of samples to many processes (rpps.profile.receive): each written to shared memory once, whatever the number
that read it

    ring = Ring(slots=12, size=65536)
    ref = ring.put(samples, [(done, process), ...])      # None: every slot is still being read, or the block is longer
    queue.put(ref)                                       # ... to each of those processes
    x = Reader(done)(ref)                                # there: its own copy, the slot released

`done` is a shared counter a reader process has (multiprocessing's RawValue("q")), the newest block it has taken; its
queue keeps the order, so a slot is free once each of its readers has counted past it or has ended."""
import shutil
import weakref
from multiprocessing import shared_memory
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import settings


class _Piece:
    def __init__(self, x):
        self.x = x

    def __reduce__(self): # (Python code, which is where the pickler can hand the interpreter to another thread)
        return (_same, (self.x,))

def _same(x):
    return x

class InPieces:
    """An array to send to a process (a queue, a pool's argument), where it arrives as the array. A queue's thread pickles
    what is sent holding the interpreter's lock: an array of hundreds of megabytes (a backlog) would stop every other
    thread for as long, a radio's reader with them"""
    def __init__(self, x):
        self.x = x

    def __len__(self):
        return len(self.x)

    def __reduce__(self):
        return (np.concatenate, ([_Piece(self.x[a:a + settings.receive.PIECE])
                                 for a in range(0, max(len(self.x), 1), settings.receive.PIECE)],))

class Ref(NamedTuple):
    """A block in shared memory, as it is sent"""
    name: str
    at: int     # samples into it
    n: int
    seq: int


def _release(shm):
    shm.close()
    shm.unlink()


class Ring:
    """`slots` blocks of up to `size` complex64 samples; fewer where shared memory has not room for them (its pages are
    taken as they are first written, and writing past what there is ends the process)"""
    def __init__(self, slots, size):
        self.slots, self.size = int(slots), int(size)
        if (shm := Path("/dev/shm")).is_dir():
            self.slots = max(1, min(self.slots, shutil.disk_usage(shm).free//2//(8*self.size)))
        self._shm = shared_memory.SharedMemory(create=True, size=8*self.slots*self.size)
        self._x = np.ndarray((self.slots, self.size), np.complex64, self._shm.buf)
        self._readers = [()]*self.slots # [(done, process, the block's seq)]
        self._seq = 0
        self._finalizer = weakref.finalize(self, _release, self._shm)

    def _free(self, i):
        return all(done.value >= seq or not process.is_alive() for done, process, seq in self._readers[i])

    def held(self, done):
        """The slots the reader with the counter `done` has still to read"""
        return sum(any(d is done and done.value < seq for d, _, seq in readers) for readers in self._readers)

    def put(self, x, readers):
        """x for `readers` [(done, process)] -> its Ref, or None"""
        if len(x) > self.size:
            return None
        for i in range(self.slots): # (the lowest free: readers that keep up leave the rest untouched)
            if self._free(i):
                break
        else:
            return None
        self._seq += 1
        self._x[i, :len(x)] = x
        self._readers[i] = [(done, process, self._seq) for done, process in readers]
        return Ref(self._shm.name, i*self.size, len(x), self._seq)

    def close(self):
        """The shared memory given back (readers that have it mapped keep it)"""
        self._x = None
        self._finalizer()


class Reader:
    """A reading process's side. done: its counter"""
    def __init__(self, done):
        self.done, self._open = done, {}

    def __call__(self, ref):
        shm = self._open.get(ref.name)
        if shm is None:
            shm = self._open[ref.name] = shared_memory.SharedMemory(name=ref.name)
        x = np.frombuffer(shm.buf, np.complex64, ref.n, 8*ref.at).copy()
        self.done.value = ref.seq
        return x
