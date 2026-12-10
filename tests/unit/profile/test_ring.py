"""Blocks to many processes through shared memory (rpps.profile.ring)"""
from multiprocessing import RawValue
from types import SimpleNamespace

import numpy as np

from rpps.profile.ring import Reader, Ring


def test_a_slot_is_free_once_each_reader_has_taken_it_or_ended():
    ring = Ring(2, 8)
    alive = SimpleNamespace(is_alive=lambda: True)
    ended = SimpleNamespace(is_alive=lambda: False)
    a, b = RawValue("q", 0), RawValue("q", 0)
    x = [np.full(5, k, np.complex64) for k in range(4)]
    both = [(a, alive), (b, alive)]
    first, second = ring.put(x[0], both), ring.put(x[1], both)
    assert ring.put(x[2], both) is None
    read = Reader(a)
    assert np.array_equal(read(first), x[0]) and ring.put(x[2], both) is None # (b has not)
    assert np.array_equal(Reader(b)(first), x[0])
    third = ring.put(x[2], both)
    assert third.at == first.at and np.array_equal(read(second), x[1]) and np.array_equal(read(third), x[2])
    assert ring.put(x[3], both) is None # (b has not taken the second)
    assert ring.put(np.zeros(9, np.complex64), []) is None # longer than a slot
    ring._readers = [[(b, ended, 10**9)]]*2
    assert ring.put(x[3], []) is not None
    ring.close()

def test_the_slots_a_reader_has_still_to_read():
    ring = Ring(4, 8)
    alive = SimpleNamespace(is_alive=lambda: True)
    slow, quick = RawValue("q", 0), RawValue("q", 0)
    x = np.zeros(8, np.complex64)
    for _ in range(3):
        Reader(quick)(ring.put(x, [(slow, alive), (quick, alive)]))
    assert (ring.held(slow), ring.held(quick)) == (3, 0)
    ring.close()
