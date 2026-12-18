"""What a checkpoint holds of a stream's state (rpps.profile.rerun): a copy of its own, as deepcopy would make"""
from types import SimpleNamespace

import numpy as np

from rpps.profile.rerun import _snapshot


class Other:
    def __init__(self):
        self.items = [1, 2]

def test_a_snapshot_is_a_copy_of_its_own():
    shared = np.arange(4)
    state = SimpleNamespace(buf=shared, again=shared, held=[{"a": (1, [2])}, "x", None], other=Other())
    got = _snapshot(state)

    assert got.buf is not shared and got.buf is got.again # (what is held twice is copied once)
    assert np.array_equal(got.buf, shared)
    assert got.held == state.held and got.held is not state.held
    assert got.held[0]["a"][1] is not state.held[0]["a"][1]
    assert got.other is not state.other and got.other.items == [1, 2] and got.other.items is not state.other.items
    shared[0] = 9
    state.held[0]["a"][1].append(3)
    assert got.buf[0] == 0 and got.held[0]["a"] == (1, [2])
