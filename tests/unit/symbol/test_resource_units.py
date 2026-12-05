"""Resource maps' units: a group's cells counted in units (a standard's resource element groups), the units another map's data
cells are in dropped (`except`), a choice among those that remain (`keep`), and a frame order across symbols (`frame_rank`)"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError

SIZE = "4 if l == 0 else 2"


def base(cells, **more):
    """16 active carriers (index i = 0..15), a frame of 3 symbols"""
    return {"n_fft": 32, "cp": 4, "carriers": {"from": -8, "to": 7}, "frame": 3, "cells": cells, **more}


def data(map_, l):
    return list(rp.symbol.load_map(map_).symbol(l).data)


def units(**spec):
    return {"role": "data", "units": {"by": f"i // ({SIZE})", **spec}}


def test_units_alone_change_no_cell():
    m = base([{"role": "reserved"}, units()])
    assert [data(m, l) for l in range(3)] == [list(range(16))]*3


def test_keep_chooses_among_the_units_of_a_symbol_by_their_index_and_their_number():
    m = base([{"role": "reserved"}, units(keep="u % 2 == 0")])
    assert data(m, 0) == [0, 1, 2, 3, 8, 9, 10, 11]
    assert data(m, 1) == [0, 1, 4, 5, 8, 9, 12, 13]
    m = base([{"role": "reserved"}, units(keep="u < n - 1")])
    assert data(m, 0) == list(range(12)) and data(m, 1) == list(range(14))


def test_keep_may_count_the_units_of_the_other_symbols():
    """`counts`: the units that remain in each symbol of the frame (a standard that places a channel by the count in another symbol)"""
    m = base([{"role": "reserved"}, units(keep="u < counts[0]")])
    assert data(m, 0) == list(range(16)) and data(m, 1) == list(range(8)) and data(m, 2) == list(range(8))


def test_the_units_another_maps_data_cells_are_in_are_dropped_before_keep_counts():
    other = base([{"role": "reserved"}, {"role": "data", "symbols": 0, "carriers": [-3]}, # i = 5
                  {"role": "data", "symbols": 1, "carriers": [-6]}]) # i = 2
    m = base([{"role": "reserved"}, units(**{"except": [other]})])
    assert data(m, 0) == [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15] # (the unit of i 4..7 is gone)
    assert data(m, 1) == [0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] # (the unit of i 2, 3)
    m = base([{"role": "reserved"}, units(**{"except": [other], "keep": "u == 0"})])
    assert data(m, 0) == [0, 1, 2, 3] and data(m, 1) == [0, 1] and data(m, 2) == [0, 1]
    m = base([{"role": "reserved"}, units(**{"except": [other], "keep": "u == 1"})])
    assert data(m, 0) == [8, 9, 10, 11] and data(m, 1) == [4, 5]   # (numbered among those that remain)


def test_frame_rank_orders_the_data_cells_of_the_frame_across_symbols():
    """Time first: a cell's rank is its unit's first carrier, then its symbol"""
    m = rp.symbol.load_map(base([{"role": "reserved"}, {**units(), "symbols": {"from": 0, "to": 2}, "frame_rank": "i0*3 + l"}]))
    order = m.frame_order()
    per_symbol = [m.symbol(l).data for l in range(3)]
    cells = [(l, int(i)) for l, d in enumerate(per_symbol) for i in d]
    ordered = [cells[k] for k in order]
    firsts = lambda l, i: (i // (4 if l == 0 else 2))*(4 if l == 0 else 2)
    keys = [firsts(l, i)*3 + l for l, i in ordered]
    assert keys == sorted(keys) and len(ordered) == 32
    assert ordered[:6] == [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)] # (a unit's cells together, then the next symbol's)


def test_no_frame_rank_no_order():
    assert rp.symbol.load_map(base([{"role": "reserved"}, units()])).frame_order() is None


def test_units_are_checked():
    with pytest.raises(ConfigError, match="units"):
        rp.symbol.load_map(base([{"role": "data", "units": {"keep": "u"}}]))
    other = {"n_fft": 32, "cp": 4, "carriers": {"from": -8, "to": 7}, "frame": 5, "cells": [{"role": "data"}]}
    with pytest.raises(ConfigError, match="frame structure"):
        rp.symbol.load_map(base([{"role": "data", "units": {"by": "i//4", "except": [other]}}]))
