"""`rp.symbol.FrameOrder`: a frame's data cells in a map's `frame_rank` order, with their weights, any block cut"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError

MAP = {"n_fft": 32, "cp": 4, "carriers": {"from": -8, "to": 7}, "frame": 3, "cells": [
    {"role": "reserved"},
    {"role": "data", "units": {"by": "i // (4 if l == 0 else 2)"}, "frame_rank": "i0*3 + l"}]}
N = 48  # 16 + 16 + 16 data cells in a frame


def symbols(x, weights=None):
    d = rp.Data(np.asarray(x, np.complex64), sps=1, flush=True)
    if weights is not None:
        d.weights = np.asarray(weights, np.float32)
    return d


def expected():
    m = rp.symbol.load_map(MAP)
    return m.frame_order()


def test_a_frames_cells_come_in_the_maps_order_and_their_weights_with_them():
    order = expected()
    x = np.arange(2*N) + 1j
    w = np.arange(2*N)/10
    out = symbols(x, w) / rp.symbol.FrameOrder(MAP)
    want = np.concatenate([x[:N][order], x[N:][order]])
    assert np.array_equal(np.asarray(out.data), want)
    assert np.allclose(out.weights, np.concatenate([w[:N][order], w[N:][order]]))


@pytest.mark.parametrize("cut", [1, 20, 47, 48, 61])
def test_the_block_cut_does_not_matter(cut):
    x = np.arange(3*N) + 1j
    op = rp.symbol.FrameOrder(MAP)
    whole = np.asarray((symbols(x) / op).data)
    first = rp.Data(x[:cut].astype(np.complex64), sps=1, flush=False)
    a = first / op
    second = rp.Data(x[cut:].astype(np.complex64), sps=1, flush=True, stream=first.stream)
    second.ctx = a.ctx
    b = second / op
    assert np.array_equal(np.concatenate([np.asarray(a.data), np.asarray(b.data)]), whole)


def test_each_frame_says_how_many_cells_it_has():
    d = symbols(np.arange(2*N) + 1j)
    out = d / rp.symbol.FrameOrder(MAP)
    got = [(at, fields) for _, fields, at, *_ in rp.base.control.of(out.meta.stream).published]
    assert got == [(0, {"cells": N}), (N, {"cells": N})]


def test_a_map_that_orders_nothing_leaves_the_cells_and_still_counts_them():
    plain = {**MAP, "cells": [{"role": "reserved"}, {"role": "data"}]}
    x = np.arange(2*48) + 1j
    out = symbols(x) / rp.symbol.FrameOrder(plain)
    assert np.array_equal(np.asarray(out.data), x[:2*48])
    published = [fields for _, fields, *_ in rp.base.control.of(out.meta.stream).published]
    assert published == [{"cells": 48}]*2


def test_encoding_puts_the_cells_back():
    x = (np.arange(2*48) + 1j).astype(np.complex64)
    ordered = symbols(x) / rp.symbol.FrameOrder(MAP)
    back = symbols(np.asarray(ordered.data)) * rp.symbol.FrameOrder(MAP)
    assert np.array_equal(np.asarray(back.data), x)


def test_a_map_without_cells_or_frames():
    empty = symbols(np.zeros(0, np.complex64)) / rp.symbol.FrameOrder({**MAP, "cells": [{"role": "reserved"}]}) # (no cells: no allocation)
    assert len(empty) == 0
    with pytest.raises(ConfigError, match="no frames"):
        rp.symbol.FrameOrder({"n_fft": 32, "cp": 4, "carriers": {"from": -8, "to": 7}, "cells": [{"role": "data"}], "period": 2})

