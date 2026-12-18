"""code take "flag": only the blocks whose flag bit says so"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError


def slots(present, data):
    return np.concatenate([np.concatenate((d, [p])) for p, d in zip(present, data)]).astype(bool)


@pytest.mark.parametrize("cut", [None, 7, 9, 31])
def test_only_flagged_blocks_come_out_however_the_blocks_are_cut(cut):
    rng = np.random.default_rng(1)
    present = rng.integers(0, 2, 60)
    data = rng.integers(0, 2, (60, 8))
    line = slots(present, data)
    op = rp.code.Take(9, 8, flag={"at": 8})
    parts = [line] if cut is None else np.split(line, range(cut, len(line), cut))
    out, ctx, stream = [], None, None
    for i, p in enumerate(parts):
        d = rp.Data(p, flush=i == len(parts) - 1) if stream is None else rp.Data(p, ctx=ctx, stream=stream, flush=i == len(parts) - 1)
        y = d / op
        ctx, stream = y.ctx, y.stream
        out.append(np.asarray(y.data).astype(int))
    assert np.array_equal(np.concatenate(out), data[present == 1].reshape(-1))


def test_a_flag_that_is_0_for_present_and_comes_first():
    data = np.arange(24).reshape(3, 8) % 2
    line = np.concatenate([np.concatenate(([f], d)) for f, d in zip((0, 1, 0), data)]).astype(bool)
    out = rp.Data(line, flush=True) / rp.code.Take(9, 8, first=1, flag={"at": 0, "is": 0})
    assert np.array_equal(np.asarray(out.data).astype(int), data[[0, 2]].reshape(-1))


def test_transmitting_says_every_block_is_present():
    bits = np.random.default_rng(2).integers(0, 2, 40).astype(bool)
    op = rp.code.Take(9, 8, flag={"at": 8})
    sent = rp.Data(bits, flush=True) * op
    assert np.asarray(sent.data).astype(int).reshape(-1, 9)[:, 8].all()
    assert np.array_equal(np.asarray((sent / op).data).astype(bool), bits)


def test_the_flag_is_not_one_of_the_items_taken():
    with pytest.raises(ConfigError, match="not taken"):
        rp.code.Take(9, 8, flag={"at": 3})
