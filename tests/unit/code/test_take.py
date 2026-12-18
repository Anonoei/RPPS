"""rp.code.Take: some items of every block out on receive, put back with their fill on transmit"""
import numpy as np
import pytest

import rpps as rp


def _run(x, op, sizes, encode):
    out, stream, ctx, at = [], None, {}, 0
    for k, n in enumerate(sizes):
        d = rp.Data(x[at:at + n], stream=stream, ctx=ctx, flush=k == len(sizes) - 1)
        stream, at = d.stream, at + n
        d = d*op if encode else d/op
        ctx = d.ctx
        out.append(np.asarray(d.data))
    return np.concatenate(out)

@pytest.mark.parametrize("first", [0, 3])
@pytest.mark.parametrize("sizes", [[60], [1, 0, 6, 7, 30, 16], [7]*8 + [4]])
def test_take(rng, first, sizes):
    x = rng.integers(0, 2, 60).astype(bool) # five blocks of 12 taken
    pad = np.asarray((rp.Data(np.zeros(8, bool), flush=True)*rp.code.scram.load("additive/dvbs2_bb")).data).astype(bool)
    want = np.concatenate([np.concatenate((pad[:first], x[k:k + 12], pad[first:])) for k in range(0, 60, 12)])
    sent = _run(x, rp.code.Take(20, 12, first, "additive/dvbs2_bb"), sizes, True)
    np.testing.assert_array_equal(sent, want)
    cut = [n*100//60 for n in sizes]
    cut[-1] += 100 - sum(cut)
    np.testing.assert_array_equal(_run(sent, rp.code.Take(20, 12, first), cut, False), x)

@pytest.mark.parametrize("sizes", [[93, 93], [10, 83, 93], [1]*93 + [93]]) # (a runner cuts calls at a control)
def test_a_start_flag_marks_the_block_a_frame_starts_in(rng, sizes):
    """cdma2000's start-of-message bit: 1 before the first 31 bits of a capsule, 0 before the rest; receiving, a start
    published where it is 1, at the item after it, whatever the cut"""
    from rpps.base import control
    x = rng.integers(0, 2, 186).astype(bool)
    T, out, stream, ctx, at = rp.code.Take(32, 31, first=1, start=[1]), [], None, {}, 0
    for k, n in enumerate(sizes):
        if at in (0, 93):
            T.control(frame=True)
        d = rp.Data(x[at:at + n], stream=stream, ctx=ctx, flush=k == len(sizes) - 1)
        stream, at = d.stream, at + n
        y = d*T
        ctx = y.ctx
        out.append(np.asarray(y.data))
    y = np.concatenate(out).reshape(-1, 32)
    assert y[:, 0].astype(int).tolist() == [1, 0, 0, 1, 0, 0] and np.array_equal(y[:, 1:].reshape(-1), x)
    d = rp.Data(y.reshape(-1))
    assert np.array_equal(np.asarray((d/rp.code.Take(32, 31, first=1, start=[1])).data), x)
    assert [at for op, f, at, *_ in control.of(d.meta.stream).published if f == {"start": 1}] == [1, 97]

def test_a_take_serves_streams_apart(rng):
    """A frame start the controls gave is begun once in each stream (its ctx), not used up by the first"""
    T = rp.code.Take(32, 31, first=1, start=[1])
    x = rng.integers(0, 2, 31).astype(bool)
    T.control(frame=True)
    a, b = rp.Data(x)*T, rp.Data(x)*T
    assert int(np.asarray(a.data)[0]) == 1 and int(np.asarray(b.data)[0]) == 1
    assert int(np.asarray((rp.Data(x, ctx=a.ctx)*T).data)[0]) == 0
