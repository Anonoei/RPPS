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
