"""A Reed-Solomon operator counts bits (the code counts symbols): however the stream is cut, the same words come out"""
import numpy as np
import pytest

import rpps as rp
from support.signals import bits


def stream(data, op, encode, cuts, cls=None):
    """data through the operator a piece at a time (no flush): what comes out, and the context left"""
    ctx, out, at = {}, [], 0
    for n in cuts:
        if cls is None:
            d = rp.Data(data[at:at + n], ctx=ctx)
        else:
            d = cls(data[at:at + n], rep=rp.Rep.CHANNEL, ctx=ctx)
        got = d*op if encode else d/op
        ctx, at = got.ctx, at + n
        out.append(np.asarray(got.data))
    assert at >= len(data)
    return np.concatenate(out), ctx

ARRANGED = {"base": "block", "type": "rs", "n": 15, "k": 11, "m": 4, "poly": 19, "append": [[0, 59]], # 60 bits and one more
            "layout": [(7*i) % 61 for i in range(61)], "xor": [1] + [0]*60}

def codes():
    yield rp.code.load("block/rs/204_188"), 204*8, 188*8
    yield rp.code.RS(15, 11, m=4), 60, 44
    yield rp.code.init("arranged", ARRANGED), 61, 44

@pytest.mark.parametrize("i", range(3))
@pytest.mark.parametrize("step", [1000, 61, 7777])
def test_rs_block_cuts(i, step, rng):
    code, n, k = list(codes())[i]
    msg = bits(rng, 3*k + 5)
    whole = np.asarray((rp.Data(msg[:3*k].copy()) * code).data)
    assert len(whole) == 3*n
    cuts = [step]*(len(msg)//step + 1)
    got, _ = stream(msg, code, True, cuts)
    assert np.array_equal(got, whole)
    bad = whole.copy()
    bad[[3, n + 17, 2*n + 30]] ^= True
    out, _ = stream(bad, code, False, [step]*(len(bad)//step + 1))
    assert np.array_equal(out, msg[:3*k])
    llr = 4.0*(1.0 - 2.0*bad)
    out, _ = stream(llr, code, False, [step]*(len(bad)//step + 1), rp.base.Mod)
    assert np.array_equal(out, msg[:3*k])

def test_rs_arranged_counts_bits(rng):
    code = list(codes())[2][0]
    assert (code.e_num, code.e_den) == (44, 61)
    msg = bits(rng, 44*4)
    cw = code.encoder.encode(msg)
    assert len(cw) == 61*4
    out, errors = code.decoder.decode(cw, status=True)
    assert np.array_equal(out, msg) and (errors == 0).all()

def test_rs_flush_pads_the_last_word(rng):
    code = rp.code.load("block/rs/204_188")
    out = rp.Data(bits(rng, 1000), flush=True) * code
    assert len(out) == 204*8
