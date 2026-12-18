"""Trellis encoders taking the symbols in turn: rp.code.Commutator"""
import numpy as np
import pytest

import rpps as rp
from rpps.base import Mod
from support.signals import bits


def atsc():
    return rp.code.Commutator("block/trellis/atsc_8vsb", ways=12, period=828, advance=4, unit=4)

# (symbol, segment): (trellis encoder, byte, the byte's first bit sent) as ATSC A/53's table "Byte to Symbol Conversion,
# Multiplexing of Trellis Encoders" prints them
A53 = {(0, 0): (0, 0, 7), (0, 1): (4, 208, 5), (4, 1): (8, 212, 5), (8, 1): (0, 204, 5), (36, 1): (4, 216, 7),
       (47, 1): (3, 227, 7), (0, 2): (8, 412, 3), (8, 2): (4, 408, 3), (23, 2): (7, 411, 1), (0, 3): (0, 616, 1),
       (8, 3): (8, 612, 1), (815, 3): (11, 827, 3), (0, 4): (4, 828, 7), (767, 0): (11, 191, 1), (827, 0): (11, 215, 7)}

def test_the_pattern_is_the_standards():
    c = atsc()
    assert (c.cycle, c.bits) == (12*828, 12*207*8)
    for (symbol, segment), want in A53.items():
        t = segment*828 + symbol
        way, step = np.argwhere(c.position == t)[0]
        bit = c.gather[way, step*2]
        assert (way, bit//8, 7 - bit % 8) == want, (symbol, segment)

def run(op, make, x, cuts, enc):
    ctx, out, at = {}, [], 0
    for i, n in enumerate(cuts):
        d = make(x[at:at + n], dict(ctx, flush=i == len(cuts) - 1))
        d = d*op if enc else d/op
        ctx = d.ctx
        out.append(np.asarray(d.data))
        at += n
    assert at >= len(x)
    return np.concatenate(out)

def pieces(rng, n, most):
    cuts = []
    while sum(cuts) < n:
        cuts.append(int(rng.integers(0, most)))
    return cuts

def test_round_trip_whatever_the_cuts(rng):
    c = atsc()
    msg = bits(rng, 3*c.bits)
    sent = (rp.Data(msg, flush=True)*c).data
    assert len(sent) == 3*c.cycle and set(np.unique(sent.real)) <= set(range(-7, 8, 2)) and not sent.imag.any()
    again = run(c, lambda x, ctx: rp.Data(x, ctx=ctx, flush=ctx["flush"]), msg, pieces(rng, len(msg), c.bits), True)
    assert np.array_equal(again, sent) # the encoders' states run on
    noisy = (sent.real + rng.normal(0, 0.55, len(sent))).astype(np.float32).astype(np.complex64) # 18 dB
    make = lambda x, ctx: rp.Data(x, sps=1, ctx=ctx, flush=ctx["flush"])
    whole = run(c, make, noisy, [len(noisy)], False)
    cut = run(c, make, noisy, pieces(rng, len(noisy), c.cycle), False)
    assert np.array_equal(whole, cut) and np.array_equal(whole, msg)

def test_every_encoder_is_the_code_on_its_own_symbols(rng):
    c = atsc()
    msg = bits(rng, c.bits)
    sent = (rp.Data(msg, flush=True)*c).data.real
    one = rp.code.load("block/trellis/atsc_8vsb")
    for way in (0, 7):
        own = one.encoder.modulate(one.encoder.encode(msg[c.gather[way]]))
        assert np.array_equal(sent[c.position[way]], own)

def test_a_code_on_bits(rng):
    """A rate 1/2 code of constraint length 3 on LLRs, 5 ways, no advance"""
    n = np.array([[(s >> 1) | (u << 1) for u in range(2)] for s in range(4)])
    out = np.array([[((u ^ (s >> 1) ^ (s & 1)) << 1) | (u ^ (s & 1)) for u in range(2)] for s in range(4)])
    code = rp.code.init("k3", {"base": "block", "type": "fsm", "k": 1, "n": 2, "next": n.ravel().tolist(),
                               "output": out.ravel().tolist(), "start": None})
    c = rp.code.Commutator(code, ways=5, period=200, unit=8, depth=30)
    msg = bits(rng, 4*c.bits)
    sent = np.asarray((rp.Data(msg, flush=True)*c).data)
    llr = (4*(1 - 2.0*sent) + rng.normal(0, 2.0, len(sent))).astype(np.float32)
    make = lambda x, ctx: Mod(x, dt=rp.dtype.LLR, ctx=ctx, rep=rp.Rep.CHANNEL)
    whole = run(c, make, llr, [len(llr)], False)
    assert np.array_equal(whole, run(c, make, llr, pieces(rng, len(llr), 900), False))
    assert np.mean(whole != msg) < 2e-3

def test_what_it_refuses():
    with pytest.raises(rp.errors.ConfigError):
        rp.code.Commutator("block/trellis/atsc_8vsb", ways=12, period=830)
    with pytest.raises(rp.errors.ConfigError):
        rp.code.Commutator("block/trellis/p25_1_2", ways=2) # (codewords of a length, with a tail)
