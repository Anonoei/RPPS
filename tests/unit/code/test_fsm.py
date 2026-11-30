"""Trellis codes as state machines: P25 and ATSC"""
import numpy as np
import pytest

import rpps as rp
from rpps.base import Mod
from support.signals import bits

# --- fsm ------------------------------------------------------------------------------------------------------

def test_p25_half_rate(rng):
    code = rp.code.load("block/trellis/p25_1_2")
    msg = bits(rng, 96)
    cw = code.encoder.encode(msg)
    assert len(cw) == 196 # 48 dibits + the flush dibit, 4 bits each
    bad = cw.copy()
    bad[rng.permutation(196)[:8]] ^= True
    out, errors = code.decoder.decode(bad, status=True)
    assert np.array_equal(out, msg) and errors[0] == 8

def test_paths_give_what_the_decoder_decided_was_sent(rng):
    code = rp.code.load("block/trellis/p25_1_2")
    dec = code.decoder
    msg = bits(rng, 96*3).reshape(3, 96)
    cw = np.array([code.encoder.encode(m) for m in msg])
    bad = cw.copy()
    bad[:, 10] ^= True
    out, words = dec.paths(bad)
    assert np.array_equal(out, dec.decode_batch(bad)) and np.array_equal(out, msg)
    sent = ((words[..., None] >> np.arange(dec.n - 1, -1, -1)) & 1).astype(bool).reshape(3, -1)
    assert np.array_equal(sent, cw) # The flipped bit is not in the path: the path is the codeword

def test_p25_half_rate_soft(rng):
    code = rp.code.load("block/trellis/p25_1_2")
    good = 0
    for _ in range(20):
        msg = bits(rng, 96)
        llr = 2*((1 - 2.0*code.encoder.encode(msg)) + rng.normal(0, 0.5, 196))/0.25
        good += np.array_equal(code.decoder.decode(llr), msg)
    assert good >= 19

def test_atsc_trellis_levels(rng):
    code = rp.code.load("block/trellis/atsc_8vsb")
    enc, dec = code.encoder, code.decoder
    msg = bits(rng, 2*2000)
    lv = enc.modulate(enc.encode(msg))
    assert set(np.unique(lv)) <= set(range(-7, 8, 2))
    assert np.array_equal(dec.decode(lv + rng.normal(0, 0.5, len(lv))), msg)
    # Batches: independent runs from any start state
    many = np.stack([enc.modulate(enc.encode(m)) for m in msg.reshape(4, -1)])
    assert np.array_equal(dec.decode_batch(many).reshape(-1), msg)

def test_fsm_rejects_bad_tables():
    with pytest.raises(ValueError):
        rp.code.types.fsm(rp.logger.Logger(), 1, 2, [[0, 0], [0, 0]], [[0, 3], [1, 2]]) # state 1 unreachable
    with pytest.raises(ValueError):
        rp.code.types.fsm(rp.logger.Logger(), 1, 2, [[0, 1], [0, 1]], [[0, 4], [1, 2]]) # word wider than n

# --- amplitudes: what a step takes ----------------------------------------------------------------------------

def test_a_code_on_levels_counts_amplitudes(rng):
    atsc = rp.code.load("block/trellis/atsc_8vsb").decoder
    assert (atsc.num, atsc.den, atsc.taken) == (2, 3, 1) # 2 bits in, 3 sent, as one level of 8

def test_a_code_on_levels_blocks_by_its_amplitudes(rng):
    """A step of two amplitudes (one state, so a cut changes nothing else): however the amplitudes are cut, the operator
    decodes every whole step, the last one of an odd count included"""
    code = rp.code.init("pairs", {"base": "block", "type": "fsm", "k": 2, "n": 4, "next": [0, 0, 0, 0], "start": None,
                                  "output": [0, 5, 10, 15], "symbols": {"bits": 2, "levels": [-3, -1, 1, 3]}})
    assert (code.decoder.num, code.decoder.den, code.decoder.taken) == (2, 4, 2)
    msg = bits(rng, 2*101)
    levels = code.decoder.modulate(code.encoder.encode(msg)).astype(np.float32) + rng.normal(0, 0.2, 202).astype(np.float32)
    for cuts in ([202], [1, 2, 3, 5, 0, 7, 184], [201, 1]):
        ctx, out, at = {}, [], 0
        for i, n in enumerate(cuts):
            soft = Mod(levels[at:at + n], dt=rp.dtype.LLR, ctx=dict(ctx, flush=i == len(cuts) - 1), rep=rp.Rep.CHANNEL)
            d = soft / code
            ctx = d.ctx
            out.append(d.data)
            at += n
        assert np.array_equal(np.concatenate(out), msg), cuts
