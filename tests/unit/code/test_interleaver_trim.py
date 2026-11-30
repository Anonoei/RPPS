"""A Forney deinterleaver that drops its start-up, and a marker the channel does not carry"""
import numpy as np

import rpps as rp

def test_a_trimmed_deinterleaver_gives_the_first_byte_first(rng):
    tx = rp.code.load("interleave/forney/52_4")
    data = rng.integers(0, 256, 207*80, dtype=np.uint8)
    delay = tx.encoder.delay
    assert delay == 51*52*4
    sent = (rp.Data(np.concatenate((data, np.zeros(delay, np.uint8))), flush=True)*tx).data
    for cut in (len(sent), 8*1000, 8*52*3):
        rx = rp.code.load("interleave/forney/52_4", trim=True)
        ctx, out = {}, []
        for i in range(0, len(sent), cut):
            d = rp.Data(sent[i:i + cut], ctx=ctx, flush=i + cut >= len(sent))/rx
            ctx = d.ctx
            out.append(d.data)
        back = np.packbits(np.concatenate(out))
        assert np.array_equal(back[:len(data)], data), cut

def test_a_restored_marker_goes_back_on_receive(rng):
    marker = rp.code.Marker("0x47", 8, length=1496, restore=True)
    packets = rng.integers(0, 256, (5, 188), dtype=np.uint8)
    packets[:, 0] = 0x47
    sent = rp.Data(packets.reshape(-1), flush=True)*marker
    assert np.array_equal(np.packbits(sent.data).reshape(5, 187), packets[:, 1:])
    back = sent/marker
    assert np.array_equal(np.packbits(back.data).reshape(5, 188), packets)
    sent.failed = np.repeat(np.arange(5) == 2, 1496)
    assert np.array_equal((sent/marker).failed.reshape(5, 1504).any(axis=1), np.arange(5) == 2)
