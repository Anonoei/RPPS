"""A profile with a burst step on an executor (rpps.parallel.bursts): the serial runner's messages and outputs, in order"""
import numpy as np
import pytest

import rpps as rp
from support.dect_air import RFP_S, SPS, a_field, gfsk


def capture(n=24):
    rng = np.random.default_rng(1)
    return np.concatenate([gfsk(RFP_S + a_field(4, 0, 6, 0, rng.integers(0, 2, 40)) + list(rng.integers(0, 2, 324)), lead=60) for _ in range(n)])

def receive(rx, x, block):
    out, msgs, st = [], [], None
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=1.152e6*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        out += list(rx(d))
        msgs += rx.take_messages()
    return out, msgs

def key(msgs):
    return [(m.kind, m.sample, bytes(m.payload) if m.payload is not None else b"", bool(m.crc_ok)) for m in msgs]

@pytest.mark.parametrize("executor,kw", [("inline", {}), ("thread", {"workers": 2}), ("process", {"workers": 2})])
@pytest.mark.parametrize("block", [1 << 20, 30000])
def test_the_bursts_on_an_executor_give_the_serial_runners(executor, kw, block):
    x = capture()
    p = rp.profile.load("dect/rfp")
    want_out, want = receive(p.rx(), x, block)
    rx = p.rx(parallel=rp.parallel.Parallel(executor, **kw))
    try:
        got_out, got = receive(rx, x, block)
    finally:
        rx.close()
    assert key(got) == key(want) and len([m for m in got if m.crc_ok]) == 24
    assert len(got_out) == len(want_out) and all(len(a.data) == len(b.data) and a.meta.pos == b.meta.pos for a, b in zip(got_out, want_out))

def test_a_profile_with_neither_a_region_nor_a_burst_step_refuses():
    from rpps.errors import ConfigError
    with pytest.raises(ConfigError, match="no burst step"):
        rp.profile.load("atsc/8vsb").rx(parallel=rp.parallel.Parallel("inline"))
