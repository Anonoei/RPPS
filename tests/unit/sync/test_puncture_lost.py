"""A receiver that starts before its signal, or slips in it: the timing and the puncture phase are found again"""
import numpy as np
import pytest

import rpps as rp


def _run(stage, soft, cut):
    st = stage.new_state(rp.Data(soft[:1]).meta)
    out = []
    for a in range(0, len(soft), cut):
        meta = rp.Data(soft[a:a + cut], flush=a + cut >= len(soft)).meta
        meta.flush = a + cut >= len(soft)
        out.append(stage.step(soft[a:a + cut], st, meta))
    return np.concatenate(out)

@pytest.mark.parametrize("name", ("conv/k7_171_133/1_2", "conv/k7_171_133/3_4"))
def test_a_slip_is_found_and_put_right(name):
    """Values lost part way: the phase chosen no longer fits, and is searched for anew, the same however the stream is
    cut; what comes after decodes"""
    rng, code = np.random.default_rng(1), rp.code.load(name)
    bits = rng.integers(0, 2, 600_000).astype(bool)
    sent = np.asarray(rp.Data(bits, flush=True) * code)
    soft = (1.0 - 2.0*sent + 0.3*rng.standard_normal(len(sent))).astype(np.float32)
    cut_at = len(soft)//2
    slipped = np.concatenate((soft[:cut_at], soft[cut_at + 1:])) # (one value lost: the phase is off from here on)
    whole = _run(rp.sync.Puncture(code), slipped, len(slipped))
    np.testing.assert_array_equal(_run(rp.sync.Puncture(code), slipped, 7001), whole)
    got = np.asarray(rp.Data(whole < 0, flush=True) / code).astype(bool)
    tail = got[-100_000:-200]
    packed = np.packbits(bits).tobytes()
    assert any(np.packbits(tail[k:k + 4000 + 7]).tobytes()[:400] in packed for k in range(8))

@pytest.mark.parametrize("dt", (np.float32, bool))
def test_nothing_of_the_inputs_type_while_searching(dt):
    stage = rp.sync.Puncture(rp.code.load("conv/k7_171_133/3_4"))
    x = np.ones(1000, dt)
    meta = rp.Data(x).meta
    meta.flush = False
    y = stage.step(x, stage.new_state(meta), meta)
    assert len(y) == 0 and y.dtype == x.dtype

@pytest.mark.parametrize("offset", (0.0, -49e3))
def test_a_receiver_started_on_noise_receives_the_signal_that_follows(offset):
    """DVB-S, 1 MBd: 0.3 s of noise before the carrier, the carrier off as a survey's estimate leaves it"""
    rng = np.random.default_rng(3)
    p = rp.profile.load("dvbs/qpsk_3_4", sps=4)
    pk = rng.integers(0, 256, (900, 188)).astype(np.uint8)
    pk[:, 0] = 0x47
    x = np.asarray(p.tx()(rp.Data(np.unpackbits(pk.ravel()).astype(bool), Fs=1e6, sps=1, flush=True)).data, np.complex64)
    x = x/np.sqrt(np.mean(np.abs(x)**2))
    x = np.concatenate((np.zeros(1_200_000, np.complex64), x))
    x = x + 0.05*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x))).astype(np.complex64)
    x = x*np.exp(2j*np.pi*((offset/4e6*np.arange(len(x))) % 1.0)).astype(np.complex64)
    dec = rp.profile.Decoder("dvbs/qpsk_3_4", 4e6, baud=1e6)
    msgs = []
    for a in range(0, len(x), 65536):
        msgs += dec.feed(x[a:a + 65536])
    msgs += dec.close()
    assert sum(m.crc_ok is not False for m in msgs) > 700
