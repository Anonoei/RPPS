"""Align keeps a decoder's failed mask with the bits it was on"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.meta import Stream
from rpps.base.types import Rep, dtype

PERIOD, WORD = 16, 0x47

def stream(periods=40, junk=13):
    """(bits: junk, then periods of a marker and random bytes; mask: some periods marked failed)"""
    rng = np.random.default_rng(0)
    units = rng.integers(0, 256, (periods, PERIOD), dtype=np.uint8)
    units[:, 0] = WORD
    bits = np.concatenate((np.zeros(junk, bool), np.unpackbits(units).astype(bool)))
    mask = np.zeros(len(bits), bool)
    for k in (0, 3, 4, 20, periods - 1):
        mask[junk + k*PERIOD*8:junk + (k + 1)*PERIOD*8] = True
    return bits, mask

@pytest.mark.parametrize("block", [1, 100, 128, 1000, 10**6])
def test_the_mask_follows_its_bits_however_they_are_cut(block):
    bits, mask = stream()
    align = rp.sync.Align(period=PERIOD, markers=(WORD,))
    s, out, bad = Stream(1.0), [], []
    for a in range(0, len(bits), block):
        d = rp.Data(bits[a:a + block], Fs=1.0, stream=s, flush=a + block >= len(bits))
        d.failed = mask[a:a + block]
        y = d + align
        out.append(np.asarray(y.data))
        bad.append(np.zeros(len(y), bool) if y.failed is None else y.failed)
    np.testing.assert_array_equal(np.concatenate(out), bits[13:])
    np.testing.assert_array_equal(np.concatenate(bad), mask[13:])

def test_what_dvbs_could_not_correct_fails_its_check():
    p = rp.profile.load("dvbs/qpsk")
    rng = np.random.default_rng(0)
    packets = rng.integers(0, 256, (200, 188), dtype=np.uint8)
    packets[:, 0] = 0x47
    o = p.tx()(rp.Data(np.unpackbits(packets).astype(bool), Fs=1e6, sps=1, flush=True))
    x = np.asarray(o.data).copy()
    a = len(x)//2
    x[a:a + 6000] = 0.7*(rng.standard_normal(6000) + 1j*rng.standard_normal(6000)).astype(np.complex64)
    rx = p.rx()
    rx(rp.Data(x, Fs=o.Fs, sps=o.meta.sps, flush=True))
    got = rx.take_messages()
    sent = {q.tobytes() for q in packets}
    assert any(m.crc_ok is False for m in got)
    null = lambda q: q[1] & 0x1F == 0x1F and q[2] == 0xFF # (PID 0x1FFF: what the transmitter idles on)
    assert all(m.payload in sent for m in got if m.crc_ok and not null(m.payload))
