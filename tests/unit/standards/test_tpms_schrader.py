"""Schrader tyre pressure sensors (profile/tpms/schrader) against messages received off the air, as rtl_433 reads them"""
import numpy as np
import pytest

import rpps as rp

SPS, RATE = 8, 8165.0
MESSAGES = [0x36703a38b2004949, 0x36703a38b2524a66, 0x30403a38b2004a29, 0x30703a38b24d4a3e, 0x30403a38b203491f]

def chips(value):
    bits = np.array([0, 0, 0] + [(value >> (63 - i)) & 1 for i in range(64)])
    return np.concatenate(([1, 1, 1, 1], np.stack((bits, 1 - bits), 1).reshape(-1))) # a one is on then off

def modulate(value, seed):
    x = np.repeat(chips(value), SPS).astype(float)
    x = np.concatenate((np.zeros(3000), x, np.zeros(5000)))
    rng = np.random.default_rng(seed)
    return (x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def fields_of(value):
    return {"flags": value >> 52 & 0xFF, "id": value >> 24 & 0xFFFFFFF, "pressure": value >> 16 & 0xFF,
            "temperature": value >> 8 & 0xFF}

@pytest.mark.parametrize("block", [1 << 30, 3001])
def test_messages_from_the_air(block):
    x = np.concatenate([modulate(v, i) for i, v in enumerate(MESSAGES)])
    rx, st, msgs = rp.profile.load("tpms/schrader").rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=RATE*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    assert [{k: m.fields[k] for k in fields_of(0)} for m in msgs if m.crc_ok] == [fields_of(v) for v in MESSAGES]

@pytest.mark.parametrize("value", MESSAGES)
def test_the_transmitter_sends_what_was_on_the_air(value):
    tx = rp.profile.load("tpms/schrader").tx()
    sent = tx([rp.Data(np.zeros(0, bool), Fs=RATE, sps=1)], fields=fields_of(value))
    x = np.concatenate([np.abs(np.asarray(o.data)) for o in (sent, tx.flush()) if o is not None])
    want = "".join(map(str, chips(value)))
    assert any(want in "".join("1" if v > 0.5*x.max() else "0" for v in x[k::SPS]) for k in range(SPS))
