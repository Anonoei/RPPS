"""Somfy RTS remotes (profile/somfy/rts) against frames received off the air, as rtl_433 reads them"""
import numpy as np
import pytest

import rpps as rp

SPS, RATE = 8, 3106.0
NAMES = ("seed", "control", "counter", "address")
FRAMES = [(167, 4, 160, 0xAAC437), (161, 4, 9, 0xABC437), (162, 6, 10, 0xABC437)]

def units(seed, control, counter, address, periods=7):
    data = [seed, control << 4, counter >> 8, counter & 0xFF, address >> 16, address >> 8 & 0xFF, address & 0xFF]
    check = 0
    for b in data:
        check ^= b ^ b >> 4
    data[1] |= check & 15
    for i in range(1, 7):
        data[i] ^= data[i - 1]
    bits = [(b >> (7 - i)) & 1 for b in data for i in range(8)]
    return ([1]*8 + [0]*8)*periods + [1]*15 + [0]*2 + [c for b in bits for c in ([0, 0, 1, 1] if b else [1, 1, 0, 0])]

def modulate(frame, periods, seed):
    x = np.repeat(units(*frame, periods=periods), SPS).astype(float)
    x = np.concatenate((np.zeros(3000), x, np.zeros(5000)))
    rng = np.random.default_rng(seed)
    return (x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

@pytest.mark.parametrize("periods, block", [(7, 1 << 30), (2, 1 << 30), (7, 7001)])
def test_frames_from_the_air(periods, block):
    x = np.concatenate([modulate(f, periods, i) for i, f in enumerate(FRAMES)])
    rx, st, msgs = rp.profile.load("somfy/rts").rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=RATE*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    assert [tuple(m.fields[k] for k in NAMES) for m in msgs if m.crc_ok is not False] == FRAMES

@pytest.mark.parametrize("frame", FRAMES)
def test_the_transmitter_sends_what_was_on_the_air(frame):
    tx = rp.profile.load("somfy/rts").tx()
    sent = tx([rp.Data(np.zeros(0, bool), Fs=RATE, sps=1)], fields=dict(zip(NAMES, frame)))
    x = np.concatenate([np.abs(np.asarray(o.data)) for o in (sent, tx.flush()) if o is not None])
    want = "".join(map(str, units(*frame)))
    assert any(want in "".join("1" if v > 0.5*x.max() else "0" for v in x[k::SPS]) for k in range(SPS))
