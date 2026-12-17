"""Efergy e2 electricity transmitters (profile/efergy/e2) against messages received off the air, as rtl_433 reads them"""
import numpy as np
import pytest

import rpps as rp

SPS, RATE, SEP = 16, 15310.0, 96e3
NAMES = ("start", "id_low", "id_high", "flags", "value", "exponent")
MESSAGES = [(11, 52, 234, 64, 20315, 0), (11, 52, 234, 64, 20643, 0)]

def chips(start, low, high, flags, value, exponent):
    data = bytes([start, low, high, flags, value >> 8, value & 0xFF, exponent])
    data += bytes([sum(data) & 0xFF])
    bits = [(b >> (7 - i)) & 1 for b in data for i in range(8)]
    return [1]*8 + [c for b in bits for c in ([0, 1, 1] if b else [0, 0, 1])]

def modulate(message, seed):
    c = [0]*24 + chips(*message) + [0]*12
    x = np.exp(2j*np.pi*np.cumsum(np.repeat(2.0*np.array(c) - 1, SPS)*SEP/2 - 9e3)/(RATE*SPS))
    x = np.concatenate((np.zeros(6000), x, np.zeros(9000)))
    rng = np.random.default_rng(seed)
    return (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

@pytest.mark.parametrize("block", [1 << 30, 5003])
def test_messages_from_the_air(block):
    x = np.concatenate([modulate(m, i) for i, m in enumerate(MESSAGES)])
    rx, st, msgs = rp.profile.load("efergy/e2").rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=RATE*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    assert [tuple(m.fields[k] for k in NAMES) for m in msgs if m.crc_ok] == MESSAGES

@pytest.mark.parametrize("message", MESSAGES)
def test_the_transmitter_sends_what_was_on_the_air(message):
    tx = rp.profile.load("efergy/e2").tx()
    sent = tx([rp.Data(np.zeros(0, bool), Fs=RATE, sps=1)], fields=dict(zip(NAMES, message)))
    x = np.concatenate([np.asarray(o.data) for o in (sent, tx.flush()) if o is not None])
    f = np.angle(x[1:]*np.conj(x[:-1]))
    want = "".join(map(str, chips(*message)))
    assert any(want in "".join("1" if v > 0 else "0" for v in f[k::SPS]) for k in range(SPS))
