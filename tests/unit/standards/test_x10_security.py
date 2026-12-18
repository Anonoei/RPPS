"""X10 security sensors (profile/x10/security) against messages received off the air, as rtl_433 reads them"""
import numpy as np
import pytest

import rpps as rp

SPS, RATE = 32, 1761.0
MESSAGES = [(0xF5, 0x84, 0x8E), (0xF5, 0x04, 0x8E), (0x31, 0x81, 0x33), (0x31, 0x05, 0x33)]

def chips(high, code, low):
    data = [high, high ^ 0x0F, code, code ^ 0xFF, low]
    bits = [(b >> (7 - i)) & 1 for b in data for i in range(8)]
    bits.append(sum(bits) & 1)
    return [1]*16 + [0]*8 + [c for b in bits for c in ([1, 0, 0, 0] if b else [1, 0])] + [1]

def modulate(message, seed):
    x = np.repeat(chips(*message), SPS).astype(float)
    x = np.concatenate((np.zeros(9000), x, np.zeros(12000)))
    rng = np.random.default_rng(seed)
    return (x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

@pytest.mark.parametrize("block", [1 << 30, 9001])
def test_messages_from_the_air(block):
    x = np.concatenate([modulate(m, i) for i, m in enumerate(MESSAGES)])
    rx, st, msgs = rp.profile.load("x10/security").rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=RATE*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    got = [(m.fields["id_high"], m.fields["code"], m.fields["id_low"]) for m in msgs if m.crc_ok]
    assert got == MESSAGES

@pytest.mark.parametrize("message", MESSAGES)
def test_the_transmitter_sends_what_was_on_the_air(message):
    tx = rp.profile.load("x10/security").tx()
    fields = dict(zip(("id_high", "code", "id_low"), message))
    sent = tx([rp.Data(np.zeros(0, bool), Fs=RATE, sps=1)], fields=fields)
    x = np.concatenate([np.abs(np.asarray(o.data)) for o in (sent, tx.flush()) if o is not None])
    want = "".join(map(str, chips(*message)))
    assert any(want in "".join("1" if v > 0.5*x.max() else "0" for v in x[k::SPS]) for k in range(SPS))
