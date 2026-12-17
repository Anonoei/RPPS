"""Honeywell 5800 security sensors (profile/honeywell/5800) against messages received off the air, as rtl_433 reads them"""
import numpy as np
import pytest

import rpps as rp

SPS, RATE = 8, 6800.0
MESSAGES = [0x8aa99bc0d882, 0x8aa99b405b81, 0x8c7075c0ca7a, 0x8c7075404979, 0x86b88e805656]

def chips(value):
    bits = np.array([1]*15 + [1]*15 + [0] + [(value >> (47 - i)) & 1 for i in range(48)])
    return np.stack((1 - bits, bits), 1).reshape(-1) # a one is off then on

def modulate(value, seed, rate=RATE):
    c = chips(value)
    n = int(len(c)*SPS*RATE/rate)
    x = c[(np.arange(n)*rate/RATE/SPS).astype(int)].astype(float)
    x = np.concatenate((np.zeros(3000), x, np.zeros(5000)))
    rng = np.random.default_rng(seed)
    return (x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, block=1 << 30):
    rx, st, msgs = rp.profile.load("honeywell/5800").rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=RATE*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return [m for m in msgs if m.crc_ok]

def fields_of(value):
    return {"channel": value >> 44, "id": value >> 24 & 0xFFFFF, "event": value >> 16 & 0xFF}

@pytest.mark.parametrize("block", [1 << 30, 3001])
def test_messages_from_the_air(block):
    good = receive(np.concatenate([modulate(v, i) for i, v in enumerate(MESSAGES)]), block)
    assert [{k: m.fields[k] for k in ("channel", "id", "event")} for m in good] == [fields_of(v) for v in MESSAGES]

@pytest.mark.parametrize("rate", [RATE*0.91, RATE*1.1])
def test_a_sensor_with_its_clock_a_tenth_off(rate):
    assert len(receive(modulate(MESSAGES[0], 9, rate))) == 1

def test_zero_bits_are_not_taken_for_the_sync_word_inverted():
    tx = rp.profile.load("honeywell/5800").tx()
    want = {"channel": 8, "id": 0, "event": 0}
    sent = tx([rp.Data(np.zeros(0, bool), Fs=RATE, sps=1)], fields=want)
    x = np.concatenate([np.asarray(o.data) for o in (sent, tx.flush()) if o is not None])
    good = receive(np.concatenate((np.zeros(3000), x, np.zeros(5000))).astype(np.complex64))
    assert [{k: m.fields[k] for k in want} for m in good] == [want]

@pytest.mark.parametrize("value", MESSAGES)
def test_the_transmitter_sends_what_was_on_the_air(value):
    tx = rp.profile.load("honeywell/5800").tx()
    sent = tx([rp.Data(np.zeros(0, bool), Fs=RATE, sps=1)], fields=fields_of(value))
    x = np.concatenate([np.abs(np.asarray(o.data)) for o in (sent, tx.flush()) if o is not None])
    want = "".join(map(str, chips(value)))
    assert any(want in "".join("1" if v > 0.5*x.max() else "0" for v in x[k::SPS]) for k in range(SPS))
