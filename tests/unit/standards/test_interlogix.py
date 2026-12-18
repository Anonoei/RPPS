"""Interlogix / GE / UTC security sensors (profile/interlogix/sensor) against messages received off the air, as rtl_433 reads
them, and the marker pulse of the prefix line code that they use"""
import numpy as np
import pytest

import rpps as rp

SPS, RATE = 8, 8197.0
MESSAGES = [{"id": 0xAA707, "type": 4, "state": 10369}, {"id": 0xAA707, "type": 4, "state": 11138}]

def chips(id, type, state):
    bits = [(id >> i) & 1 for i in range(20)] + [(type >> i) & 1 for i in range(4)] + [(state >> i) & 1 for i in range(15)]
    ones = (1 + sum(bits)) % 8
    bits += [1 - sum(bits[1::2]) % 2, 1 - sum(bits[0::2]) % 2, 0, 1] + [(ones >> (2 - i)) & 1 for i in range(3)]
    words = [[1, 0, 0] if b else [1, 0] for b in bits]
    words[42] = [1, 1, 1] + words[42]
    return [1]*9 + [0] + [1, 0]*11 + [1, 0, 0] + [c for w in words for c in w] + [1]

def modulate(on, seed):
    x = np.repeat(on, SPS).astype(float)
    x = np.concatenate((np.zeros(4000), x, np.zeros(6000)))
    rng = np.random.default_rng(seed)
    return (x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, block=1 << 30):
    rx, st, msgs = rp.profile.load("interlogix/sensor").rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=RATE*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

@pytest.mark.parametrize("block", [1 << 30, 4001])
def test_messages_from_the_air(block):
    x = np.concatenate([modulate(chips(**m), i) for i, m in enumerate(MESSAGES)])
    msgs = receive(x, block)
    assert [{k: m.fields[k] for k in MESSAGES[0]} for m in msgs if m.crc_ok is not False] == MESSAGES

def test_a_message_with_a_wrong_parity_fails():
    on = chips(**MESSAGES[0])
    start = 35
    assert on[start:start + 3] == [1, 0, 0] # (the number's first bit, a 1)
    on = on[:start] + [1, 0] + on[start + 3:]
    assert [m.crc_ok for m in receive(modulate(on, 9))] == [False]

@pytest.mark.parametrize("message", MESSAGES)
def test_the_transmitter_sends_what_was_on_the_air(message):
    tx = rp.profile.load("interlogix/sensor").tx()
    sent = tx([rp.Data(np.zeros(0, bool), Fs=RATE, sps=1)], fields=message)
    x = np.concatenate([np.abs(np.asarray(o.data)) for o in (sent, tx.flush()) if o is not None])
    want = "".join(map(str, chips(**message)))
    assert any(want in "".join("1" if v > 0.5*x.max() else "0" for v in x[k::SPS]) for k in range(SPS))

def test_marks_go_before_their_bit_in_every_frame():
    line = rp.code.Line("prefix", ["10", "100"], marks={"every": 4, "at": 2, "chips": "111"})
    bits = np.array([0, 1, 0, 0, 1, 0, 1, 1], bool)
    sent = "".join(str(int(v)) for v in np.asarray((rp.Data(bits)*line).data))
    assert sent == "10" "100" "11110" "10" + "100" "10" "111100" "100"

@pytest.mark.parametrize("marks", [{"every": 4, "at": 4, "chips": "1"}, {"every": 4, "at": 1}, {"every": 4, "at": 1, "chips": "x"}])
def test_marks_that_cannot_be(marks):
    with pytest.raises(ValueError, match="marks"):
        rp.code.Line("prefix", ["10", "100"], marks=marks)
