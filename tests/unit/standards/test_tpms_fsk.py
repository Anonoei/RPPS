"""Ford and Toyota tyre pressure sensors (profile/tpms/ford, tpms/toyota) against messages received off the air, as rtl_433
reads them"""
import numpy as np
import pytest

import rpps as rp

SPS = 12

def bits_of(data):
    return [(b >> (7 - i)) & 1 for b in data for i in range(8)]

def crc8(data, c=0x80):
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ 7 if c & 0x80 else c << 1) & 0xFF
    return c

def ford(identity, pressure, temperature, flags):
    data = identity.to_bytes(4, "big") + bytes([pressure, temperature, flags])
    data += bytes([sum(data) & 0xFF])
    chips = [c for b in bits_of(data) for c in ((1, 0) if b else (0, 1))]
    return [0, 1]*24 + [0, 1, 1, 0] + chips

def toyota(identity, pressure, temperature):
    word = identity << 32 | 1 << 31 | pressure << 23 | temperature << 15 | (pressure ^ 0xFF)
    data = word.to_bytes(8, "big")
    data += bytes([crc8(data)])
    chips, level = [], 1 # the sync ends high: the first bit opens with a change to low
    for b in bits_of(data): # a change at every bit's start, and in the middle of a 0
        level ^= 1
        chips.append(level)
        level ^= 1 - b
        chips.append(level)
    sync = [int(c) for c in "01010101001111"]
    return [0, 1]*4 + sync + chips

CASES = {
    "ford": (19230.0, 90e3, ford, [
        ({"id": 1169895951, "pressure": 106, "temperature": 212, "flags": 70}, (1169895951, 106, 212, 70)),
        ({"id": 1161888688, "pressure": 135, "temperature": 203, "flags": 70}, (1161888688, 135, 203, 70)),
        ({"id": 1171458921, "pressure": 138, "temperature": 193, "flags": 70}, (1171458921, 138, 193, 70)),
    ]),
    "toyota": (20150.0, 48e3, toyota, [
        ({"id": 4040535779, "status": 1, "pressure": 165, "temperature": 69, "status2": 0, "inverted": 90}, (4040535779, 165, 69)),
        ({"id": 4040589716, "status": 1, "pressure": 161, "temperature": 63, "status2": 0, "inverted": 94}, (4040589716, 161, 63)),
        ({"id": 4040589758, "status": 1, "pressure": 164, "temperature": 67, "status2": 0, "inverted": 91}, (4040589758, 164, 67)),
    ]),
}

def modulate(chips, rate, sep, seed, offset):
    f = np.repeat(2.0*np.array(chips) - 1, SPS)*sep/2 + offset
    x = np.exp(2j*np.pi*np.cumsum(f)/(rate*SPS))
    x = np.concatenate((np.zeros(3000), x, np.zeros(5000)))
    rng = np.random.default_rng(seed)
    return (x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def test_the_profiles():
    assert {f"tpms/{n}" for n in CASES} == {"tpms/ford", "tpms/toyota"}

@pytest.mark.parametrize("sensor", sorted(CASES))
@pytest.mark.parametrize("block", [1 << 30, 3001])
def test_messages_from_the_air(sensor, block):
    rate, sep, build, messages = CASES[sensor]
    x = np.concatenate([modulate(build(*v), rate, sep, i, -9e3) for i, (_, v) in enumerate(messages)])
    rx, st, msgs = rp.profile.load(f"tpms/{sensor}").rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=rate*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    want = [f for f, _ in messages]
    assert [{k: m.fields[k] for k in want[0]} for m in msgs if m.crc_ok] == want

@pytest.mark.parametrize("sensor", sorted(CASES))
def test_the_transmitter_sends_what_was_on_the_air(sensor):
    rate, sep, build, messages = CASES[sensor]
    for fields, v in messages:
        tx = rp.profile.load(f"tpms/{sensor}").tx()
        sent = tx([rp.Data(np.zeros(0, bool), Fs=rate, sps=1)], fields=fields)
        x = np.concatenate([np.asarray(o.data) for o in (sent, tx.flush()) if o is not None])
        f = np.angle(x[1:]*np.conj(x[:-1]))
        chips = build(*v)
        tail = "".join(map(str, chips[-(128 if sensor == "ford" else 144):]))
        read = ["".join("1" if s > 0 else "0" for s in f[k::SPS]) for k in range(SPS)]
        if sensor == "toyota": # with the sync before it: the polarity after the sync is the sensor's
            tail = "01010101001111" + tail
        assert any(tail in r for r in read)
