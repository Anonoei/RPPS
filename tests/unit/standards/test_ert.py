"""Itron ERT meter messages (profile/ert/scm, scm_plus, idm) against messages received off the air, as rtl_433 reads them"""
import numpy as np
import pytest

import rpps as rp

SPS, RATE = 8, 32768.0

def bits_of(value, n):
    return np.array([(value >> (n - 1 - i)) & 1 for i in range(n)], np.uint8)

def octets(data):
    return np.unpackbits(np.frombuffer(data, np.uint8))

SCM = bits_of(0xf95306b00b17ea5bebc9dbfc, 96)
SCM_PLUS = bits_of(0x16a31eab0410d35b00001ae3490039be, 128)
IDM_PAYLOAD = bytes.fromhex("000000000000000000000000000000000000000000000000000000008000000000000000000000200000000000000000000008000001dceaba")
CASES = {
    "ert/scm": (21, {"id_high": 3, "tamper_physical": 2, "type": 12, "tamper_encoder": 0, "consumption": 727018, "id": 6024137}),
    "ert/scm_plus": (16, {"protocol": 0x1E, "type": 0xAB, "id": 68211547, "consumption": 6883, "tamper": 0x4900}),
    "ert/idm": (32, {"packet_type": 0x1C, "packet_length": 92, "version": 4, "type": 23, "id": 11278109, "interval_count": 246,
                 "programming_state": 188, "async_count": 0, "outage_flags": 0, "last_consumption": 339972}),
}

def crc16(bits):
    c = 0xFFFF
    for b in bits:
        top = (c >> 15) ^ int(b)
        c = (c << 1) & 0xFFFF
        if top:
            c ^= 0x1021
    return bits_of(c ^ 0xFFFF, 16)

def message(name):
    if name == "ert/scm":
        return SCM
    if name == "ert/scm_plus":
        return SCM_PLUS
    head = (bits_of(0x1C5CC60417, 40), bits_of(11278109, 32), bits_of(246, 8), bits_of(188, 8),
            bits_of(0x020100EF0900, 48), bits_of(0, 16), bits_of(0, 48), bits_of(339972, 32))
    body = np.concatenate(head + (octets(IDM_PAYLOAD),))
    return np.concatenate((bits_of(0x555516A3, 32), body, crc16(body)))

def chips(bits):
    return np.stack((bits, 1 - bits), 1).reshape(-1) # a one is on then off

def modulate(bits, seed, rate=RATE):
    c = chips(bits)
    n = int(len(c)*SPS*RATE/rate)
    x = c[(np.arange(n)*rate/RATE/SPS).astype(int)].astype(float)
    x = np.concatenate((np.zeros(3000), x, np.zeros(5000)))
    rng = np.random.default_rng(seed)
    return (x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(name, x, block=1 << 30):
    rx, st, msgs = rp.profile.load(name).rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=RATE*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return [m for m in msgs if m.crc_ok]

@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("block", [1 << 30, 7001])
def test_messages_from_the_air(name, block):
    good = receive(name, np.concatenate([modulate(message(name), 1), modulate(message(name), 2)]), block)
    assert len(good) == 2
    for m in good:
        assert {k: m.fields[k] for k in CASES[name][1]} == CASES[name][1]

@pytest.mark.parametrize("rate", [RATE*0.99, RATE*1.01])
def test_a_meter_with_its_clock_a_percent_off(rate):
    assert len(receive("ert/idm", modulate(message("ert/idm"), 4, rate))) == 1

@pytest.mark.parametrize("name", CASES)
def test_the_transmitter_sends_what_was_on_the_air(name):
    bits, (pre, fields) = message(name), CASES[name]
    tx = rp.profile.load(name).tx()
    payload = octets(IDM_PAYLOAD).astype(bool) if name == "ert/idm" else np.zeros(0, bool)
    if name == "ert/idm":
        fields = fields | {"tamper": 0x020100EF0900}
    sent = tx([rp.Data(payload, Fs=RATE, sps=1)], fields=fields)
    x = np.concatenate([np.abs(np.asarray(o.data)) for o in (sent, tx.flush()) if o is not None])
    want = "".join(map(str, chips(bits)))
    assert any(want in "".join("1" if v > 0.5*x.max() else "0" for v in x[k::SPS]) for k in range(SPS))
