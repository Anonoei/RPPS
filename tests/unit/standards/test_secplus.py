"""Chamberlain Security+ remotes (profile/secplus/v1, profile/secplus/v2) against presses received off the air, as
rtl_433 reads them"""
import numpy as np
import pytest

import rpps as rp

SPS, RATE = 16, 2000.0
# The two halves of one press as received: 21 base-3 digits each, the first naming the half (0, then 2)
HALVES = ("000100010011001100010001011100110001000101110001001101110001001101110001000101110111",
          "011100110011011101110011000101110001011100010011000101110111001101110111001100010111")
FIELDS = {"fixed": 1846948897, "rolling": 2320615320}

def press():
    a, b = HALVES
    return a + "0"*117 + b

def modulate():
    quiet = "0"*400
    c = quiet + press() + "0"*116 + press() + quiet
    x = np.repeat([int(v) for v in c], SPS).astype(float)
    rng = np.random.default_rng(3)
    return (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

@pytest.mark.parametrize("block", [1 << 30, 9001])
def test_received(block):
    x = modulate()
    rx, st, msgs = rp.profile.load("secplus/v1").rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=RATE*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    got = [{k: m.fields[k] for k in FIELDS} for m in msgs if m.crc_ok is not False]
    assert got == [FIELDS, FIELDS]

def test_the_transmitter_sends_what_was_on_the_air():
    tx = rp.profile.load("secplus/v1").tx()
    sent = tx(rp.Data(np.zeros(0, bool), Fs=RATE, sps=1, flush=True), fields=FIELDS)
    x = np.abs(np.asarray(sent.data))
    want = press().strip("0")
    assert any(want in "".join("1" if v > 0.5*x.max() else "0" for v in x[k::SPS]) for k in range(SPS))

# The two halves of one 2.0 press as received, preamble and Manchester chips
HALVES_2 = ("1010101010101010101010101010101001010101101010101001101010101001010110010110101010010101100110100110011010010110100110101001",
            "1010101010101010101010101010101001010101100110100110100101100110100101011010011001011010101010011001011001011001011001101001")
FIELDS_2 = {"fixed": 70678577664, "rolling": 240124739}

def press_2():
    return HALVES_2[0] + "0"*33 + HALVES_2[1]

def test_received_2():
    sps, rate = 8, 4000.0
    quiet = "0"*600
    c = quiet + press_2() + "0"*33 + press_2() + "0"*33 + press_2() + quiet
    x = np.repeat([int(v) for v in c], sps).astype(float)
    rng = np.random.default_rng(4)
    x = (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    rx = rp.profile.load("secplus/v2").rx()
    rx(rp.Data(x, Fs=rate*sps, sps=sps, flush=True))
    got = [{k: m.fields[k] for k in FIELDS_2} for m in rx.take_messages() if m.crc_ok is not False]
    assert got == [FIELDS_2]*3

def test_the_transmitter_sends_what_was_on_the_air_2():
    tx = rp.profile.load("secplus/v2").tx()
    sent = tx(rp.Data(np.zeros(0, bool), Fs=4000.0, sps=1, flush=True), fields=FIELDS_2)
    x = np.abs(np.asarray(sent.data))
    got = ["".join("1" if v > 0.5*x.max() else "0" for v in x[k::8]) for k in range(8)]
    first, second = HALVES_2
    assert any(first in g and second in g for g in got)
