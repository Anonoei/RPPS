"""Oregon Scientific weather sensors, protocols 1 and 2.1 (profile/oregon/v1, profile/oregon/v2) against messages
received off the air, as rtl_433 reads them"""
import numpy as np
import pytest

import rpps as rp

SPS, RATE = 8, 2048.0
# The nibbles each sensor sent (to the checksum, then the byte after it), and its readings
SENSORS = {
    "BTHGN129": ("5D5314F02020354EC0195", 0xA7, dict(sensor=0x5D53, channel=1, device=244, temperature=20.2, humidity=53, pressure=1012)),
    "BTHR918": ("5D50041122208546D30A4", None, dict(sensor=0x5D50, channel=0, device=20, temperature=22.2, humidity=58, pressure=1009)),
    "BHTR968": ("5D60072090205445913B4", 0xED, dict(sensor=0x5D60, channel=0, device=39, temperature=20.9, humidity=45, pressure=1005)),
    "RTGN318": ("DCC314386420344F4", 0xF4, dict(sensor=0xDCC3, channel=1, device=52, temperature=24.6, humidity=43)),
}

def frame_chips(name):
    nibbles, extra, _ = SENSORS[name]
    values = [int(c, 16) for c in nibbles] + ([] if extra is None else [extra & 15, extra >> 4])
    bits = [1]*16 + [0, 1, 0, 1] + [v >> k & 1 for v in values for k in range(4)]
    return "".join("0110" if b else "1001" for b in bits)

@pytest.mark.parametrize("name", SENSORS)
def test_received_twice(name):
    c = "0"*600 + frame_chips(name) + "0"*24 + frame_chips(name) + "0"*900
    x = np.repeat([int(v) for v in c], SPS).astype(float)
    rng = np.random.default_rng(5)
    x = (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    rx = rp.profile.load("oregon/v2").rx()
    rx(rp.Data(x, Fs=RATE*SPS, sps=SPS, flush=True))
    want = SENSORS[name][2]
    got = [{k: m.fields[k] for k in want} for m in rx.take_messages() if m.crc_ok is not False]
    assert got == [want]*2

@pytest.mark.parametrize("name", SENSORS)
def test_the_transmitter_sends_what_was_on_the_air(name):
    nibbles, extra, readings = SENSORS[name]
    at = {7: "flags", 14: "n14", **({17: "n17", 18: "n18"} if "pressure" in readings else {})} # (what is not a reading)
    fields = dict(readings, extra=extra or 0, **{k: int(nibbles[i], 16) for i, k in at.items()})
    tx = rp.profile.load("oregon/v2").tx()
    sent = tx(rp.Data(np.zeros(0, bool), Fs=RATE, sps=1, flush=True), fields=fields)
    x = np.abs(np.asarray(sent.data))
    assert any(frame_chips(name) in "".join("1" if v > 0.5*x.max() else "0" for v in x[k::SPS]) for k in range(SPS))

# Protocol 1: the four bytes one sensor sent, and its readings
V1_SPS, V1_RATE = 8, 682.6
V1_NIBBLES = [9, 0, 6, 9, 3, 0, 2, 10]
V1 = dict(sensor_id=9, channel=1, temperature=39.6, battery_ok=1)

def frame_chips_v1():
    bits = [v >> k & 1 for v in V1_NIBBLES for k in range(4)]
    return "10"*11 + "1000" + "11110000" + "".join("10" if b else "01" for b in bits)

def test_received_twice_v1():
    c = "0"*400 + frame_chips_v1() + "0"*72 + frame_chips_v1() + "0"*600
    x = np.repeat([int(v) for v in c], V1_SPS).astype(float)
    rng = np.random.default_rng(6)
    x = (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    rx = rp.profile.load("oregon/v1", rate=V1_RATE).rx()
    rx(rp.Data(x, Fs=V1_RATE*V1_SPS, sps=V1_SPS, flush=True))
    assert [{k: m.fields[k] for k in V1} for m in rx.take_messages() if m.crc_ok is not False] == [V1]*2

def test_the_transmitter_sends_what_was_on_the_air_v1():
    tx = rp.profile.load("oregon/v1").tx()
    sent = tx(rp.Data(np.zeros(0, bool), Fs=V1_RATE, sps=1, flush=True), fields=V1)
    x = np.abs(np.asarray(sent.data))
    want = frame_chips_v1().rstrip("0")
    assert any(want in "".join("1" if v > 0.5*x.max() else "0" for v in x[k::V1_SPS]) for k in range(V1_SPS))
