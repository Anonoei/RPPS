"""Vaisala RS41 (profile/rs41/frame) against a frame received off the air (sigidwiki's recording, as rs1729's rs41mod reads it)"""
import numpy as np
import pytest

import rpps as rp

SPS, RATE = 8, 4800.0
FRAME = bytes.fromhex(
         "8635f44093df1a60cf2c6107bf6b8b9104eed59a2c5244af817e5e261ac43f0705bfa3aa00443645fdead174c5d276e45375dbdd04e00664"
         "0f7928a50055343334353234351b00000000001d00002f0003320b4314e816c345288cc3094b36434ff64a19e07a2a57a40263110215ff02"
         "bc6808bf4507675608ecb90264110214ff02000000000000000000000000000000717e7c1eff08c8e27c1e01f315f902f504fa09abff00ff"
         "00ff00ff00ff00ff00ff003e737d59a2ae3101ff47000000ac64002fb3eb0e34e50071376008dfb0005eea2e08935fff44ac021ce50bffff"
         "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000f0807b150d254a18"
         "e4cc7a0721e62d1cdefff0ff1a000414974a8576110000000000000000000000000000000000ecc7")
MASK = bytes.fromhex("96833e51b14908983205590ef944c6262160c2ea795d6da15469470cdce85cf1"
                     "f776827f0799a22c937c3063f5102e61d0bcb4b606aaf423786e3baebf7b4cc1")
AIR = np.unpackbits(np.frombuffer(FRAME, np.uint8) ^ np.tile(np.frombuffer(MASK, np.uint8), 5), bitorder="little")
BLOCKS = [("status", 57, 40), ("measurements", 101, 42), ("gps_time", 147, 30), ("gps_raw", 181, 89), ("gps_position", 274, 21),
          ("empty", 299, 17)]

def modulate(bits, seed, rate=RATE):
    bits = np.concatenate((np.tile([0, 1], 40), bits, np.tile([0, 1], 4)))
    n = int(len(bits)*SPS*RATE/rate)
    nrz = 2.0*bits[(np.arange(n)*rate/RATE/SPS).astype(int)] - 1
    t = np.arange(-2*SPS, 2*SPS + 1)/SPS
    g = np.exp(-t**2/(2*(np.sqrt(np.log(2))/np.pi)**2))
    x = np.exp(1j*np.pi*np.cumsum(np.convolve(nrz, g/g.sum(), "same"))/SPS)
    x = np.concatenate((np.zeros(4000), x, np.zeros(6000)))
    rng = np.random.default_rng(seed)
    return (x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, block=1 << 30):
    rx, st, msgs = rp.profile.load("rs41/frame").rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=RATE*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

@pytest.mark.parametrize("block", [1 << 30, 7001])
def test_a_frame_from_the_air(block):
    good = {m.kind: m for m in receive(np.concatenate([modulate(AIR, 1), modulate(AIR, 2)]), block) if m.crc_ok}
    assert set(good) == {name for name, _, _ in BLOCKS}
    for name, at, n in BLOCKS:
        assert bytes(good[name].payload) == FRAME[at + 2:at + 2 + n]
    assert good["status"].fields["payload"] == {"frame": 165, "serial": "U4345245", "battery": pytest.approx(2.7)}
    where = good["gps_position"].fields["payload"]
    assert (where["x"], where["y"], where["z"]) == pytest.approx((4075123.33, 1254883.56, 4727700.81))

def test_octets_in_error_are_corrected():
    bits = AIR.copy()
    for octet in range(70, 70 + 20): # ten in each of the two codewords
        bits[8*octet:8*octet + 8] ^= 1
    assert len([m for m in receive(modulate(bits, 3)) if m.crc_ok]) == 6

def test_the_transmitter_sends_what_was_on_the_air():
    frame = {name: np.unpackbits(np.frombuffer(FRAME[at + 2:at + 2 + n], np.uint8)).astype(bool) for name, at, n in BLOCKS}
    tx = rp.profile.load("rs41/frame").tx()
    outs = [tx([frame], rate=RATE), tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in outs if o is not None])
    d = np.angle(x[1:]*np.conj(x[:-1]))
    want = "".join(map(str, AIR))
    assert any(want in "".join("1" if v > 0 else "0" for v in d[k::SPS]) for k in range(SPS))
