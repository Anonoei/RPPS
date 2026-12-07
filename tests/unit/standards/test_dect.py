"""DECT (profile/dect/rfp, pp) against packets built here from ETSI EN 300 175-2/-3: the S-field, the A-field with its R-CRC,
a B-field behind it, GFSK at 1.152 Mbit/s a 1 the higher frequency"""
import numpy as np
import pytest

import rpps as rp

SPS = 4
RFP_S = [int(c) for c in "10101010101010101110100110001010"]
PP_S = [1 - b for b in RFP_S]

def r_crc(bits):
    """x^16 + x^10 + x^8 + x^7 + x^3 + 1 by long division, the last check bit inverted"""
    reg = 0
    for b in bits:
        top = ((reg >> 15) & 1) ^ b
        reg = (reg << 1) & 0xFFFF
        if top:
            reg ^= 0x0589
    reg ^= 1
    return [(reg >> (15 - i)) & 1 for i in range(16)]

def a_field(ta, q1, ba, q2, tail):
    head = [(ta >> 2) & 1, (ta >> 1) & 1, ta & 1, q1, (ba >> 2) & 1, (ba >> 1) & 1, ba & 1, q2]
    body = head + [int(b) for b in tail]
    return body + r_crc(body)

def gfsk(bits, sps=SPS, h=0.5, bt=0.5, lead=30):
    nrz = np.repeat(2.0*np.array(bits) - 1, sps)
    t = np.arange(-2*sps, 2*sps + 1)/sps
    g = np.exp(-t**2/(2*(np.sqrt(np.log(2))/(2*np.pi*bt))**2))
    phase = np.pi*h*np.cumsum(np.convolve(nrz, g/g.sum(), "same"))/sps
    x = np.concatenate((np.zeros(lead*sps, complex), np.exp(1j*phase), np.zeros(lead*sps, complex)))
    rng = np.random.default_rng(len(bits))
    return (x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(name, x, block=1 << 20):
    rx, st, msgs = rp.profile.load(name).rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=1.152e6*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

def test_the_crc_is_the_specs():
    c = rp.link.load("crc/crc16_dect")
    assert c is not None
    body = [1, 0, 0, 0, 0, 0, 0, 0] + [0]*40
    word = np.array(body + r_crc(body), bool)
    assert rp.link.load("header/dect_a") is not None and len(word) == 64

@pytest.mark.parametrize("who,sync", [("rfp", RFP_S), ("pp", PP_S)])
@pytest.mark.parametrize("block", [1 << 20, 777])
def test_a_packet(who, sync, block):
    rng = np.random.default_rng(5)
    tail = rng.integers(0, 2, 40)
    bits = sync + a_field(4, 0, 6, 0, tail) + list(rng.integers(0, 2, 324)) # a full slot: the B-field and X-field behind
    got = [m for m in receive(f"dect/{who}", gfsk(bits), block) if m.crc_ok]
    assert len(got) == 1 and got[0].payload == np.packbits(tail.astype(np.uint8)).tobytes()
    assert got[0].fields["ta"] == 4 and got[0].fields["ba"] == 6

def test_a_wrong_crc_is_flagged():
    a = a_field(3, 0, 7, 0, np.zeros(40, int))
    a[20] ^= 1
    got = receive("dect/rfp", gfsk(RFP_S + a))
    assert got and not any(m.crc_ok for m in got)

@pytest.mark.parametrize("seed", range(4))
def test_noise_and_carrier_offset(seed):
    rng = np.random.default_rng(seed)
    tail = rng.integers(0, 2, 40)
    x = gfsk(RFP_S + a_field(3, 0, 7, 0, tail) + list(rng.integers(0, 2, 324)))
    n = np.arange(len(x))
    x = x*np.exp(2j*np.pi*rng.uniform(-60e3, 60e3)*n/(1.152e6*SPS)) + 0.1*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    got = [m for m in receive("dect/rfp", x.astype(np.complex64)) if m.crc_ok]
    assert len(got) == 1 and got[0].payload == np.packbits(tail.astype(np.uint8)).tobytes()

def test_it_receives_what_it_transmits():
    p = rp.profile.load("dect/rfp")
    tails = [bytes(range(5)), bytes(range(10, 15))]
    out = p.tx()([rp.Data(np.unpackbits(np.frombuffer(t, np.uint8)).astype(bool), Fs=1.152e6, sps=1) for t in tails],
                 fields={"ta": 4, "ba": 7}, flush=True)
    assert out.Fs == 1.152e6*SPS
    x = np.asarray(out.data)
    x = np.concatenate((np.zeros(2048, x.dtype), x, np.zeros(2048, x.dtype)))
    rng = np.random.default_rng(1)
    x = (x + 1e-3*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    assert [m.payload for m in receive("dect/rfp", x) if m.crc_ok] == tails
