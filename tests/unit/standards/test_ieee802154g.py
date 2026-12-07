"""IEEE 802.15.4g MR-FSK (profile/ieee802154g/fsk) against frames built here from the standard: preamble, 0x904E SFD, the 16-bit
PHR, the PSDU whitened with PN9 (x^9 + x^5 + 1, from all ones), 2-FSK at 50 kbit/s, modulation index 1, Gaussian BT 0.5"""
import numpy as np
import pytest

import rpps as rp

SPS = 8
RATE = 50000.0

def pn9_bytes(n):
    """The whitening bytes: the register's output bit 0 of each byte first (0xFF, 0xE1, 0x1D, 0x9A, ...)"""
    s, out = 0x1FF, []
    for _ in range(n):
        v = 0
        for i in range(8):
            v |= (s & 1) << i
            fb = (s ^ (s >> 5)) & 1
            s = (s >> 1) | (fb << 8)
        out.append(v)
    return bytes(out)

def bits_of(data):
    return [(b >> (7 - i)) & 1 for b in data for i in range(8)]

def frame(psdu, whiten=True, fcs_type=1, preamble=4):
    phr = (fcs_type << 12) | (int(whiten) << 11) | len(psdu)
    body = bytes(a ^ b for a, b in zip(psdu, pn9_bytes(len(psdu)))) if whiten else bytes(psdu)
    return bits_of(b"\x55"*preamble + b"\x90\x4e" + phr.to_bytes(2, "big") + body)

def gfsk(bits, h=1.0, bt=0.5, lead=40, noise=0.03):
    nrz = np.repeat(2.0*np.array(bits) - 1, SPS)
    t = np.arange(-2*SPS, 2*SPS + 1)/SPS
    g = np.exp(-t**2/(2*(np.sqrt(np.log(2))/(2*np.pi*bt))**2))
    phase = np.pi*h/2*np.cumsum(np.convolve(nrz, g/g.sum(), "same"))/SPS
    x = np.concatenate((np.zeros(lead*SPS, complex), np.exp(1j*phase), np.zeros(lead*SPS, complex)))
    rng = np.random.default_rng(len(bits))
    return (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, name="ieee802154g/fsk", block=1 << 20, **params):
    rx, st, msgs = rp.profile.load(name, **params).rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=RATE*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

def test_the_whitening_is_the_known_sequence():
    assert pn9_bytes(8).hex() == "ffe11d9aed853324"
    s = rp.sequence.load("ieee802154g_pn9")
    assert np.packbits(np.asarray(s.bits(64), np.uint8)).tobytes() == pn9_bytes(8)
    assert np.array_equal(s.bits(20, 37), s.bits(100)[37:57])

@pytest.mark.parametrize("whiten", [True, False])
@pytest.mark.parametrize("block", [1 << 20, 997])
def test_a_frame(whiten, block):
    psdu = bytes(range(3, 40))
    kw = {} if whiten else {"phr": "ieee802154g_phr_plain"}
    got = [m for m in receive(gfsk(frame(psdu, whiten)), block=block, **kw) if m.payload is not None]
    assert len(got) == 1 and got[0].payload == psdu
    assert got[0].fields["frame_length"] == len(psdu) and got[0].fields["whitening"] == int(whiten)

def test_a_longer_preamble():
    psdu = bytes(range(100, 120))
    got = receive(gfsk(frame(psdu, preamble=9)))
    assert [m.payload for m in got] == [psdu]

@pytest.mark.parametrize("seed", range(4))
def test_noise_and_carrier_offset(seed):
    rng = np.random.default_rng(seed)
    psdu = bytes(rng.integers(0, 256, 30, dtype=np.uint8))
    x = gfsk(frame(psdu, fcs_type=seed % 2), noise=0.1)
    x = x*np.exp(2j*np.pi*rng.uniform(-8e3, 8e3)*np.arange(len(x))/(RATE*SPS))
    got = receive(x.astype(np.complex64))
    assert [m.payload for m in got] == [psdu]

def test_it_receives_what_it_transmits():
    p = rp.profile.load("ieee802154g/fsk")
    psdus = [bytes(range(10)), bytes(range(50, 70))]
    out = p.tx()([rp.Data(np.unpackbits(np.frombuffer(t, np.uint8)).astype(bool), Fs=RATE, sps=1) for t in psdus], flush=True)
    x = np.asarray(out.data)
    x = np.concatenate((np.zeros(2048, x.dtype), x, np.zeros(2048, x.dtype)))
    rng = np.random.default_rng(1)
    x = (x + 1e-3*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    assert [m.payload for m in receive(x)] == psdus
