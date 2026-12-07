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


# ---- the FEC PHY (ieee802154g/fsk_coded): the encoders written out register by register

SFDS = {(0, False): 0x904E, (1, False): 0x7A0E, (0, True): 0x6F4E, (1, True): 0x632D}
RSC_TAIL = {0: (0, 0, 0), 1: (1, 0, 0), 2: (1, 1, 0), 3: (0, 1, 0), 4: (1, 1, 1), 5: (0, 1, 1), 6: (0, 0, 1), 7: (1, 0, 1)}

def encoded(data, rsc):
    """The code of a bit list: the register (M0, M1, M2), each data bit's two outputs (the parity first), the tail that
    zeroes it, then the pad (01011 0000 1011, the first 13 bits or 5) that fills the last 16 data bits"""
    m, out = [0, 0, 0], []
    def step(b):
        m0, m1, m2 = m
        if rsc:
            f = b ^ m0 ^ m1 ^ m2
            out.extend((f ^ m1 ^ m2, b)); m[:] = [f, m0, m1]
        else:
            out.extend((1 ^ b ^ m1 ^ m2, 1 ^ b ^ m0 ^ m1 ^ m2)); m[:] = [b, m0, m1]
    for b in data:
        step(b)
    for b in RSC_TAIL[m[0] << 2 | m[1] << 1 | m[2]] if rsc else (0, 0, 0):
        step(b)
    for b in [0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1][:13 if (len(data)//8) % 2 == 0 else 5]:
        step(b)
    return out

def interleaved(bits):
    """Blocks of 16 pairs: pair k sent as pair 15 - 4*(k mod 4) - k div 4"""
    out = list(bits)
    for b in range(0, len(bits), 32):
        for k in range(16):
            t = 15 - 4*(k % 4) - k//4
            out[b + 2*t:b + 2*t + 2] = bits[b + 2*k:b + 2*k + 2]
    return out

def coded_frame(psdu, rsc=True, spread=True, sfd=0, fcs_type=1):
    phr = (fcs_type << 12) | len(psdu)
    body = encoded(bits_of(phr.to_bytes(2, "big") + bytes(psdu)), rsc)
    return bits_of(b"\x55"*4 + SFDS[sfd, True].to_bytes(2, "big")) + (interleaved(body) if spread else body)

@pytest.mark.parametrize("rsc", [True, False])
def test_the_code_is_the_registers(rsc):
    """The definition's code against the registers above: its tail and pad, on a frame of an even and an odd number of octets"""
    for n in (18, 19):
        data = np.random.default_rng(n).integers(0, 2, n*8).astype(bool)
        c = rp.code.load("conv/ieee802154g_rsc" if rsc else "conv/ieee802154g_nrnsc")
        assert np.asarray((rp.Data(data, flush=True)*c).data).astype(int).tolist() == encoded(data.astype(int).tolist(), rsc)
        back = np.asarray((rp.Data(np.asarray(encoded(data.astype(int).tolist(), rsc), bool), flush=True)/c).data)
        assert np.array_equal(back[:len(data)], data)

def test_the_interleaver_moves_pairs():
    bits = np.random.default_rng(3).integers(0, 2, 96).astype(bool)
    got = np.asarray((rp.Data(bits, flush=True)*rp.code.load("interleave/block/ieee802154g_fec")).data)
    assert got.astype(int).tolist() == interleaved(bits.astype(int).tolist())

@pytest.mark.parametrize("sfd", [0, 1])
@pytest.mark.parametrize("rsc,spread", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("block", [1 << 20, 997])
def test_a_coded_frame(rsc, spread, sfd, block):
    psdu = bytes(range(5, 5 + 23 + sfd))
    kw = {"scheme": "rsc" if rsc else "nrnsc", "interleave": int(spread), "sfd": sfd}
    got = [m for m in receive(gfsk(coded_frame(psdu, rsc, spread, sfd)), "ieee802154g/fsk_coded", block=block, **kw) if m.payload is not None]
    assert len(got) == 1 and got[0].payload == psdu

def test_coded_frames_in_noise_one_after_another():
    rng = np.random.default_rng(4)
    psdus = [bytes(rng.integers(0, 256, n, dtype=np.uint8)) for n in (12, 31, 30)]
    x = np.concatenate([gfsk(coded_frame(p), noise=0.15) for p in psdus])
    assert [m.payload for m in receive(x, "ieee802154g/fsk_coded") if m.payload is not None] == psdus

def test_the_coded_profile_receives_what_it_transmits():
    p = rp.profile.load("ieee802154g/fsk_coded")
    psdus = [bytes(range(10)), bytes(range(50, 71))]
    out = p.tx()([rp.Data(np.unpackbits(np.frombuffer(t, np.uint8)).astype(bool), Fs=RATE, sps=1) for t in psdus], flush=True)
    x = np.asarray(out.data)
    x = np.concatenate((np.zeros(2048, x.dtype), x, np.zeros(2048, x.dtype)))
    r = np.random.default_rng(5) # (the channel's own noise, also where the transmitter is silent: an exactly silent one has no noise floor to measure)
    x = (x + 3e-3*(r.standard_normal(len(x)) + 1j*r.standard_normal(len(x)))).astype(x.dtype)
    assert [m.payload for m in receive(x, "ieee802154g/fsk_coded")] == psdus
