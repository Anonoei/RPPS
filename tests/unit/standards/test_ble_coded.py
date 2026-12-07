"""Bluetooth LE Coded PHY (profile/ble/coded) against a packet built here from the Core spec: the FEC encoder (G0 = 1 + x + x^2 + x^3,
G1 = 1 + x^2 + x^3), the pattern mapper (S=8: 0 as 0011, 1 as 1100), the preamble, TERM1 and TERM2, then GFSK"""
import numpy as np
import pytest

import rpps as rp

AA = 0x8E89BED6
SPS = 4

def lsb(value, n):
    return [(value >> i) & 1 for i in range(n)]

def fec(bits):
    s, out = [0, 0, 0], []
    for b in bits:
        out += [b ^ s[0] ^ s[1] ^ s[2], b ^ s[1] ^ s[2]]
        s = [b] + s[:2]
    return out

def pattern(bits, s):
    if s == 2:
        return list(bits)
    return [x for b in bits for x in ((1, 1, 0, 0) if b else (0, 0, 1, 1))]

def body_bits(payload, channel, kind):
    """The PDU and its CRC, whitened, in the order sent (the advertising pieces ble/adv is checked on)"""
    pdu = np.array(lsb(kind, 4) + [0, 0, 0, 0] + lsb(len(payload), 8) + [b for byte in payload for b in lsb(byte, 8)], bool)
    crc = rp.link.load("crc/crc24_ble").encoder.field(pdu)
    plain = np.concatenate((pdu, crc))
    return [int(b) for b in plain ^ np.asarray(rp.sequence.load("ble_whiten", channel=channel).bits(len(plain))).astype(bool)]

def packet_symbols(payload, s=8, channel=37, kind=2):
    """The symbols of the coded advertising packet: preamble, FEC block 1, FEC block 2"""
    block1 = lsb(AA, 32) + lsb(0 if s == 8 else 1, 2) + [0, 0, 0]
    return pattern([0, 1]*10, 8) + pattern(fec(block1), 8) + pattern(fec(body_bits(payload, channel, kind) + [0, 0, 0]), s)

def gfsk(symbols, sps=SPS, h=0.5, bt=0.5, lead=40):
    """Gaussian-filtered FSK, a 1 the higher frequency"""
    nrz = np.repeat(2.0*np.array(symbols) - 1, sps)
    t = np.arange(-2*sps, 2*sps + 1)/sps
    sigma = np.sqrt(np.log(2))/(2*np.pi*bt)
    g = np.exp(-t**2/(2*sigma**2))
    g /= g.sum()
    phase = np.pi*h*np.cumsum(np.convolve(nrz, g, "same"))/sps
    x = np.concatenate((np.zeros(lead*sps, complex), np.exp(1j*phase), np.zeros(lead*sps, complex)))
    rng = np.random.default_rng(len(symbols))
    return x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))

def receive(x, block=1 << 20, **params):
    rx, st, msgs = rp.profile.load("ble/coded", **params).rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=4e6, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

def test_the_fec_encoder_is_the_specs():
    c = rp.code.load("conv/k4_17_13/1_2")
    u = np.random.default_rng(0).integers(0, 2, 37)
    u[-3:] = 0
    assert np.array_equal(np.asarray((rp.Data(u.astype(bool), flush=True)*c).data)[:74], fec(u))

def test_the_sync_words_are_the_specs():
    assert np.array_equal(np.asarray(rp.sequence.load("ble_coded_preamble").symbols).real, 2*np.array(pattern([0, 1]*10, 8)) - 1)
    word = rp.sequence.load("ble_coded_aa")
    want = fec(lsb(AA, 32))
    assert np.array_equal(np.asarray(word.bits).astype(int), want)

@pytest.mark.parametrize("block", [1 << 20, 999])
@pytest.mark.parametrize("s", [8, 2])
def test_a_packet(s, block):
    payload = bytes(range(10, 30))
    x = gfsk(packet_symbols(payload, s)).astype(np.complex64)
    got = receive(x, block)
    assert [m.payload for m in got if m.crc_ok] == [payload], got

def test_it_receives_what_it_transmits():
    p = rp.profile.load("ble/coded")
    sent = [bytes(range(10, 10 + n)) for n in (12, 40)]
    bits = [np.unpackbits(np.frombuffer(b, np.uint8)).astype(bool) for b in sent]
    out = p.tx()([rp.Data(b, Fs=250e3, sps=1) for b in bits], fields={"type": 2}, flush=True)
    assert out.Fs == 4e6
    x = np.asarray(out.data)
    x = np.concatenate((np.zeros(2048, x.dtype), x, np.zeros(2048, x.dtype)))
    rng = np.random.default_rng(1)
    x = (x + 1e-3*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    assert [m.payload for m in receive(x) if m.crc_ok] == sent
