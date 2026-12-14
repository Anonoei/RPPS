"""DVB-RCS return link bursts (profile/dvbrcs/return: the CSC burst and traffic bursts), against a terminal written here from
ETSI EN 301 790 V1.5.1: the randomizer of 6.3, the CRC-16 of 6.4.1, the duo-binary turbo code (the one in config, checked
against the standard's encoder figure and tables in tests/unit/code/test_duobinary.py), the QPSK mapping of Figure 22 and
the root raised cosine at 0.35.

Not checked against a real DVB-RCS return link: the standard's text alone. The preamble is the network's choice (the terminal
burst time plan); here the profile's default"""
import numpy as np
import pytest

import rpps as rp
from support.radio_tx import rrc

SPS = 4
BAUD = 256000.0
PREAMBLE = [int(c) for c in format(0x1acffc1d, "032b")]

def randomizer(n):
    """1 + x^14 + x^15, SR1..SR15 = 100101010000000, the first output on the first bit (Figure 13)"""
    st = [1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    out = []
    for _ in range(n):
        o = st[13] ^ st[14]
        out.append(o)
        st = [o] + st[:14]
    return out

def crc16(bits):
    """x^16 + x^15 + x^2 + 1, zero start, no final xor (6.4.1)"""
    r = 0
    for b in bits:
        top = ((r >> 15) & 1) ^ b
        r = (r << 1) & 0xFFFF
        if top:
            r ^= 0x8005
    return [(r >> (15 - i)) & 1 for i in range(16)]

def bits_of(data):
    return [int(b) for byte in data for b in format(byte, "08b")]

def burst_bits(payload_bits, rate, order, crc):
    """preamble, then the randomized payload (and its CRC, over the randomized bits) turbo coded"""
    r = [a ^ b for a, b in zip(payload_bits, randomizer(len(payload_bits)))]
    if crc:
        r += crc16(r)
    code = rp.code.load("block/turbo/dvbrcs", couples=len(r)//2, rate=rate, order=order)
    coded = np.asarray(code.encoder.encode(np.array(r, bool))).astype(int).tolist()
    return PREAMBLE + coded

def symbols(bits):
    """Figure 22: the first bit of a pair on I (0 positive), the second on Q"""
    b = np.array(bits).reshape(-1, 2)
    return ((1 - 2*b[:, 0]) + 1j*(1 - 2*b[:, 1]))/np.sqrt(2)

def wave(sym, rng, lead=60, noise=0.02):
    up = np.zeros(len(sym)*SPS, complex)
    up[::SPS] = sym
    x = np.convolve(up, rrc(0.35, SPS, 8)/SPS, "same")
    x = x/np.sqrt(np.mean(np.abs(x)**2))*0.5
    return x

def air(bursts, rng, noise=0.02, gap=60, cfo=0.0):
    parts = [np.zeros(400*SPS, complex)]
    for s in bursts:
        parts += [wave(s, rng), np.zeros(gap*SPS, complex)]
    x = np.concatenate(parts)
    x = x*np.exp(1j*(2*np.pi*cfo/(BAUD*SPS)*np.arange(len(x)) + rng.uniform(0, 2*np.pi)))
    return (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, burst, block=1 << 20, **params):
    """burst: "csc" (dvbrcs/csc) or the bytes of a traffic burst (dvbrcs/return)"""
    rx, st, msgs = (rp.profile.load("dvbrcs/csc", **params) if burst == "csc" else rp.profile.load("dvbrcs/return", bytes=burst, **params)).rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=BAUD*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

def test_listed():
    assert {"return", "csc"} <= set(rp.profile.ls()["dvbrcs"])

def test_the_pieces_are_the_standards():
    assert randomizer(16) == [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0] # (the DVB-S sequence)
    assert crc16(bits_of(b"123456789")) == [int(c) for c in format(0xFEE8, "016b")] # CRC-16/UMTS, check value
    assert len(burst_bits([0]*128, "1/2", "natural", False)) == 32 + 2*(64 + 64)

@pytest.mark.parametrize("rate", ["1/3", "1/2", "2/3", "3/4", "6/7"])
def test_csc_bursts(rate):
    rng = np.random.default_rng(1)
    payloads = [[int(b) for b in rng.integers(0, 2, 112)] for _ in range(3)]
    x = air([symbols(burst_bits(p, rate, "natural", True)) for p in payloads], rng)
    got = receive(x, "csc", rate=rate)
    assert [m.crc_ok for m in got] == [True]*3
    f = got[0].fields
    p = payloads[0]
    num = lambda a, b: int("".join(map(str, p[a:b])), 2)
    assert f["capability_a"] == num(0, 24) and f["mac"] == num(24, 72) and f["route_id"] == num(72, 88) and f["burst_type"] == p[111]

@pytest.mark.parametrize("nbytes,order", [(53, "natural"), (53, "reverse"), (106, "natural"), (188, "natural"), (12, "natural")])
def test_traffic_bursts(nbytes, order):
    rng = np.random.default_rng(2)
    datas = [bytes(rng.integers(0, 256, nbytes).astype(np.uint8)) for _ in range(2)]
    x = air([symbols(burst_bits(bits_of(d), "1/2", order, False)) for d in datas], rng)
    got = receive(x, nbytes, order=order)
    assert [bytes(m.payload) for m in got] == datas

def test_csc_in_noise_with_an_offset():
    rng = np.random.default_rng(3)
    payloads = [[int(b) for b in rng.integers(0, 2, 112)] for _ in range(4)]
    x = air([symbols(burst_bits(p, "1/2", "natural", True)) for p in payloads], rng, noise=0.12, cfo=1500.0)
    got = receive(x, "csc")
    assert [m.crc_ok for m in got] == [True]*4

def test_a_wrong_crc_is_flagged():
    rng = np.random.default_rng(4)
    p = [int(b) for b in rng.integers(0, 2, 112)]
    r = [a ^ b for a, b in zip(p, randomizer(112))]
    r += [1 - c for c in crc16(r)]
    code = rp.code.load("block/turbo/dvbrcs", couples=64, rate="1/2")
    bits = PREAMBLE + np.asarray(code.encoder.encode(np.array(r, bool))).astype(int).tolist()
    got = receive(air([symbols(bits)], rng), "csc")
    assert got and not any(m.crc_ok for m in got)

def test_noise_alone_gives_no_packet():
    rng = np.random.default_rng(5)
    z = (0.3*(rng.standard_normal(100000) + 1j*rng.standard_normal(100000))).astype(np.complex64)
    for b in ("csc", 53):
        assert not any(m.crc_ok is not False for m in receive(z, b))

def test_a_csc_burst_is_transmitted_as_the_terminal_does():
    """the profile's transmitter against the one written here: the same waveform, read back with its fields"""
    f = {"capability_a": 0x123456, "mac": 0x0123456789AB, "route_id": 0xBEEF, "capability_b": 19, "version": 2, "capability_c": 0xA5,
         "reserved": 0, "burst_type": 1}
    tx = rp.profile.load("dvbrcs/csc").tx()
    d = rp.Data(np.zeros(0, bool), Fs=BAUD, sps=1, flush=True)
    tx(d, fields=f)
    x = np.asarray(tx(d, fields=f).data)
    payload = [int(c) for c in "".join(format(f[k], f"0{n}b") for k, n in (("capability_a", 24), ("mac", 48), ("route_id", 16),
               ("capability_b", 5), ("version", 2), ("capability_c", 8), ("reserved", 8), ("burst_type", 1)))]
    ref = wave(symbols(burst_bits(payload, "1/2", "natural", True)), np.random.default_rng(0))
    c = np.abs(np.correlate(x, ref, "full")).max()
    assert c/np.sqrt((np.abs(x)**2).sum()*(np.abs(ref)**2).sum()) > 0.99
    rng = np.random.default_rng(1)
    got = receive(air([symbols(burst_bits(payload, "1/2", "natural", True))], rng), "csc")
    assert [m.fields for m in got] == [f]

def test_a_traffic_burst_is_transmitted_as_the_terminal_does():
    rng = np.random.default_rng(8)
    data = bytes(rng.integers(0, 256, 53).astype(np.uint8))
    tx = rp.profile.load("dvbrcs/return").tx()
    d = rp.Data(data, Fs=BAUD, sps=1, flush=True)
    tx(d)
    x = np.asarray(tx(d).data)
    ref = wave(symbols(burst_bits(bits_of(data), "1/2", "natural", False)), rng)
    c = np.abs(np.correlate(x, ref, "full")).max()
    assert c/np.sqrt((np.abs(x)**2).sum()*(np.abs(ref)**2).sum()) > 0.99
