"""Z-Wave (profile/zwave/r2, r3) against frames built here from ITU-T G.9959: preamble, SOF, MPDU with its XOR checksum
or CRC-16, NRZ FSK a 0 the higher frequency"""
import numpy as np
import pytest

import rpps as rp

SPS = 8

def crc16(data, init=0x1D0F):
    c = init
    for b in data:
        c ^= b << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
    return c

def mpdu(payload, rate, home=0xC0FFEE42, src=1, dst=2, seq=3):
    extra = 10 if rate == "r2" else 11
    body = home.to_bytes(4, "big") + bytes([src, 0x41, seq, len(payload) + extra, dst]) + payload
    if rate == "r2":
        c = 0xFF
        for b in body:
            c ^= b
        return body + bytes([c])
    return body + crc16(body).to_bytes(2, "big")

def bits_of(data):
    return np.unpackbits(np.frombuffer(bytes(data), np.uint8))

def fsk(frame, rate, sps=SPS, sep=40e3, baud=40e3, preamble=10, lead=40, bt=None, manchester=False):
    bits = bits_of(bytes([0x55])*preamble + b"\xF0" + frame)
    if manchester: # 0 as low then high, a 1 the lower frequency: 10, and 01
        bits = np.stack((bits ^ 1, bits), axis=1).reshape(-1)
    nrz = np.repeat(1.0 - 2*bits, sps)
    if bt:
        t = np.arange(-2*sps, 2*sps + 1)/sps
        g = np.exp(-t**2/(2*(np.sqrt(np.log(2))/(2*np.pi*bt))**2))
        nrz = np.convolve(nrz, g/g.sum(), "same")
    phase = np.pi*(sep/baud)*np.cumsum(nrz)/sps
    x = np.concatenate((np.zeros(lead*sps, complex), np.exp(1j*phase), np.zeros(lead*sps, complex)))
    rng = np.random.default_rng(len(frame))
    return (x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(name, x, block=1 << 20, fs=40e3*SPS, sps=SPS):
    rx, st, msgs = rp.profile.load(name).rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=fs, sps=sps, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

def test_the_checks_are_the_specs():
    assert crc16(b"123456789") == 0xE5CC
    assert rp.link.load("crc/crc16_aug_ccitt") is not None

@pytest.mark.parametrize("block", [1 << 20, 777])
def test_a_frame(block):
    payload = bytes(range(20, 32))
    got = receive("zwave/r2", fsk(mpdu(payload, "r2"), "r2"), block)
    assert [m.payload for m in got if m.crc_ok] == [payload], got

R3 = dict(sep=58e3, baud=100e3, bt=0.6)

@pytest.mark.parametrize("block", [1 << 20, 777])
def test_an_r3_frame(block):
    payload = bytes(range(40, 70))
    x = fsk(mpdu(payload, "r3"), "r3", preamble=40, **R3)
    got = receive("zwave/r3", x, block, fs=800e3)
    assert [m.payload for m in got if m.crc_ok] == [payload], got

@pytest.mark.parametrize("seed", range(4))
def test_noise_and_carrier_offset(seed):
    rng = np.random.default_rng(seed)
    payload = bytes(rng.integers(0, 256, 25, dtype=np.uint8))
    x = fsk(mpdu(payload, "r2"), "r2")
    n = np.arange(len(x))
    x = x*np.exp(2j*np.pi*rng.uniform(-6e3, 6e3)*n/(40e3*SPS)) + 0.12*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    assert [m.payload for m in receive("zwave/r2", x.astype(np.complex64)) if m.crc_ok] == [payload]

def test_a_corrupt_frame_fails_its_check():
    frame = bytearray(mpdu(bytes(range(12)), "r2"))
    frame[12] ^= 0x10
    got = receive("zwave/r2", fsk(bytes(frame), "r2"))
    assert got and not any(m.crc_ok for m in got)

@pytest.mark.parametrize("name,rate,fs,kw", [("r2", "r2", 320e3, {}), ("r3", "r3", 800e3, dict(preamble=40, **R3))])
def test_it_receives_what_it_transmits(name, rate, fs, kw):
    p = rp.profile.load(f"zwave/{name}")
    sent = [bytes(range(10, 10 + n)) for n in (5, 30)]
    out = p.tx()([rp.Data(np.unpackbits(np.frombuffer(b, np.uint8)).astype(bool), Fs=fs/SPS, sps=1) for b in sent],
                 fields={"home_id": 0xC0FFEE42, "src": 1, "dst": 2, "header_type": 1, "seq": 3}, flush=True)
    x = np.asarray(out.data)
    x = np.concatenate((np.zeros(2048, x.dtype), x, np.zeros(2048, x.dtype)))
    rng = np.random.default_rng(1)
    x = (x + 1e-3*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    got = receive(f"zwave/{name}", x, fs=fs)
    assert [m.payload for m in got if m.crc_ok] == sent
    assert {m.fields["home_id"] for m in got} == {0xC0FFEE42}

def test_an_r1_frame():
    payload = bytes(range(60, 75))
    x = fsk(mpdu(payload, "r2"), "r1", sep=40e3, baud=19.2e3, manchester=True)
    got = receive("zwave/r1", x, fs=19.2e3*SPS)
    assert [m.payload for m in got if m.crc_ok] == [payload], got

def multicast(payload, nodes, home=0xC0FFEE42, src=1, offset=0, seq=3):
    """A multicast MPDU as G.9959 8.1.3.6.1 draws it: the control byte (address offset, number of mask bytes), the mask bytes
    (NodeID = 32 x offset + 8 i + j + 1 for bit j of byte i), then the payload"""
    n = 29 if not nodes else max((v - 32*offset - 1)//8 for v in nodes) + 1
    mask = bytearray(n)
    for v in nodes:
        i = v - 32*offset - 1
        mask[i//8] |= 1 << (i % 8)
    body = (home.to_bytes(4, "big") + bytes([src, 0x02, seq, len(payload) + 10 + n, offset << 5 | n]) + bytes(mask) + payload)
    c = 0xFF
    for b in body:
        c ^= b
    return body + bytes([c])

@pytest.mark.parametrize("nodes,offset", [([1, 3, 7, 8], 0), ([9, 11, 15, 16, 20], 0), ([70, 75, 90], 2)])
@pytest.mark.parametrize("block", [1 << 20, 777])
def test_a_multicast_frame(nodes, offset, block):
    payload = bytes(range(60, 75))
    got = [m for m in receive("zwave/r2", fsk(multicast(payload, nodes, offset=offset), "r2"), block) if m.crc_ok]
    assert [m.payload for m in got] == [payload]
    f = got[0].fields
    assert f["header_type"] == 2 and f["offset"] == offset
    mask = f["mask"]
    assert sorted(32*f["offset"] + 8*i + j + 1 for i, b in enumerate(mask) for j in range(8) if b >> j & 1) == nodes

def test_the_spec_example_mask():
    """8.1.3.6.1: mask byte 0 = 0xC5 covers NodeIDs 1, 3, 7 and 8; mask byte 1 = 0xC5, 9, 11, 15, 16"""
    m = multicast(b"", [1, 3, 7, 8, 9, 11, 15, 16])
    assert m[9:11] == b"\xc5\xc5" and m[8] == 2

def test_a_multicast_frame_is_transmitted_as_the_spec_draws_it():
    h = rp.link.load("header/zwave_r2")
    h.override = {"home_id": 0xC0FFEE42, "src": 1, "header_type": 2, "seq": 3, "offset": 0, "mask_bytes": 2, "mask": b"\xc5\xc5"}
    payload = bytes(range(7))
    tx = np.asarray((rp.Data(bits_of(payload).astype(bool))*h).data)
    assert np.packbits(tx).tobytes() == multicast(payload, [1, 3, 7, 8, 9, 11, 15, 16])
