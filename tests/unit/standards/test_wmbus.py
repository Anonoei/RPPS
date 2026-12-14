"""Wireless M-Bus T1 and C1 against frames built here from EN 13757-4: the preamble and sync chips, 3-out-of-6 coded
octets (T), the block CRCs of frame formats A and B, 2-FSK a chip 1 the higher frequency"""
import numpy as np
import pytest

import rpps as rp

SPS, CHIP = 8, 100e3
SIX = ["010110", "001101", "001110", "001011", "011100", "011001", "011010", "010011",
       "101100", "100101", "100110", "100011", "110100", "110001", "110010", "101001"] # the standard's 3-out-of-6 table

def crc(data):
    """CRC-16/EN-13757 written out: polynomial 0x3D65, start 0, inverted"""
    c = 0
    for b in data:
        c ^= b << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x3D65) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
    return c ^ 0xFFFF

def blocks(octets, fmt, c=0x44, m=0x2D2C, a=0x123456789ABC):
    """The octets of a frame: the first block L C M A, then the data in blocks, each with its CRC"""
    n = len(octets)
    first = bytes([9 + n + (0 if fmt == "a" else 2*(1 if n <= 115 else 2)), c]) + m.to_bytes(2, "little") + a.to_bytes(6, "little")
    out = bytearray(first)
    if fmt == "a":
        out += crc(first).to_bytes(2, "big")
        parts = [octets[i:i + 16] for i in range(0, n, 16)]
    else:
        parts = [octets[:115], octets[115:]]
    for part in parts:
        if len(part):
            out += part + crc(part).to_bytes(2, "big")
    return bytes(out)

def chips_of(frame, name):
    bits = lambda v, w: format(v, f"0{w}b")
    pre = "01"*19 + "0000111101"
    if name == "t1":
        body = "".join(SIX[b >> 4] + SIX[b & 15] for b in frame)
        return pre + body + "01"*2 # (the postamble: a few chips)
    kind = "11001101" if name == "c1_a" else "00111101"
    return pre + "01010100" + kind + "".join(bits(b, 8) for b in frame) + "01"*2

def fsk(chips, sps=SPS, sep=100e3, bt=0.5, lead=80):
    nrz = np.repeat(np.array([1.0 if c == "1" else -1.0 for c in chips]), sps)
    t = np.arange(-2*sps, 2*sps + 1)/sps
    g = np.exp(-t**2/(2*(np.sqrt(np.log(2))/(2*np.pi*bt))**2))
    nrz = np.convolve(nrz, g/g.sum(), "same")
    phase = np.pi*(sep/CHIP)*np.cumsum(nrz)/sps
    x = np.concatenate((np.zeros(lead*sps, complex), np.exp(1j*phase), np.zeros(lead*sps, complex)))
    rng = np.random.default_rng(len(chips))
    return (x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(name, x, block=1 << 20, fs=CHIP*SPS, sps=SPS):
    rx, st, msgs = rp.profile.load(name).rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=fs, sps=sps, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

def noisy(x, seed, level=0.1, offset=0.0):
    rng = np.random.default_rng(seed)
    n = np.arange(len(x))
    x = x*np.exp(2j*np.pi*offset*n/(CHIP*SPS))
    return (x + level*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def test_the_check_is_the_standards():
    assert crc(b"123456789") == 0xC2B7 # the catalogue's check value
    assert rp.link.load("crc/crc16_en13757").encoder.compute(b"123456789") == crc(b"123456789")

CASES = [("t1", "a", 12), ("t1", "a", 40), ("c1_a", "a", 12), ("c1_a", "a", 40), ("c1_b", "b", 12), ("c1_b", "b", 130)]

@pytest.mark.parametrize("name, fmt, n", CASES)
@pytest.mark.parametrize("block", [1 << 20, 997])
def test_a_telegram_from_the_standard(name, fmt, n, block):
    octets = bytes(np.random.default_rng(n).integers(0, 256, n, dtype=np.uint8))
    frame = blocks(octets, fmt)
    got = receive(f"wmbus/{name}", fsk(chips_of(frame, name)), block)
    assert [m.payload for m in got if m.crc_ok] == [octets], got
    assert got[0].fields["l"] == frame[0] and got[0].fields["c"] == 0x44

@pytest.mark.parametrize("name, fmt, n", CASES[::2])
@pytest.mark.parametrize("seed", range(3))
def test_noise_and_a_carrier_offset(name, fmt, n, seed):
    octets = bytes(np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8))
    x = noisy(fsk(chips_of(blocks(octets, fmt), name)), seed, 0.12, np.random.default_rng(seed).uniform(-6e3, 6e3))
    assert [m.payload for m in receive(f"wmbus/{name}", x) if m.crc_ok] == [octets]

@pytest.mark.parametrize("name, fmt", [("t1", "a"), ("c1_a", "a")])
@pytest.mark.parametrize("drift", [(0.005, 0.005), (-0.005, -0.005), (0.005, -0.005), (-0.004, 0.004)])
def test_a_chip_rate_that_wanders_within_the_frame(name, fmt, drift):
    """A meter's chip clock is a few tenths of a percent off and moves during the frame (the standard allows 1.5%; real T1
    telegrams measured 100.09 then 99.63 kchip/s within one frame): timed from the preamble alone, a long frame slips chips"""
    octets = bytes(np.random.default_rng(1).integers(0, 256, 100, dtype=np.uint8))
    x = fsk(chips_of(blocks(octets, fmt), name))
    n = np.arange(len(x))
    t = n*(1 + drift[0] + (drift[1] - drift[0])*n/len(x)/2) # (the chip rate's change, linear: the time at sample n)
    x = (np.interp(t, n, x.real) + 1j*np.interp(t, n, x.imag)).astype(np.complex64)
    assert [m.payload for m in receive(f"wmbus/{name}", x) if m.crc_ok] == [octets]

def test_a_corrupt_block_fails_the_frame():
    octets = bytes(range(40))
    frame = bytearray(blocks(octets, "a"))
    frame[30] ^= 0x10 # in the second data block
    got = receive("wmbus/t1", fsk(chips_of(bytes(frame), "t1")))
    assert got and not any(m.crc_ok for m in got)
    assert got[0].fields["blocks_ok"] == [True, False, True]

@pytest.mark.parametrize("name", ["t1", "c1_a", "c1_b"])
def test_it_receives_what_it_transmits(name):
    p = rp.profile.load(f"wmbus/{name}")
    sent = [bytes(range(10, 10 + n)) for n in (5, 30)]
    out = p.tx()([rp.Data(np.unpackbits(np.frombuffer(b, np.uint8)).astype(bool), Fs=CHIP, sps=1) for b in sent],
                 fields={"c": 0x44, "m": 0x2D2C, "a": 0x123456789ABC}, flush=True)
    x = np.asarray(out.data)
    x = np.concatenate((np.zeros(2048, x.dtype), x, np.zeros(2048, x.dtype)))
    got = receive(f"wmbus/{name}", noisy(x, 1, 1e-3))
    assert [m.payload for m in got if m.crc_ok] == sent
