"""Inmarsat Aero 10500 bit/s P channel (profile/inmarsat/aero_10500), against frames built here from the air interface"""
import numpy as np
import pytest

import rpps as rp

UW = [int(b) for b in f"{0xE15AE893:032b}"]
# Two system broadcast signal units and their CRC-16, as received off the air
UNITS = [bytes.fromhex("26010000000000000000e26a"), bytes.fromhex("0a3d00000000000000006057")]

def crc(data):
    r = 0xFFFF
    for c in data:
        r ^= c
        for _ in range(8):
            r = (r >> 1) ^ 0x8408 if r & 1 else r >> 1
    return bytes([(r ^ 0xFFFF) & 0xFF, (r ^ 0xFFFF) >> 8])

def header(frame):
    """0001, F on the first frame of a superframe of 16 (else 0), the frame's number twice"""
    n = frame % 16
    return [int(b) for v in (1, 15 if n == 0 else 0, n, n) for b in f"{v:04b}"]

def frames(units):
    """The bits sent for `units` (10 octets each, 26 a frame)"""
    state, pn = [1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1], []
    for _ in range(2496):
        out = state[0] ^ state[14]
        pn.append(out)
        state = [out] + state[:-1]
    reg, sent = 0, []
    for f in range(len(units)//26):
        octets = b"".join(u + crc(u) for u in units[26*f:26*f + 26])
        bits = np.unpackbits(np.frombuffer(octets, np.uint8), bitorder="little") ^ pn
        coded = []
        for b in bits: # (the encoder runs on from frame to frame)
            reg = (reg >> 1) | (int(b) << 6)
            coded += [bin(reg & 0o133).count("1") & 1, bin(reg & 0o171).count("1") & 1]
        block = np.zeros(4992, int)
        for j in range(78):
            for i in range(64):
                block[((27*i) % 64)*78 + j] = coded[64*j + i]
        sent += [b for u in UW for b in (u, u)] + header(f) + ([0, 0, 0, 1]*45)[:178] + list(block)
    return np.array(sent)

def transmit(bits, sps=4):
    """Offset QPSK at `sps` samples a symbol, root raised cosine alpha 1: a bit a half symbol, in the orientation received"""
    rails = 1.0 - 2*bits
    up = np.zeros(len(bits)//2*sps + sps, complex)
    up[0:len(bits)//2*sps:sps] += rails[0::2]
    up[sps//2:len(bits)//2*sps:sps] += 1j*rails[1::2]
    t = np.arange(-8*sps, 8*sps + 1)/sps
    a = 1.0
    with np.errstate(all="ignore"):
        h = (np.sin(np.pi*t*(1 - a)) + 4*a*t*np.cos(np.pi*t*(1 + a)))/(np.pi*t*(1 - (4*a*t)**2))
    h[t == 0] = 1 - a + 4*a/np.pi
    h[np.abs(np.abs(t) - 1/(4*a)) < 1e-9] = a/np.sqrt(2)*((1 + 2/np.pi)*np.sin(np.pi/(4*a)) + (1 - 2/np.pi)*np.cos(np.pi/(4*a)))
    return np.conj(np.convolve(up, h)[8*sps:])

def units(n, seed=3):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, 10, dtype=np.uint8).tobytes() for _ in range(26*n)]

def test_crc_of_units_received():
    for u in UNITS:
        assert crc(u[:10]) == u[10:]

@pytest.mark.parametrize("phase, offset", [(0.0, 0.0), (0.9, 11.0), (2.3, -15.0), (4.0, 6.0)])
def test_received_at_any_carrier(phase, offset):
    sent = units(24)
    x = transmit(frames(sent))
    rng = np.random.default_rng(5)
    x = x*np.exp(1j*(phase + 2*np.pi*offset/21000*np.arange(len(x))))
    x = (0.3*(x + 0.15*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x))))).astype(np.complex64)
    rx = rp.profile.load("inmarsat/aero_10500").rx()
    rx(rp.Data(x, Fs=21000, sps=4, flush=True))
    got = [bytes(m.frame)[:10] for m in rx.take_messages() if m.crc_ok]
    assert len(got) >= 26*20
    assert set(got) <= set(sent)

def test_sent_as_received():
    """What the transmitter puts before each frame's coded bits, header counter and dummy bits included"""
    seq = rp.sequence.load("aero_head")
    words = seq.bits(len(seq)).reshape(16, 258)
    for f in range(16):
        assert list(words[f]) == [b for u in UW for b in (u, u)] + header(f) + ([0, 0, 0, 1]*45)[:178]
    op = rp.code.Marker(seq.bits(len(seq)), length=8, words=16)
    y = np.asarray((rp.Data(np.zeros(8*19, bool), flush=True) * op).data).astype(int).reshape(19, -1)
    assert [list(r[:258]) for r in y] == [list(words[f % 16]) for f in range(19)]

def test_packet_loopback():
    sent = units(24, seed=4)
    p = rp.profile.load("inmarsat/aero_10500")
    bits = np.unpackbits(np.frombuffer(b"".join(sent), np.uint8)).astype(bool)
    y = p.tx()(rp.Data(bits, Fs=5250, sps=1, flush=True))
    rx = p.rx()
    rx(rp.Data(np.asarray(y.data, np.complex64), Fs=21000, sps=4, flush=True))
    got = [bytes(m.frame)[:10] for m in rx.take_messages() if m.crc_ok]
    assert len(got) >= 26*20
    assert set(got) <= set(sent)

def rails_product(x, sps=4):
    """The unique word's correlation on I times its correlation on Q half a symbol later, at the best place in `x` (no
    carrier offset): a half turn leaves its sign, a conjugated signal has the other"""
    u = 1 - 2*np.array(UW)
    h = sps//2
    best = None
    for n in range(2625*sps):
        at = n + sps*np.arange(32)
        for turn in (1, np.exp(-0.25j*np.pi), -1j, np.exp(0.25j*np.pi)):
            i, q = np.dot(u, (turn*x[at]).real), np.dot(u, (turn*x[at + h]).imag)
            if best is None or abs(i) + abs(q) > best[0]:
                best = (abs(i) + abs(q), np.sign(i*q))
    return best[1]

def test_sent_in_the_orientation_received():
    """Neither the receiver nor a per-rail unique word search can tell a conjugated signal, so it is checked on its own"""
    sent = units(2)
    assert rails_product(transmit(frames(sent))) == -1
    p = rp.profile.load("inmarsat/aero_10500")
    bits = np.unpackbits(np.frombuffer(b"".join(sent), np.uint8)).astype(bool)
    y = np.asarray(p.tx()(rp.Data(bits, Fs=5250, sps=1, flush=True)).data)
    assert rails_product(y) == -1
