"""TETRA (profile/tetra/downlink_sync) against a synchronization burst built here from ETSI EN 300 392-2: the BSCH's block
code, rate 2/3 punctured convolutional code, interleaver and scrambler, the burst's training sequences, pi/4-DQPSK at 18 ksym/s"""
import numpy as np
import pytest

import rpps as rp

SPS = 8
Y = [int(c) for c in "1100000110011100111010011100000110 0111".replace(" ", "")]
Q3 = [int(c) for c in "1011011100000110101101"]
FREQ = [1]*8 + [0]*64 + [1]*8
DPHI = {(1, 1): -3, (0, 1): 3, (0, 0): 1, (1, 0): -1} # (b1, b2): multiples of pi/4

def crc16(bits):
    """x^16 + x^12 + x^5 + 1, all ones to start, the remainder inverted (EN 300 392-2 8.2.3.2)"""
    reg = 0xFFFF
    for b in bits:
        top = ((reg >> 15) & 1) ^ b
        reg = (reg << 1) & 0xFFFF
        if top:
            reg ^= 0x1021
    return [((reg ^ 0xFFFF) >> (15 - i)) & 1 for i in range(16)]

def rcpc(bits):
    """Rate 1/4 K=5 mother code (G1 23, G2 35, G3 27, G4 33 octal reversed to D^0 first), the first, second and fifth of every eight kept"""
    gens = ([1, 1, 0, 0, 1], [1, 0, 1, 1, 1], [1, 1, 1, 0, 1], [1, 1, 0, 1, 1])
    reg, mother = [0]*5, []
    for b in list(bits) + [0]*4:
        reg = [b] + reg[:4]
        mother += [sum(g[j]*reg[j] for j in range(5)) & 1 for g in gens]
    return [mother[i] for i in range(len(mother)) if i % 8 in (0, 1, 4)]

def interleave(b3):
    b4 = [0]*120
    for i in range(1, 121):
        b4[(11*i) % 120] = b3[i - 1] # k = 1 + (11 i mod 120), from 0
    return b4

def scramble(bits):
    """p(k) = sum c_i p(k-i) from p(-31) = p(-30) = 1 and the other 30 zero"""
    taps = (1, 2, 4, 5, 7, 8, 10, 11, 12, 16, 22, 23, 26, 32)
    p = {k: 0 for k in range(-31, 1)}
    p[-31] = p[-30] = 1
    out = []
    for k in range(1, len(bits) + 1):
        p[k] = sum(p[k - i] for i in taps) & 1
        out.append(bits[k - 1] ^ p[k])
    return out

def pdu(colour=5, slot=2, frame=7, multiframe=33, sdu=0x1234567):
    f = lambda v, n: [(v >> (n - 1 - i)) & 1 for i in range(n)]
    return f(1, 4) + f(colour, 6) + f(slot - 1, 2) + f(frame, 5) + f(multiframe, 6) + f(0, 2) + f(0, 3) + [0, 0, 0] + f(sdu, 29)

def block1(p):
    return scramble(interleave(rcpc(p + crc16(p))))

def burst(p, rng):
    """255 symbols: q11-q22, phase bits, frequency correction, block 1, training, broadcast block, block 2, phase bits, q1-q10"""
    bits = (Q3[10:] + [0, 0] + FREQ + block1(p) + Y + list(rng.integers(0, 2, 30)) + list(rng.integers(0, 2, 216))
            + [0, 0] + Q3[:10])
    assert len(bits) == 510
    phase, sym = 0, []
    for i in range(0, 510, 2):
        phase += DPHI[(bits[i], bits[i + 1])]
        sym.append(np.exp(1j*np.pi/4*phase))
    return np.array(sym)

def rrc(sps, alpha=0.35, span=10):
    t = np.arange(-span*sps, span*sps + 1)/sps
    h = np.zeros_like(t)
    for i, x in enumerate(t):
        if abs(x) < 1e-9:
            h[i] = 1 - alpha + 4*alpha/np.pi
        elif abs(abs(4*alpha*x) - 1) < 1e-9:
            h[i] = alpha/np.sqrt(2)*((1 + 2/np.pi)*np.sin(np.pi/(4*alpha)) + (1 - 2/np.pi)*np.cos(np.pi/(4*alpha)))
        else:
            h[i] = (np.sin(np.pi*x*(1 - alpha)) + 4*alpha*x*np.cos(np.pi*x*(1 + alpha)))/(np.pi*x*(1 - (4*alpha*x)**2))
    return h/np.sqrt(np.sum(h**2))

def wave(sym, rng, lead=40, noise=0.02):
    up = np.zeros(len(sym)*SPS, complex)
    up[::SPS] = sym
    x = np.convolve(up, rrc(SPS), "same")
    x = np.concatenate((np.zeros(lead*SPS, complex), x, np.zeros(lead*SPS, complex)))
    return (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, block=1 << 20):
    rx, st, msgs = rp.profile.load("tetra/downlink_sync").rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=18000.0*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

def test_the_check_is_the_specs():
    c = rp.link.load("crc/crc16_genibus")
    assert c is not None
    assert len(Y) == 38 and len(Q3) == 22 and len(pdu()) == 60
    assert len(block1(pdu())) == 120

@pytest.mark.parametrize("block", [1 << 20, 997])
def test_a_synchronization_burst(block):
    rng = np.random.default_rng(3)
    got = [m for m in receive(wave(burst(pdu(), rng), rng), block) if m.crc_ok]
    assert len(got) == 1
    f = got[0].fields
    assert (f["system_code"], f["colour_code"], f["timeslot"], f["frame_number"], f["multiframe"], f["tm_sdu"]) == (1, 5, 1, 7, 33, 0x1234567)

@pytest.mark.parametrize("seed", range(4))
def test_noise_and_carrier_offset(seed):
    rng = np.random.default_rng(seed)
    x = wave(burst(pdu(colour=seed + 1, frame=seed + 2), rng), rng, noise=0.1)
    x = x*np.exp(2j*np.pi*rng.uniform(-300, 300)*np.arange(len(x))/(18000.0*SPS))
    got = [m for m in receive(x.astype(np.complex64)) if m.crc_ok]
    assert len(got) == 1 and got[0].fields["colour_code"] == seed + 1 and got[0].fields["frame_number"] == seed + 2

def test_a_corrupt_block_is_flagged():
    rng = np.random.default_rng(1)
    sym = burst(pdu(), rng)
    sym[55:90] = np.exp(1j*rng.uniform(0, 2*np.pi, 35)) # block 1 (symbols 48 to 107) half destroyed
    got = receive(wave(sym, rng))
    assert not any(m.crc_ok for m in got)

@pytest.mark.parametrize("at,turn", [(60, -1), (70, 1j), (95, -1j)])
def test_the_code_repairs_a_few_wrong_symbols(at, turn):
    rng = np.random.default_rng(2)
    sym = burst(pdu(frame=11), rng)
    sym[at:at + 2] *= turn # (two boundaries of the differential: a few wrong bits of the block)
    got = [m for m in receive(wave(sym, rng)) if m.crc_ok]
    assert len(got) == 1 and got[0].fields["frame_number"] == 11
