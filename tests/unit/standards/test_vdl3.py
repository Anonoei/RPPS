"""VDL Mode 3 bursts (vdl3/burst: V/D, M uplink, M downlink), against a transmitter written here from ICAO Annex 10 Vol III
6.4.2 and 6.4.4: the training sequences S2, S2* and S1, the extended Golay (24,12) of 6.4.4.1.2, the Reed-Solomon (72,62) over
GF(256) with x^8+x^7+x^2+x+1 and roots alpha^120..129, the X^15+X+1 scrambler, differential 8PSK by Table 6-1.

Not checked against a real VDL Mode 3 signal: the RS bit order and the shortening (fill in front) and the split of the raised
cosine into two root raised cosines are assumptions."""
import numpy as np
import pytest

import rpps as rp
from support.radio_tx import rrc

SPS = 4
FS = 10500*SPS
G = """110101110001100000000000 011111001001010000000000 111010010101001000000000 011000111011000100000000
111001101100000010000000 101100110110000001000000 100110011011000000100000 010110111100000000010000
001011011110000000001000 000101101111000000000100 110111000110000000000010 101011100011000000000001""".split()
G = np.array([[int(c) for c in r] for r in G])
SEQ = {"vd": "000 111 011 010 000 100 001 010 100 101 011 110 001 110 101 111",
       "m_up": "000 001 101 100 110 010 111 100 010 011 101 000 111 000 011 001",
       "m_up_3t": "000 001 101 100 110 010 111 100 010 011 101 000 111 000 011 001",
       "h": "000 001 101 100 110 010 111 100 010 011 101 000 111 000 011 001",
       "m_entry": "000 001 111 111 100 000 110 101 010 000 101 001 100 011 010 011",
       "m_down": "000 111 001 001 010 110 000 011 100 110 011 111 010 101 100 101"}
USER = {"vd": 508, "m_up": 48, "m_down": 24, "m_up_3t": 192, "h": 60, "m_entry": 24}
# Table 6-1: (X, Y, Z) -> phase change in 45 degree steps
STEP = {(0, 0, 0): 0, (0, 0, 1): 1, (0, 1, 1): 2, (0, 1, 0): 3, (1, 1, 0): 4, (1, 1, 1): 5, (1, 0, 1): 6, (1, 0, 0): 7}

def golay(bits):
    return list(np.array(bits) @ G % 2)

def gf_tables():
    exp, x = [0]*510, 1
    for i in range(255):
        exp[i] = exp[i + 255] = x
        x <<= 1
        if x & 0x100:
            x ^= 0x187
    log = {exp[i]: i for i in range(255)}
    return exp, log

def rs_parity(data):
    exp, log = gf_tables()
    mul = lambda a, b: 0 if a == 0 or b == 0 else exp[log[a] + log[b]]
    gen = [1]
    for i in range(120, 130):
        nxt = [0]*(len(gen) + 1)
        for j, c in enumerate(gen):
            nxt[j] ^= c
            nxt[j + 1] ^= mul(c, exp[i])
        gen = nxt
    rem = list(data) + [0]*10 # (shortened code: the fill is in front of the data, ASSUMED)
    for j in range(len(data)):
        c = rem[j]
        if c:
            for k in range(1, 11):
                rem[j + k] ^= mul(gen[k], c)
    return rem[len(data):]

def scrambler(n):
    reg, out = [int(c) for c in "110100101011001"], []
    for _ in range(n + 15): # (the first 15 bits the register gives are not used: Annex 10 Vol I Table D-7 shows it)
        out.append(reg[-1])
        reg = [reg[-1] ^ reg[0]] + reg[:-1]
    return out[15:]

def burst_bits(kind, user):
    if kind == "vd":
        head = golay(user[:12])
        octs = [int("".join(str(b) for b in user[12 + 8*i:20 + 8*i]), 2) for i in range(62)]
        body = [int(b) for o in octs + rs_parity(octs) for b in format(o, "08b")]
        coded = list(head) + body
    else:
        coded = [b for i in range(len(user)//12) for b in golay(user[12*i:12*i + 12])]
    coded = [int(c) ^ s for c, s in zip(coded, scrambler(len(coded)))]
    return [int(b) for b in SEQ[kind].replace(" ", "")] + coded

def symbols(bits):
    ph, out = 0, []
    for i in range(0, len(bits), 3):
        ph += STEP[tuple(bits[i:i + 3])]
        out.append(np.exp(1j*np.pi/4*ph))
    return np.array(out)

def shape(sym):
    up = np.zeros(len(sym)*SPS, complex)
    up[::SPS] = sym
    x = np.convolve(up, rrc(0.6, SPS, 16)/SPS, "full")
    return x/np.sqrt(np.mean(np.abs(x)**2))

def capture(kind, users, rng, esn0=None, cfo=0.0):
    parts = [np.zeros(int(0.2*FS), complex)]
    for u in users:
        parts += [shape(symbols(burst_bits(kind, u))), np.zeros(int(0.01*FS*rng.uniform(1, 2)), complex)]
    x = np.concatenate(parts)
    x = x*np.exp(1j*(2*np.pi*cfo/FS*np.arange(len(x)) + rng.uniform(0, 2*np.pi)))
    sigma = 1e-3 if esn0 is None else np.sqrt(SPS/10**(esn0/10)/2)
    x = x + sigma*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return x.astype(np.complex64)

def receive(kind, x):
    rx = rp.profile.load("vdl3/burst", burst=kind).rx()
    rx(rp.Data(x, Fs=FS, sps=SPS, flush=True))
    return rx.take_messages()

def bits_of(m, n):
    return np.unpackbits(np.frombuffer(bytes(m.payload), np.uint8))[:n].tolist()

@pytest.mark.parametrize("kind", SEQ)
def test_bursts(kind):
    rng = np.random.default_rng(1)
    users = [[int(b) for b in rng.integers(0, 2, USER[kind])] for _ in range(3)]
    got = [bits_of(m, USER[kind] - (12 if kind == 'vd' else 0)) for m in receive(kind, capture(kind, users, rng, None, 30.0))]
    want = [u if kind != "vd" else u[12:] for u in users]
    assert got == want

@pytest.mark.parametrize("kind", SEQ)
def test_in_noise(kind):
    rng = np.random.default_rng(2)
    users = [[int(b) for b in rng.integers(0, 2, USER[kind])] for _ in range(4)]
    got = [bits_of(m, USER[kind] - (12 if kind == 'vd' else 0)) for m in receive(kind, capture(kind, users, rng, 22.0, -20.0))
           if m.payload is not None] # (no check word: a burst the noise made up may come out as well)
    want = [u if kind != "vd" else u[12:] for u in users]
    assert all(w in got for w in want)

def test_noise_alone_gives_no_packet():
    rng = np.random.default_rng(6)
    z = (0.3*(rng.standard_normal(100000) + 1j*rng.standard_normal(100000))).astype(np.complex64)
    assert receive("vd", z) == []
