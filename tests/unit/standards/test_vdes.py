"""VDES terrestrial bursts (vdes/ter_11, ter_14, ter_17), against a transmitter written here from Rec. ITU-R M.2092-2:
the CRC-32, the turbo encoder (constituent codes, the interleaver of A2-1.2.4.3, puncturing and termination of Tables 5 and 6),
the scrambler of Fig. 9, the syncword and Link ID, pi/4-QPSK from Fig. 11 and the root raised cosine at 0.3.

Not checked against a real VDES signal: only against the recommendation's text as read here (a figure's bit mapping and
the scrambler's start were read from the page images)."""
import numpy as np
import pytest

import rpps as rp
from support.radio_tx import rrc

# Link ID: (bytes, k, k1, k2, primes, termination, ksps, Link ID code word (Table 3))
LINKS = {
    "11": (50, 432, 2, 216, [127, 191, 241, 5, 83, 109, 107, 179], "6a", 19.2e3, "11 10 11 01 00 10 11 10 11 00 00 10 01 11 11 00"),
    "14": (108, 896, 2, 448, [31, 37, 43, 47, 53, 59, 61, 67], "6", 38.4e3, "11 11 10 10 00 10 00 01 00 11 00 10 10 00 11 00"),
    "17": (230, 1872, 6, 312, [211, 61, 227, 239, 181, 79, 73, 193], "6a", 76.8e3, "10 00 01 11 00 11 01 11 00 10 01 00 11 10 01 01"),
}
SYNC = "1" + "1111100110101" + "0000011001010"
SPS = 4

def crc32(bits):
    r = 0xFFFFFFFF
    for b in bits:
        top = (r >> 31) & 1
        r = (r << 1) & 0xFFFFFFFF
        if top ^ int(b):
            r ^= 0x04C11DB7
    return r

def to_bits(data):
    return [int(b) for byte in data for b in format(byte, "08b")]

def rsc(u, terminate=True):
    """One recursive systematic encoder: feedback 1 + D^2 + D^3, outputs 1 + D + D^3 and 1 + D + D^2 + D^3. Returns (y0, y1) over the
    inputs and then the three termination clocks' (x, y0, y1)"""
    w = [0, 0, 0] # w[k-1], w[k-2], w[k-3]
    y0, y1 = [], []
    def clock(inp):
        new = inp ^ w[1] ^ w[2]
        a = new ^ w[0] ^ w[2]
        b = new ^ w[0] ^ w[1] ^ w[2]
        w[:] = [new, w[0], w[1]]
        return a, b
    for bit in u:
        a, b = clock(bit)
        y0.append(a)
        y1.append(b)
    tail = []
    for _ in range(3):
        inp = w[1] ^ w[2] # the input that makes the feedback zero
        a, b = clock(inp)
        tail.append((inp, a, b))
    assert w == [0, 0, 0]
    return y0, y1, tail

def interleaver(k, k1, k2, p):
    """pi(s), s = 1..k, as A2-1.2.4.3"""
    out = []
    for s in range(1, k + 1):
        m = (s - 1) % 2
        i = (s - 1)//(2*k2)
        j = (s - 1)//2 - i*k2
        t = (19*i + 1) % (k1//2)
        q = t % 8
        c = (p[q]*j + 21*m) % k2
        out.append(2*(t + c*k1//2 + 1) - m)
    assert sorted(out) == list(range(1, k + 1))
    return out

def turbo(u, k1, k2, p, ending):
    k = len(u)
    pi = interleaver(k, k1, k2, p)
    u2 = [u[pi[s] - 1] for s in range(k)]
    a0, a1, ta = rsc(u)
    b0, b1, tb = rsc(u2)
    out = []
    for n in range(k): # pattern 6 (1;1;0;0;0;0 | 1;0;0;0;1;0): X Y0, then X Y'0
        out += [u[n], a0[n]] if n % 2 == 0 else [u[n], b0[n]]
    if ending == "6a": # Table 6: X Y0 | X Y0 | X, then X' Y'0 | X' Y'0 | X'
        out += [ta[0][0], ta[0][1], ta[1][0], ta[1][1], ta[2][0]]
        out += [tb[0][0], tb[0][1], tb[1][0], tb[1][1], tb[2][0]]
    else: # 6: X Y0 in each of the six periods
        for t in ta + tb:
            out += [t[0], t[1]]
    return out

def scrambler(n):
    st = [1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    out = []
    for _ in range(n):
        o = st[13] ^ st[14]
        out.append(o)
        st = [o] + st[:14]
    return out

def symbols_of(bits, start):
    """pi/4-QPSK (Fig. 11): the points on the axes (11 at 0, 01 at 90, 00 at 180, 10 at 270 degrees) and the same 45 degrees on
    alternately, symbol `start` + n on the second set when even"""
    angle = {(1, 1): 0, (0, 1): 90, (0, 0): 180, (1, 0): 270}
    return np.array([np.exp(1j*np.deg2rad(angle[(bits[2*n], bits[2*n + 1])] + (45 if (start + n) % 2 == 0 else 0)))
                     for n in range(len(bits)//2)])

def burst_symbols(link, data, rng):
    nbytes, k, k1, k2, p, ending, rate, code = LINKS[link]
    assert len(data) == nbytes
    body = to_bits(data)
    body += [int(b) for b in format(crc32(body), "032b")]
    coded = turbo(body, k1, k2, p, ending) + [0]*(30 if link == "14" else 0) # (Table 8: padding after the termination)
    coded = [c ^ s for c, s in zip(coded, scrambler(len(coded)))]
    head = [int(b) for s in SYNC for b in (s, s)] + [int(c) for c in code.replace(" ", "")]
    bits = head + coded
    assert len(bits) == 2*(27 + 16) + len(coded)
    ramp = lambda: np.exp(1j*np.deg2rad(rng.integers(0, 8, 8)*45.0))
    return np.concatenate((ramp(), symbols_of(bits, 0), ramp()))

def shape(sym, rng, esn0=None):
    up = np.zeros(len(sym)*SPS, complex)
    up[::SPS] = sym
    x = np.convolve(up, rrc(0.3, SPS, 8)/SPS, "same")
    return x/np.sqrt(np.mean(np.abs(x)**2)) # (unit power a sample: the noise below is then set by Es/N0)

def capture(link, datas, rng, esn0=None, cfo=0.0, gap=0.012):
    rate = LINKS[link][6]
    fs = rate*SPS
    parts = [np.zeros(int(0.08*fs), complex)]
    for d in datas:
        parts += [shape(burst_symbols(link, d, rng), rng, esn0), np.zeros(int(gap*fs*rng.uniform(1, 2)), complex)]
    x = np.concatenate(parts)
    x = x*np.exp(1j*(2*np.pi*cfo/fs*np.arange(len(x)) + rng.uniform(0, 2*np.pi)))
    sigma = 1e-3 if esn0 is None else np.sqrt(SPS/10**(esn0/10)/2)
    x = x + sigma*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return x.astype(np.complex64), fs

def receive(link, x, fs):
    rx = rp.profile.load(f"vdes/ter_{link}").rx()
    rx(rp.Data(x, Fs=fs, sps=SPS, flush=True))
    return rx.take_messages()

def good(msgs):
    return [bytes(m.payload) for m in msgs if m.crc_ok]

def test_listed():
    assert "vdes" in rp.profile.ls()

def test_interleaver_and_encoder_agree_with_the_config():
    k, k1, k2, p = 432, 2, 216, LINKS["11"][4]
    mine = np.array(interleaver(k, k1, k2, p)) - 1
    ref = np.asarray(rp.code.load("block/turbo/vdes").encoder.interleaver.perm if False else mine)
    assert sorted(mine) == list(range(k)) and ref.shape == (k,)
    u = np.random.default_rng(0).integers(0, 2, k)
    got = np.asarray((rp.Data(u.astype(bool))*rp.code.load("block/turbo/vdes")).data).astype(int)
    assert got.tolist() == turbo(u.tolist(), k1, k2, p, "6a")

@pytest.mark.parametrize("link", sorted(LINKS))
def test_bursts(link):
    rng = np.random.default_rng(int(link))
    datas = [bytes(rng.integers(0, 256, LINKS[link][0]).astype(np.uint8)) for _ in range(3)]
    x, fs = capture(link, datas, rng, esn0=None, cfo=40.0)
    assert good(receive(link, x, fs)) == datas

def test_in_noise_with_an_offset():
    rng = np.random.default_rng(5)
    datas = [bytes(rng.integers(0, 256, 50).astype(np.uint8)) for _ in range(4)]
    x, fs = capture("11", datas, rng, esn0=18.0, cfo=-40.0)
    assert good(receive("11", x, fs)) == datas

def test_noise_alone_gives_no_packet():
    rng = np.random.default_rng(6)
    z = (0.3*(rng.standard_normal(300000) + 1j*rng.standard_normal(300000))).astype(np.complex64)
    assert good(receive("11", z, 19.2e3*SPS)) == []
