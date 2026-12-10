"""VDL Mode 4 bursts (vdl4/gfsk), against a modulator written here from ETSI EN 302 842-1 (19200 bit/s GFSK, index 0.25, BT 0.28,
NRZI, the 24-bit training sequence, HDLC flags and stuffing) and the HDLC X.25 FCS.

NOT VALIDATED against a real VDL Mode 4 signal: the FCS polynomial is assumed (the ETSI text names a CRC only) and the
frame's fields are not split (ICAO Doc 9816 not read), so this tests the profile against the same assumptions."""
import numpy as np

import rpps as rp

FS = 96000.0

def fcs(data):
    c = 0xFFFF
    for b in data:
        c ^= b
        for _ in range(8):
            c = (c >> 1) ^ 0x8408 if c & 1 else c >> 1
    return c ^ 0xFFFF

def transmission(msg, level=1):
    """A burst at 96 kS/s: 24 alternating training bits, flag, the bytes and FCS (least significant bit first, stuffed), flag;
    NRZI (a 0 changes the tone); GFSK BT 0.28, index 0.25"""
    body = bytes(msg) + fcs(msg).to_bytes(2, "little")
    stuffed, ones = [], 0
    for b in ((byte >> i) & 1 for byte in body for i in range(8)):
        stuffed.append(b)
        ones = ones + 1 if b else 0
        if ones == 5:
            stuffed.append(0)
            ones = 0
    flag = [0, 1, 1, 1, 1, 1, 1, 0]
    line = []
    for b in [i & 1 for i in range(24)] + flag + stuffed + flag + [0, 0]:
        level ^= 1 - b
        line.append(level)
    n = 40 # samples per bit while shaping (8 times the output's 5)
    x = np.repeat(2.0*np.array(line) - 1, n)
    sigma = np.sqrt(np.log(2))/(2*np.pi*0.28)*n
    g = np.exp(-0.5*(np.arange(-3*n, 3*n + 1)/sigma)**2)
    f = np.convolve(np.pad(x, 3*n, mode="edge"), g/g.sum(), "valid")
    return np.exp(1j*np.cumsum(f)*np.pi*0.25/n)[::8]

def channel(bursts, rng, esn0=None, cfo=0.0):
    parts = [np.zeros(int(0.2*FS))] # (the burst finder reads its floor from the silence before the first burst)
    for b in bursts:
        parts += [np.zeros(int(rng.uniform(0.005, 0.03)*FS)), b]
    x = np.concatenate(parts + [np.zeros(int(0.05*FS))])
    x = x*np.exp(1j*(2*np.pi*cfo/FS*np.arange(len(x)) + rng.uniform(0, 2*np.pi)))
    sigma = 1e-3 if esn0 is None else np.sqrt(5/10**(esn0/10)/2)
    return (x + sigma*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, **params):
    rx = rp.profile.load("vdl4/gfsk", **params).rx()
    rx(rp.Data(x, Fs=FS, sps=5, flush=True))
    return rx.take_messages()

def good(msgs):
    return [bytes(m.payload) for m in msgs if m.crc_ok]

def test_listed():
    assert "vdl4" in rp.profile.ls()

def test_bursts_with_the_training_sequence():
    rng = np.random.default_rng(1)
    msgs = [bytes(rng.integers(0, 256, 24).astype(np.uint8)) for _ in range(4)]
    assert good(receive(channel([transmission(m) for m in msgs], rng, esn0=28, cfo=800))) == msgs

def test_stuffed_runs_of_ones():
    rng = np.random.default_rng(2)
    msgs = [b"\xff\xff\xff\x7e\x7e" + bytes(10), bytes([0xFB]*18)]
    assert good(receive(channel([transmission(m) for m in msgs], rng, esn0=28))) == msgs

def test_noise_alone_gives_no_frame():
    rng = np.random.default_rng(3)
    z = (0.3*(rng.standard_normal(200000) + 1j*rng.standard_normal(200000))).astype(np.complex64)
    assert good(receive(z)) == []
