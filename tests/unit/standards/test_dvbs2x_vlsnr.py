"""DVB-S2X VL-SNR frames (EN 302 307-2 V1.4.1) received by dvbs2x/vlsnr, from a transmitter written here from the text:
the header's rows and sequences, the pilot layout of figures 17 and 18, the PL scrambling of clause 5.5.4.1 (the sequence
restarted after the PLHEADER and counting over the VL-SNR header, as GNU Radio's gr-dtv sends it); the codes and the
PLHEADER are RPPS's (tested against the text in test_dvbs2x.py and test_dvbs2.py)"""
import numpy as np
import pytest

import rpps as rp

# Clause 5.5.2.5: the 16 rows of 56 bits
ROWS = [0xFBF23E837F9BC4, 0x98708E0B39345E, 0xF6A2C9FE1B1737, 0x8418D95A6F997A, 0x7B7D7B3E9FC9EA, 0x5E78BA03A6D51A,
        0x279CC26543ECD0, 0x342B0498BF3D7D, 0xADD036E9D5312F, 0x1061C6DF826237, 0x72D3E0907384C7, 0x3BD5ACEE25E2C9,
        0x59087D82615ADA, 0xE9AF0172CF9DA7, 0x3F4835A4063F07, 0x23C9AEECF2ED41]
# Table 18b by index: the rows' signs, and the frame: mother LDPC, Xs, P, Xp, BCH, spreading, set
FRAMES = {
    0: ("++++++++++++++++", "dvbs2x_64800_2_9", 0, 15, 3240, "dvbs2x_2_9", 1, 1),
    1: ("+-+-+-+-+-+-+-+-", "dvbs2x_32400_1_5", 640, 25, 980, "dvbs2x_medium_1_5", 1, 1),
    2: ("++--++--++--++--", "dvbs2x_32400_11_45", 0, 15, 1620, "dvbs2x_medium_11_45", 1, 1),
    3: ("+--++--++--++--+", "dvbs2x_32400_1_3", 0, 13, 1620, "dvbs2x_medium_1_3", 1, 1),
    4: ("++++----++++----", "dvbs2_16200_1_4", 560, 30, 250, "dvbs2x_short_2680", 2, 1),
    5: ("+--+-++-+--+-++-", "dvbs2x_16200_11_45", 0, 15, 810, "dvbs2x_short_11_45", 2, 1),
    9: ("++----++++----++", "dvbs2_16200_1_4", 0, 10, 1224, "dvbs2_short_1_4", 1, 2),
    10: ("+-+--+-++-+--+-+", "dvbs2x_16200_4_15", 0, 8, 1224, "dvbs2x_short_4_15", 1, 2),
    11: ("--------++++++++", "dvbs2_16200_1_3", 0, 8, 1224, "dvbs2_short_1_3", 1, 2),
    12: ("+-+-+-+--+-+-+-+", None, 0, 0, 0, None, 1, 2), # the dummy frame
}

def gold(n):
    """The PL scrambling sequence's z, and R(i) = 2 z(i + 131072) + z(i)"""
    N = (1 << 18) - 1
    x, y = np.zeros(N, np.uint8), np.ones(N, np.uint8)
    x[0] = 1
    for i in range(N - 18):
        x[i + 18] = x[i + 7] ^ x[i]
        y[i + 18] = y[i + 10] ^ y[i + 7] ^ y[i + 5] ^ y[i]
    z = x ^ y
    i = np.arange(n)
    return 2*z[(i + 131072) % N].astype(int) + z[i]

R = None

def header_bits(index):
    signs = FRAMES[index][0]
    rows = [[(row >> (55 - k)) & 1 ^ (s == "-") for k in range(56)] for row, s in zip(ROWS, signs)]
    return np.array([0, 0] + [int(b) for r in rows for b in r] + [0, 0])

def pi2(bits):
    """pi/2-BPSK (clause 5.4.0a): 45 degrees for the odd symbols (counted from 1), 135 for the even ones"""
    k = np.arange(len(bits))
    return (1 - 2.0*bits)*np.exp(1j*np.deg2rad(45 + 90*(k % 2)))

def pilot_layout(data, set_):
    """Figures 17 and 18: data symbols and pilot blocks in order; True where a pilot is"""
    parts = [(540, False), (36, True)]
    if set_ == 1:
        for size, extra in [(703, 34)]*18 + [(702, 36)]*3:
            parts += [(size, False), (extra, True), (size, False), (36, True)]
    else:
        for size, extra in [(704, 32)]*9 + [(702, 36)]:
            parts += [(size, False), (extra, True), (size, False), (36, True)]
    parts.append((data - sum(n for n, p in parts if not p), False))
    return np.concatenate([np.full(n, p) for n, p in parts])

def frame(index, u):
    """The PLFRAME of table 18b's `index` carrying the BCH message u (None: the dummy)"""
    global R
    if R is None:
        R = gold(40000)
    _, parent, xs, p, xp, bch, spread, set_ = FRAMES[index]
    plh = rp.symbol.load_header("dvbs2_pl").encode_fields({"s2x": 1, "modcod": 0, "short": set_ - 1, "pilots": 1})
    head = np.concatenate((plh, pi2(header_bits(index))))
    n_data = 30780 if set_ == 1 else 14976
    if parent is None:
        data = np.full(n_data, (1 + 1j)/np.sqrt(2))
        step = 90
    else:
        mother = rp.code.load("block/ldpc/" + parent).encoder
        outer = rp.code.load("block/bch/" + bch).encoder.encode(u)
        w = mother.encode(np.concatenate((np.zeros(xs, bool), outer)))
        keep = np.ones(len(w), bool)
        keep[:xs] = False
        keep[mother.num + p*np.arange(xp)] = False
        w = np.repeat(w[keep], spread)
        if index == 0: # QPSK 2/9, DVB-S2's mapping: the first bit says the sign of I, the second of Q
            data = ((1 - 2.0*w[0::2]) + 1j*(1 - 2.0*w[1::2]))/np.sqrt(2)
            step = 90
        else:
            data = pi2(w.astype(float))
            step = 180
    assert len(data) == n_data
    pilots = pilot_layout(n_data, set_)
    body = np.full(len(pilots), (1 + 1j)/np.sqrt(2))
    body[~pilots] = data
    turn = np.where(pilots, 90, step)*R[900 + np.arange(len(body))]
    out = np.concatenate((head, body*np.exp(1j*np.deg2rad(turn))))
    assert len(out) == (33282 if set_ == 1 else 16686)
    return out

def kbch(index):
    return rp.code.load("block/bch/" + FRAMES[index][5]).encoder.num

def stream(indices, seed):
    """Frames one after another and their BBFRAMEs' data bits"""
    rng = np.random.default_rng(seed)
    frames, data = [], []
    for index in indices:
        if FRAMES[index][5] is None:
            frames.append(frame(index, None))
            continue
        d = rng.integers(0, 2, kbch(index) - 80).astype(bool)
        u = rp.Data(d, Fs=1.0, sps=1, flush=True)
        bb2 = rp.link.load("header/dvbs2_bb")
        bb2.control(length=kbch(index))
        u = (u*bb2*rp.code.scram.load("additive/dvbs2_bb")).data
        frames.append(frame(index, np.asarray(u, bool)))
        data.append(d)
    return np.concatenate(frames), np.concatenate(data)

def channel(symbols, esn0, seed, sps=4, cfo=0.0, phase=0.0, lead=3000.0, clock=0.0):
    """The symbols shaped (rrc 0.35), noise at `esn0`, a carrier offset (cycles a symbol), a sample clock offset"""
    o = rp.Data(symbols.astype(np.complex64), Fs=1.0, sps=1, flush=True) + rp.wave.Shape(sps, rp.signal.filters.load("pulse/rrc/0p35"))
    x = np.concatenate((np.zeros(int(lead*sps), np.complex64), o.data, np.zeros(400, np.complex64)))
    if clock:
        t = np.arange(int(len(x)/(1 + clock)) - 1)*(1 + clock)
        x = np.interp(t, np.arange(len(x)), x.real) + 1j*np.interp(t, np.arange(len(x)), x.imag)
    n = np.arange(len(x))
    x = x*np.exp(1j*(phase + 2*np.pi*cfo/sps*n))
    es = np.mean(np.abs(o.data)**2)*sps
    sigma = np.sqrt(es/10**(esn0/10)/2)
    rng = np.random.default_rng(seed)
    x = x + sigma*(rng.normal(size=len(x)) + 1j*rng.normal(size=len(x)))
    return rp.Data(x.astype(np.complex64), Fs=float(sps), sps=sps, delay=o.delay, flush=True)

def receive(x, **kw):
    p = rp.profile.load("dvbs2x/vlsnr", **kw)
    return p.rx()(x)

ALL = (0, 1, 2, 3, 4, 5, 9, 10, 11)

def test_every_frame_and_the_dummy():
    """Every VL-SNR MODCOD and a dummy frame in one carrier, with a carrier offset and a sample clock 8 ppm off"""
    sym, data = stream((1, 11, 12, 0, 4, 9, 2, 3, 5, 10), 1)
    out = receive(channel(sym, 5.0, 2, cfo=0.001, phase=0.7, clock=8e-6))
    assert np.array_equal(np.asarray(out.data).astype(bool), data)
    assert [(f["inverted"], f["walsh"]) for _, f, _ in out.stream.control.fields("vlh")][:3] == [(0, 1), (1, 8), (0, 9)]
    assert out.stream.est["dvbs2_bb"]["crc_failed"] == 0

# Es/N0 [dB] 0.7 dB above the lowest at which 12 of 12 frames came out (or 11): 1 to 1.7 dB above the standard's ideal
# figures (tables 20a-20c), as with ideal synchronisation
@pytest.mark.parametrize("index, esn0", [(0, -0.5), (4, -7.8), (5, -6.8), (1, -4.5), (10, -3.5)])
def test_sensitivity(index, esn0):
    """Acquisition (the preamble found at every frame), timing, carrier and decoding in noise"""
    sym, data = stream((index,)*5, index)
    out = receive(channel(sym, esn0, 10 + index, cfo=-0.0031, clock=-5e-6))
    got = [f["word"] for _, f, _ in out.stream.control.fields("frame")]
    assert got == [f"index{index}"]*5
    assert all(abs(f["cfo"] + 0.0031) < 3e-4 for _, f, _ in out.stream.control.fields("frame"))
    assert np.array_equal(np.asarray(out.data).astype(bool), data)

def test_any_block_cut():
    sym, data = stream((9, 12, 11, 10), 4)
    x = channel(sym, 0.0, 5, cfo=0.002, lead=500)
    rx, st, outs = rp.profile.load("dvbs2x/vlsnr").rx(), None, []
    cuts = [0, 0, 7, 5000, 5000, 23001, 100003]
    while cuts[-1] < len(x.data):
        cuts.append(cuts[-1] + 29989)
    for a, b in zip(cuts[:-1], cuts[1:]):
        d = rp.Data(x.data[a:b], Fs=x.Fs, sps=4, delay=x.delay, stream=st, flush=b >= len(x.data))
        st = d.stream
        outs.append(np.asarray(rx(d).data).astype(bool))
    assert np.array_equal(np.concatenate(outs), data)

def test_noise_and_other_carriers_hold_no_frames():
    rng = np.random.default_rng(9)
    n = (rng.normal(size=1_000_000) + 1j*rng.normal(size=1_000_000)).astype(np.complex64)
    assert not receive(rp.Data(n, Fs=4.0, sps=4, flush=True)).stream.control.fields("frame")

def test_profile_transmits_the_frames():
    """The profile's transmit side sends the symbols this file's transmitter does"""
    sym, data = stream((1, 0, 5, 11), 6)
    rows = {r["index"]: r for r in rp.profile.table("dvbs2x/vlsnr").rows.values()}
    frames = [{k: rows[i][k] for k in ("inverted", "walsh")} for i in (1, 0, 5, 11)]
    p = rp.profile.load("dvbs2x/vlsnr")
    o = p.tx()(rp.Data(data, Fs=1e6, sps=1, flush=True), fields=frames)
    want = rp.Data(sym.astype(np.complex64), Fs=1e6, sps=1, flush=True) + rp.wave.Shape(4, rp.signal.filters.load("pulse/rrc/0p35"))
    assert len(o.data) == len(want.data) and np.allclose(o.data, want.data, atol=1e-4)
