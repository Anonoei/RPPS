"""UMTS downlink primary CCPCH (profile/umts/pccpch) against a cell built here from 3GPP TS 25.211/25.212/25.213: the primary
CPICH and P-CCPCH (and other channels as interference) spread by OVSF codes, scrambled by the primary scrambling code, root-raised
cosine 0.22 at 4 samples a chip; the BCH block's CRC-16, tail, K=9 rate 1/2 code, 1st interleaver (2 columns), radio frame
segmentation, 2nd interleaver (30 columns) and QPSK, 270 bits a radio frame"""
import functools

import numpy as np
import pytest

import rpps as rp

SPS, FS = 4, 15.36e6
P2 = [0, 20, 10, 5, 15, 25, 3, 13, 23, 8, 18, 28, 1, 11, 21, 6, 16, 26, 4, 14, 24, 19, 9, 29, 12, 2, 7, 22, 27, 17]

def lfsr(taps, init, n):
    """x(i + 18) = sum of x(i + t): 25.213 5.2.2's recursions, written out"""
    x = list(init)
    while len(x) < n:
        i = len(x) - 18
        x.append(sum(x[i + t] for t in taps) % 2)
    return np.array(x)

@functools.lru_cache(maxsize=None)
def scrambling(primary):
    n, M = 16*primary, 2**18 - 1
    x = lfsr((0, 7), [1] + [0]*17, M + n + 131072 + 38400)
    y = lfsr((0, 5, 7, 10), [1]*18, M + 131072 + 38400)
    z = lambda i: 1 - 2*((x[(i + n) % M] + y[i % M]) % 2)
    i = np.arange(38400)
    return z(i) + 1j*z(i + 131072)

def ovsf(sf, k):
    """25.213 4.3.1.1 as a recursion from C(1, 0)"""
    code = {(1, 0): np.array([1])}
    for s in (2**j for j in range(1, 9)):
        for j in range(s//2):
            c = code[(s//2, j)]
            code[(s, 2*j)], code[(s, 2*j + 1)] = np.concatenate((c, c)), np.concatenate((c, -c))
    return code[(sf, k)]

def crc16(bits):
    r = 0
    for b in bits:
        top = ((r >> 15) & 1) ^ int(b)
        r = (r << 1) & 0xFFFF
        if top:
            r ^= 0x1021
    return [(r >> (15 - i)) & 1 for i in range(16)]

def conv(bits):
    """K=9, G0 = 561 and G1 = 753 octal (the leftmost tap on the newest bit), output G0 then G1"""
    reg, out = 0, []
    for b in bits:
        reg = (reg >> 1) | (int(b) << 8)
        for g in (0o561, 0o753):
            out.append(bin(reg & g).count("1") & 1)
    return np.array(out, np.uint8)

def interleave_2nd(u):
    return np.array(u).reshape(len(u)//30, 30)[:, P2].T.reshape(-1)

def bch_frames(block):
    coded = conv(list(block) + crc16(block) + [0]*8).reshape(-1, 2) # 540 bits
    y = np.concatenate((coded[:, 0], coded[:, 1])) # 1st interleaver, two columns <0, 1>, then segmentation
    return [interleave_2nd(y[:270]), interleave_2nd(y[270:])]

def frame_chips(bits, primary, rng):
    pairs = bits.reshape(-1, 2)
    qpsk = ((1 - 2.0*pairs[:, 0]) + 1j*(1 - 2.0*pairs[:, 1]))/np.sqrt(2)
    pccpch = np.zeros(150, complex)
    for s in range(15): # the first of a slot's ten symbols is where the synchronisation channel is
        pccpch[s*10 + 1:s*10 + 10] = qpsk[s*9:s*9 + 9]
    chips = np.repeat(np.full(150, (1 + 1j)/np.sqrt(2)), 256)*np.tile(ovsf(256, 0), 150) + np.repeat(pccpch, 256)*np.tile(ovsf(256, 1), 150)
    for k in range(3): # other channels
        data = ((rng.integers(0, 2, 150)*2 - 1) + 1j*(rng.integers(0, 2, 150)*2 - 1))/np.sqrt(2)
        chips = chips + 0.5*np.repeat(data, 256)*np.tile(ovsf(256, 10 + k), 150)
    return chips*scrambling(primary)

def rrc(beta=0.22, span=16):
    t = np.arange(-span*SPS, span*SPS + 1)/SPS
    with np.errstate(all="ignore"):
        h = (np.sin(np.pi*t*(1 - beta)) + 4*beta*t*np.cos(np.pi*t*(1 + beta)))/(np.pi*t*(1 - (4*beta*t)**2))
    h[span*SPS] = 1 - beta + 4*beta/np.pi
    h[np.isclose(np.abs(t), 1/(4*beta))] = beta/np.sqrt(2)*((1 + 2/np.pi)*np.sin(np.pi/(4*beta)) + (1 - 2/np.pi)*np.cos(np.pi/(4*beta)))
    return h/np.sqrt(np.sum(h**2))

def cell(ttis=7, primary=0, seed=1, snr=20, cfo=0.0, echoes=(1,)):
    rng = np.random.default_rng(seed)
    blocks = [rng.integers(0, 2, 246) for _ in range(ttis)]
    chips = np.concatenate([frame_chips(f, primary, rng) for b in blocks for f in bch_frames(b)])
    x = np.zeros(len(chips)*SPS, complex)
    x[::SPS] = chips
    y = np.convolve(np.convolve(x, rrc())[:len(x)], echoes)[:len(x)]
    y = y/np.sqrt(np.mean(np.abs(y)**2))*np.exp(2j*np.pi*cfo/FS*np.arange(len(y)))
    sd = 10**(-snr/20)/np.sqrt(2)
    return blocks, (y + sd*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))).astype(np.complex64)

def receive(y, primary=0, cuts=None):
    run = rp.profile.load("umts/pccpch", primary=primary).rx()
    stream, at, got = None, 0, []
    for n in cuts if cuts is not None else [len(y)]:
        d = rp.Data(y[at:at + n], Fs=FS, sps=SPS, flush=at + n >= len(y), stream=stream)
        stream, at = d.stream, at + n
        run(d)
        got += run.take_messages()
        if at >= len(y):
            break
    return [np.unpackbits(np.frombuffer(m.payload, np.uint8))[:246] for m in got if m.crc_ok and m.payload]

def which(blocks, got):
    return [next((i for i, b in enumerate(blocks) if np.array_equal(b, g)), None) for g in got]

def test_the_scrambling_code_is_25_213s():
    for primary in (0, 5, 511):
        s = rp.sequence.load("umts_scramble", primary=primary).symbols
        assert np.array_equal(s, scrambling(primary))
    c = rp.sequence.load("umts_cpich", primary=3).symbols
    assert np.allclose(c, scrambling(3)*(1 + 1j))

def test_the_channelisation_codes_are_the_ovsf_tree():
    for sf, k in ((4, 1), (8, 5), (16, 9), (256, 0), (256, 1), (256, 77)):
        assert np.array_equal(rp.sequence.load("umts_ovsf", sf=sf, k=k).chips[0], ovsf(sf, k))
    with pytest.raises(ValueError):
        rp.sequence.load("umts_ovsf", sf=6, k=1)

def test_the_bch_block_is_read():
    blocks, y = cell()
    assert which(blocks, receive(y)) == list(range(6))

@pytest.mark.parametrize("fields", [
    {"cfo": 5000.0}, {"cfo": -6000.0, "snr": 10}, {"snr": 2}, {"primary": 17},
    {"echoes": (1, 0, 0, 0, 0.4j)}, {"echoes": (1, 0, 0.7)}])
def test_offsets_noise_other_cells_and_paths(fields):
    blocks, y = cell(**fields)
    assert which(blocks, receive(y, fields.get("primary", 0))) == list(range(6))

def test_a_start_in_the_middle_of_a_tti():
    blocks, y = cell(ttis=8)
    got = which(blocks, receive(y[38400*SPS + 7:]))
    assert got == list(range(1, 1 + len(got))) and len(got) >= 5

def test_another_primary_code_reads_nothing():
    _, y = cell(primary=17)
    assert receive(y, 0) == []

def test_any_block_cut():
    blocks, y = cell(snr=15)
    assert which(blocks, receive(y, cuts=[100003]*(len(y)//100003 + 1))) == list(range(6))
