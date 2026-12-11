"""IEEE 802.11be U-SIG (profile/ieee80211be/u_sig) against bursts built here: L-STF, L-LTF, L-SIG, RL-SIG (L-SIG again) and the two
U-SIG symbols (52 data carriers, BPSK, K=7 rate 1/2, 26 bits each, CRC-4 over 42 bits), through an echo channel with a carrier offset"""
import numpy as np
import pytest

import rpps as rp

LTF = [1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 0,
       1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1]
STF = {-24: 1, -20: -1, -16: 1, -12: -1, -8: -1, -4: 1, 4: -1, 8: -1, 12: 1, 16: 1, 20: 1, 24: 1}
L_DATA = [k for k in range(-26, 27) if k and abs(k) not in (7, 21)]
HE_DATA = [k for k in range(-28, 29) if k and abs(k) not in (7, 21)]

def lsb(v, n):
    return [(v >> i) & 1 for i in range(n)]

def scramble(bits, seed):
    s = lsb(seed, 7)
    out = []
    for b in bits:
        f = s[6] ^ s[3]
        s = [f] + s[:6]
        out.append(int(b) ^ f)
    return np.array(out, np.uint8)

POLARITY = 1 - 2.0*scramble(np.zeros(127, int), 127)

def crc4(bits):
    """The 4 most significant bits of HT-SIG's CRC-8 (x^8 + x^2 + x + 1, all ones to start, sent inverted), c7 first"""
    reg = 0xFF
    for b in bits:
        top = (reg >> 7) ^ int(b)
        reg = ((reg << 1) & 0xFF) ^ (0x07 if top else 0)
    return [((reg ^ 0xFF) >> i) & 1 for i in range(7, 3, -1)]

def convolve(bits):
    x = np.concatenate((np.zeros(6, np.uint8), np.asarray(bits, np.uint8)))
    taps = lambda g: [int(c) for c in f"{g:07b}"]
    a, b = (sum(t*x[6 - d:len(x) - d] for d, t in enumerate(taps(g))) % 2 for g in (0o133, 0o171))
    return np.stack((a, b), axis=1).reshape(-1)

def interleave(bits, ncol):
    k = np.arange(len(bits))
    i = (len(bits)//ncol)*(k % ncol) + k//ncol
    out = np.zeros(len(bits), np.uint8)
    out[i] = bits
    return out

def symbol(carriers, length=80, prefix=16):
    grid = np.zeros(64, complex)
    for k, v in carriers.items():
        grid[k % 64] = v
    return (np.fft.ifft(grid)*64/np.sqrt(52))[(np.arange(length) - prefix) % 64]

def sig_symbol(bits, n, data=L_DATA):
    c = dict(zip(data, 2.0*bits - 1))
    c.update({k: POLARITY[n]*v for k, v in zip((-21, -7, 7, 21), (1, 1, 1, -1))})
    return symbol(c)

def usig_bits(version=0, bw=2, ul_dl=0, bss_color=21, txop=127, disregard=31, validate=1, ppdu=1, punctured=31, sig_mcs=1, sig_symbols=7):
    """Tables 36-26 and 36-27 as laid out in iwlwifi's masks, each field least significant bit first"""
    u1 = lsb(version, 3) + lsb(bw, 3) + [ul_dl] + lsb(bss_color, 6) + lsb(txop, 7) + lsb(disregard, 5) + [validate]
    u2 = lsb(ppdu, 2) + [1] + lsb(punctured, 5) + [1] + lsb(sig_mcs, 2) + lsb(sig_symbols, 5)
    assert len(u1) == 26 and len(u2) == 16
    return u1 + u2 + crc4(u1 + u2) + [0]*6

def burst(rng, **fields):
    lsig = [1, 1, 0, 1, 0] + lsb(40, 12)
    lsig += [sum(lsig) & 1] + [0]*6
    coded = convolve(usig_bits(**fields))
    l = interleave(convolve(lsig), 16)
    parts = [symbol({k: v*(1 + 1j)*np.sqrt(13/6) for k, v in STF.items()}, 160, 0),
             symbol({k: LTF[k + 26] for k in range(-26, 27) if k}, 160, 32),
             sig_symbol(l, 0), sig_symbol(l, 1), # L-SIG and its repetition
             sig_symbol(interleave(coded[:52], 13), 2, HE_DATA), sig_symbol(interleave(coded[52:], 13), 3, HE_DATA)]
    for n in range(4):
        parts.append(sig_symbol(rng.integers(0, 2, 48), 4 + n))
    return np.concatenate(parts)

def channel(bursts, rng, snr_db=30, cfo=60e3/20e6, echoes=(1, 0, 0, 0.35j, 0, -0.15)):
    taps = np.array(echoes)/np.linalg.norm(echoes)
    gap = 1200
    parts = [np.convolve(np.concatenate((np.zeros(gap), b, np.zeros(gap//2))), taps)[:len(b) + gap + gap//2] for b in bursts]
    x = np.concatenate(parts + [np.zeros(gap)])
    x = x*np.exp(2j*np.pi*cfo*np.arange(len(x)) + 1j)
    sd = np.sqrt(np.mean(np.abs(bursts[0])**2)/10**(snr_db/10)/2)
    return (x + sd*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, cuts=None):
    run = rp.profile.load("ieee80211be/u_sig").rx()
    stream, at, got = None, 0, []
    for n in cuts if cuts is not None else [len(x)]:
        d = rp.Data(x[at:at + n], Fs=20e6, flush=at + n >= len(x), stream=stream)
        stream, at = d.stream, at + n
        run(d)
        got += run.take_messages()
        if at >= len(x):
            break
    return got

def he(got):
    return [m for m in got if m.kind == "usigh" and m.crc_ok]

def test_the_crc_is_the_headers():
    m = usig_bits()[:42]
    assert list(rp.link.load("header/ieee80211be_usig").crc.field(np.array(m, bool))) == crc4(m)

@pytest.mark.parametrize("fields", [{}, {"bw": 5, "bss_color": 63, "version": 1, "sig_mcs": 3}, {"ul_dl": 1, "txop": 0, "punctured": 3, "sig_symbols": 0}])
def test_usig_fields(fields):
    rng = np.random.default_rng(3)
    got = he(receive(channel([burst(rng, **fields)], rng)))
    assert len(got) == 1
    want = {"version": 0, "bw": 2, "bss_color": 21, "txop": 127, "ul_dl": 0, "punctured": 31, "sig_mcs": 1, "sig_symbols": 7, **fields}
    assert all(got[0].fields[k] == v for k, v in want.items())

@pytest.mark.parametrize("seed", range(4))
def test_noise_and_several_bursts(seed):
    rng = np.random.default_rng(seed)
    got = he(receive(channel([burst(rng, bss_color=m) for m in (1, 6, 10)], rng, snr_db=24 + seed)))
    assert [m.fields["bss_color"] for m in got] == [1, 6, 10]

@pytest.mark.parametrize("cut", [4096, 997])
def test_any_block_cut(cut):
    rng = np.random.default_rng(9)
    x = channel([burst(rng, bss_color=3), burst(rng, bss_color=8)], rng)
    got = he(receive(x, cuts=[cut]*(len(x)//cut + 1)))
    assert [m.fields["bss_color"] for m in got] == [3, 8]
