"""IEEE 802.11ax HE headers (profile/ieee80211ax/he_sig) against bursts built here: L-STF, L-LTF, L-SIG, RL-SIG (L-SIG again) and the two
HE-SIG-A symbols (52 data carriers, BPSK, K=7 rate 1/2, 26 bits each, CRC-4 over 42 bits), through an echo channel with a carrier offset"""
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

def he_sig_a_bits(fmt=1, beam_change=0, ul_dl=0, mcs=5, dcm=0, bss_color=17, spatial_reuse=15, bw=0, gi_ltf=2, nsts=1, txop=127,
                  coding=1, ldpc_extra=0, stbc=0, beamformed=0, pre_fec=1, pe=0, doppler=0):
    """Table 27-18 (Realtek's halbb_snif_ex.h), each field least significant bit first"""
    a1 = [fmt, beam_change, ul_dl] + lsb(mcs, 4) + [dcm] + lsb(bss_color, 6) + [1] + lsb(spatial_reuse, 4) + lsb(bw, 2) + lsb(gi_ltf, 2) \
        + lsb(nsts, 3)
    a2 = lsb(txop, 7) + [coding, ldpc_extra, stbc, beamformed] + lsb(pre_fec, 2) + [pe, 1, doppler]
    assert len(a1) == 26 and len(a2) == 16
    return a1 + a2 + crc4(a1 + a2) + [0]*6

def burst(rng, **fields):
    lsig = [1, 1, 0, 1, 0] + lsb(40, 12)
    lsig += [sum(lsig) & 1] + [0]*6
    coded = convolve(he_sig_a_bits(**fields))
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
    run = rp.profile.load("ieee80211ax/he_sig").rx()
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
    return [m for m in got if m.kind == "hesiga" and m.crc_ok]

def test_the_crc_is_the_headers():
    m = he_sig_a_bits()[:42]
    assert list(rp.link.load("header/ieee80211ax_hesiga").crc.field(np.array(m, bool))) == crc4(m)
    # The standard's example of HT-SIG's CRC-8 (802.11n 20.3.9.4.4: c7..c0 = 10101000), of which these 4 are the first
    example = [int(c) for c in "1111000100100110000000001110000000"]
    assert crc4(example) == [1, 0, 1, 0]
    assert list(rp.link.load("crc/crc4_ieee80211ax").encoder.field(np.array(example, bool))) == [1, 0, 1, 0]

@pytest.mark.parametrize("fields", [
    {}, {"bw": 3, "mcs": 11, "bss_color": 63, "gi_ltf": 3, "nsts": 7}, {"mcs": 0, "dcm": 1, "coding": 0, "stbc": 1, "txop": 0},
    {"fmt": 0, "ul_dl": 1, "bss_color": 1}])
def test_he_sig_a_fields(fields):
    rng = np.random.default_rng(3)
    got = he(receive(channel([burst(rng, **fields)], rng)))
    assert len(got) == 1
    want = {"fmt": 1, "mcs": 5, "bss_color": 17, "bw": 0, "gi_ltf": 2, "nsts": 1, "coding": 1, "stbc": 0, "txop": 127, "dcm": 0, "ul_dl": 0, **fields}
    f = got[0].fields
    assert f["format"] == want["fmt"] and all(f[k] == want[k] for k in ("mcs", "bss_color", "bw", "gi_ltf", "nsts", "coding", "stbc", "txop", "dcm", "ul_dl"))

@pytest.mark.parametrize("seed", range(4))
def test_noise_and_several_bursts(seed):
    rng = np.random.default_rng(seed)
    got = he(receive(channel([burst(rng, mcs=m, bss_color=m + 2) for m in (1, 6, 10)], rng, snr_db=24 + seed)))
    assert [m.fields["mcs"] for m in got] == [1, 6, 10]

@pytest.mark.parametrize("cut", [4096, 997])
def test_any_block_cut(cut):
    rng = np.random.default_rng(9)
    x = channel([burst(rng, mcs=3), burst(rng, mcs=8)], rng)
    got = he(receive(x, cuts=[cut]*(len(x)//cut + 1)))
    assert [m.fields["mcs"] for m in got] == [3, 8]
