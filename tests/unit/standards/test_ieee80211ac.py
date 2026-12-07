"""IEEE 802.11ac VHT headers (profile/ieee80211ac/vht_sig) against bursts built here: L-STF, L-LTF, L-SIG and the two VHT-SIG-A symbols
(24 bits each, BPSK then BPSK turned 90 degrees, K=7 rate 1/2, CRC-8 over 34 bits), through an echo channel with a carrier offset"""
import numpy as np
import pytest

import rpps as rp

LTF = [1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 0,
       1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1]
STF = {-24: 1, -20: -1, -16: 1, -12: -1, -8: -1, -4: 1, 4: -1, 8: -1, 12: 1, 16: 1, 20: 1, 24: 1}
L_DATA = [k for k in range(-26, 27) if k and abs(k) not in (7, 21)]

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

def crc8(bits):
    reg = 0xFF
    for b in bits:
        top = (reg >> 7) ^ int(b)
        reg = ((reg << 1) & 0xFF) ^ (0x07 if top else 0)
    return [((reg ^ 0xFF) >> i) & 1 for i in range(7, -1, -1)]

def convolve(bits):
    x = np.concatenate((np.zeros(6, np.uint8), np.asarray(bits, np.uint8)))
    taps = lambda g: [int(c) for c in f"{g:07b}"]
    a, b = (sum(t*x[6 - d:len(x) - d] for d, t in enumerate(taps(g))) % 2 for g in (0o133, 0o171))
    return np.stack((a, b), axis=1).reshape(-1)

def interleave48(bits):
    k = np.arange(48)
    i = 3*(k % 16) + k//16
    out = np.zeros(48, np.uint8)
    out[i] = bits
    return out

def symbol(carriers, length=80, prefix=16):
    grid = np.zeros(64, complex)
    for k, v in carriers.items():
        grid[k % 64] = v
    t = np.fft.ifft(grid)*64/np.sqrt(52)
    return t[(np.arange(length) - prefix) % 64]

def sig_symbol(bits, n, turn=1):
    cells = turn*(2.0*bits - 1)
    c = dict(zip(L_DATA, cells))
    c.update({k: POLARITY[n]*v for k, v in zip((-21, -7, 7, 21), (1, 1, 1, -1))})
    return symbol(c)

def vht_sig_a_bits(bw=2, stbc=0, group_id=63, nsts=0, aid=0x1A5, txop_ps=1, short_gi=0, ambiguous=0, coding=0, ldpc_extra=0, mcs=7,
                   beamformed=0):
    """Table 22-12 (QCA's vht_sig_a_info.h): VHT-SIG-A1 B0-23, then A2 B0-9, the CRC and six tail bits, each field least significant first"""
    a1 = lsb(bw, 2) + [1] + [stbc] + lsb(group_id, 6) + lsb(nsts, 3) + lsb(aid, 9) + [txop_ps, 1]
    a2 = [short_gi, ambiguous, coding, ldpc_extra] + lsb(mcs, 4) + [beamformed, 1]
    return a1 + a2 + crc8(a1 + a2) + [0]*6, a1 + a2

def burst(rng, **fields):
    lsig = [1, 1, 0, 1, 0] + lsb(40, 12)
    lsig += [sum(lsig) & 1] + [0]*6
    bits, _ = vht_sig_a_bits(**fields)
    coded = convolve(bits)
    stf = symbol({k: v*(1 + 1j)*np.sqrt(13/6) for k, v in STF.items()}, 160, 0)
    ltf = symbol({k: LTF[k + 26] for k in range(-26, 27) if k}, 160, 32)
    parts = [stf, ltf, sig_symbol(interleave48(convolve(lsig)), 0),
             sig_symbol(interleave48(coded[:48]), 1), sig_symbol(interleave48(coded[48:]), 2, 1j)]
    # what follows (the VHT training and data), here random cells
    for n in range(4):
        parts.append(sig_symbol(rng.integers(0, 2, 48), 3 + n))
    return np.concatenate(parts)

def channel(bursts, rng, snr_db=30, cfo=60e3/20e6, echoes=(1, 0, 0, 0.35j, 0, -0.15)):
    taps = np.array(echoes)/np.linalg.norm(echoes)
    gap = 1200
    parts = [np.convolve(np.concatenate((np.zeros(gap), b, np.zeros(gap//2))), taps)[:len(b) + gap + gap//2] for b in bursts]
    x = np.concatenate(parts + [np.zeros(gap)])
    x = x*np.exp(2j*np.pi*cfo*np.arange(len(x)) + 1j)
    sd = np.sqrt(np.mean(np.abs(bursts[0])**2)/10**(snr_db/10)/2)
    x = x + sd*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return x.astype(np.complex64)

def receive(x, cuts=None):
    run = rp.profile.load("ieee80211ac/vht_sig").rx()
    stream, at, got = None, 0, []
    for n in cuts if cuts is not None else [len(x)]:
        d = rp.Data(x[at:at + n], Fs=20e6, flush=at + n >= len(x), stream=stream)
        stream, at = d.stream, at + n
        run(d)
        got += run.take_messages()
        if at >= len(x):
            break
    return got

def vht(got):
    return [m for m in got if m.kind == "vhtsiga" and m.crc_ok]

def test_the_crc_is_the_headers():
    _, m = vht_sig_a_bits()
    assert list(rp.link.load("header/ieee80211ac_vhtsiga").crc.field(np.array(m, bool))) == crc8(m)

@pytest.mark.parametrize("fields", [
    {}, {"bw": 0, "mcs": 0, "nsts": 1, "aid": 5}, {"bw": 1, "mcs": 9, "short_gi": 1, "coding": 1, "ldpc_extra": 1, "stbc": 1},
    {"bw": 3, "mcs": 4, "group_id": 0, "beamformed": 1, "ambiguous": 1}])
def test_vht_sig_a_fields(fields):
    rng = np.random.default_rng(3)
    got = vht(receive(channel([burst(rng, **fields)], rng)))
    assert len(got) == 1
    f = got[0].fields
    want = {"bw": 2, "mcs": 7, "group_id": 63, "stbc": 0, "short_gi": 0, "coding": 0, "beamformed": 0, **fields}
    assert all(f[k] == want[k] for k in ("bw", "mcs", "group_id", "stbc", "short_gi", "coding", "beamformed"))
    assert f["nsts_aid"] & 7 == fields.get("nsts", 0) and f["nsts_aid"] >> 3 == fields.get("aid", 0x1A5)

def test_a_legacy_burst_is_not_a_vht_one():
    """Without the turned second symbol the CRC fails: the burst is not read as VHT"""
    rng = np.random.default_rng(5)
    b = burst(rng)
    bits, _ = vht_sig_a_bits()
    b[480:560] = sig_symbol(interleave48(convolve(bits)[48:]), 2, 1)
    assert vht(receive(channel([b], rng))) == []

@pytest.mark.parametrize("seed", range(4))
def test_noise_and_several_bursts(seed):
    rng = np.random.default_rng(seed)
    bursts = [burst(rng, mcs=m, bw=m % 4) for m in (1, 5, 8)]
    got = vht(receive(channel(bursts, rng, snr_db=24 + seed)))
    assert [m.fields["mcs"] for m in got] == [1, 5, 8]

@pytest.mark.parametrize("cut", [4096, 997])
def test_any_block_cut(cut):
    rng = np.random.default_rng(9)
    x = channel([burst(rng, mcs=3), burst(rng, mcs=6)], rng)
    got = vht(receive(x, cuts=[cut]*(len(x)//cut + 1)))
    assert [m.fields["mcs"] for m in got] == [3, 6]
