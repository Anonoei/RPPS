"""NB-IoT downlink (nbiot/downlink) against a transmitter written here from 3GPP TS 36.211 V13.13.0 10.2 and 36.212 6.4.1:
NPSS, NSSS with its shift of the frame, narrowband reference signals, and the MIB through CRC, tail-biting code, rate
matcher, scrambler and, or without, the per-frame symbol rotation"""
from functools import lru_cache

import numpy as np
import pytest

import rpps as rp

FS, N, CPS = 1.92e6, 128, [10] + [9]*6
K = np.arange(-6, 6)

@lru_cache(maxsize=None)
def gold(c_init, n):
    x1, x2 = np.zeros(1631 + n, int), np.zeros(1631 + n, int)
    x1[0] = 1
    x2[:31] = [c_init >> i & 1 for i in range(31)]
    for i in range(1600 + n):
        x1[i + 31] = x1[i + 3] ^ x1[i]
        x2[i + 31] = x2[i + 3] ^ x2[i + 2] ^ x2[i + 1] ^ x2[i]
    return x1[1600:1600 + n] ^ x2[1600:1600 + n]

def qpsk(bits):
    return ((1 - 2*bits[0::2]) + 1j*(1 - 2*bits[1::2]))/np.sqrt(2)

def coded(mib):
    """34 bits -> the 1600 rate-matched bits of a 640 ms period, one antenna port"""
    c = 0
    for b in mib:
        top = (c >> 15) ^ int(b)
        c = (c << 1) & 0xFFFF
        if top:
            c ^= 0x1021
    u = np.concatenate((mib, [c >> (15 - i) & 1 for i in range(16)]))
    streams = [sum(np.roll(u, i)*(g >> (6 - i) & 1) for i in range(7)) % 2 for g in (0o133, 0o171, 0o165)]
    order = [1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31, 0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30]
    w = []
    for s in streams:
        rows = -(-len(s)//32)
        m = np.concatenate((np.full(32*rows - len(s), -1), s)).reshape(rows, 32)[:, order].T.reshape(-1)
        w.extend(m[m >= 0])
    return np.resize(np.array(w), 1600)

def nsss(cell, frame):
    n = np.arange(132)
    row = [0, 31, 63, 127][cell//126]
    b = np.array([(-1)**bin(row & (i % 128)).count("1") for i in n])
    theta = 33/132*((frame//2) % 4)
    return b*np.exp(-2j*np.pi*theta*n)*np.exp(-1j*np.pi*(cell % 126 + 3)*(n % 131)*(n % 131 + 1)/131)

def subframe(cell, sfn, sf, period, rotated):
    g = np.zeros((14, 12), complex)
    if sf == 5:
        n = np.arange(11)
        for i, s in enumerate([1, 1, 1, 1, -1, -1, 1, 1, 1, -1, 1]):
            g[3 + i, :11] = s*np.exp(-1j*np.pi*5*n*(n + 1)/11)
    elif sf == 9 and sfn % 2 == 0:
        g[3:] = nsss(cell, sfn).reshape(11, 12)
    else:
        for slot in (0, 1):
            for l, v in ((5, 0), (6, 3)):
                at = np.arange((v + cell) % 6, 12, 6)
                ci = 1024*(7*(2*sf + slot + 1) + l + 1)*(2*cell + 1) + 2*cell + 1
                g[7*slot + l, at] = qpsk(gold(ci, 440)[2*109:2*111])
        if sf == 0:
            f, k = sfn % 64, (sfn % 64)//8
            y = qpsk(period[200*k:200*k + 200] ^ gold(cell, 1600)[200*k:200*k + 200])
            if rotated:
                c = gold((cell + 1)*(sfn % 8 + 1)**3*512 + cell, 200)
                y = y*np.where(c[0::2], 1j, 1)*(1 - 2*c[1::2])
            i = 0
            for l in range(3, 14):
                for kk in range(12):
                    if l in (4, 5, 6, 7, 8, 11, 12, 13) and kk % 3 == cell % 3:
                        continue
                    g[l, kk] = y[i]
                    i += 1
            assert i == 100
    out = []
    for l in range(14):
        t = np.arange(-CPS[l % 7], N)
        out.append((g[l][:, None]*np.exp(2j*np.pi*(K[:, None] + .5)*t/N)).sum(0))
    return np.concatenate(out)

def mib_bits(sfn):
    bits = lambda v, w: [v >> (w - 1 - i) & 1 for i in range(w)]
    return np.array(bits(sfn >> 6, 4) + bits(2, 2) + bits(7, 4) + bits(19, 5) + [0] + bits(2, 2) + bits(13, 5) + [0]*11)

def transmit(cell, sfn0, frames, rotated, offset, noise, lead):
    out = [np.zeros(lead, complex)]
    for sfn in range(sfn0, sfn0 + frames):
        period = coded(mib_bits(sfn))
        out += [subframe(cell, sfn, sf, period, rotated) for sf in range(10)]
    x = np.concatenate(out + [np.zeros(3000, complex)])/N
    rng = np.random.default_rng(cell)
    x = x*np.exp(2j*np.pi*offset*np.arange(len(x))/FS)
    return (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, block):
    rx, st, msgs = rp.profile.load("nbiot/downlink").rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=FS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

@pytest.mark.parametrize("shift", range(4))
def test_the_secondary_is_the_standards(shift):
    m = rp.symbol.load_map("nbiot/sync", cell=391)
    got = np.concatenate([m.symbol((20*shift + 9)*14 + l).values for l in range(3, 14)])
    assert np.allclose(got, nsss(391, 2*shift))

@pytest.mark.parametrize("frame", [0, 5])
def test_the_rotation_is_the_standards(frame):
    c = gold((391 + 1)*(frame + 1)**3*512 + 391, 200)
    want = np.where(c[0::2], 1j, 1)*(1 - 2*c[1::2])
    assert np.allclose(rp.sequence.load("nbiot_npbch_rotation", pci=391, frame=frame).symbols, want)

def test_the_search_names_the_cell_and_where_the_eight_frames_start():
    x = transmit(391, 0, 40, True, 2300.0, 0.004, lead=5 * 1920 + 411)
    found = rp.sync.beacons(x, FS, "nbiot", offset=7500, span=12000, resolution=500, acquire=0.25, max_cells=1)
    assert found[0]["ident"] == 391 and abs(found[0]["offset"] - 9800) < 100
    assert abs((found[0]["start"] - (5*1920 + 411)) % (80*1920)) <= 2

@pytest.mark.parametrize("rotated, block", [(True, 1 << 30), (True, 150001), (False, 1 << 30)])
def test_the_master_information_block(rotated, block):
    x = transmit(131, 704 - 8, 48, rotated, -3100.0, 0.004, lead=1234)
    good = [m for m in receive(x, block) if m.kind == "mib" and m.crc_ok]
    assert len(good) >= 40
    for m in good:
        p = m.fields
        assert m.fields["pci"] == 131 and m.fields["rotated"] == int(rotated)
        assert (p["hyper_sfn_lsb"], p["sib1_scheduling"], p["value_tag"], p["operation_info"]) == (2, 7, 19, 13)
        assert p["operation_mode.name"] == "guard band" and p["sfn_msb"] in (10, 11)
    assert {m.fields["sfn_msb"] for m in good} == {10, 11}

@pytest.mark.parametrize("rotated", [True, False])
def test_the_transmitter_sends_the_standards_samples(rotated):
    """Every subframe against the transmitter above, across a change of the MIB (frame 704)"""
    tx = rp.profile.load("nbiot/downlink", pci=131, sfn0=696, rotate=int(rotated), hyper_sfn_lsb=2, sib1_scheduling=7,
                         value_tag=19, operation_info=13).tx()
    first = tx(frames=480, rate=1792e3)
    x = np.concatenate((np.asarray(first.data), np.asarray(tx(flush=True).data)))
    assert first.meta.Fs == FS
    want = transmit(131, 696, 48, rotated, 0.0, 0.0, 0)[:48*19200]*np.sqrt(N)
    assert len(x) == len(want)
    assert np.abs(x - want).max() < 1e-4*np.abs(want).max()
