"""UAT 978 MHz from its definitions (profile/uat/adsb, uat/uplink), against a transmitter written here from dump978
(the synchronization words, the Reed-Solomon codes, the uplink interleaver)"""
import numpy as np
import pytest

from support.radio_tx import field, octets, fsk, receive

EXP = [1]
for _ in range(254):
    v = EXP[-1] << 1
    EXP.append(v ^ 0x187 if v & 0x100 else v)
LOG = {v: i for i, v in enumerate(EXP)}

def mul(a, b):
    return EXP[(LOG[a] + LOG[b]) % 255] if a and b else 0

def rs(data, roots):
    """Systematic Reed-Solomon over GF(256), polynomial 0x187, roots alpha^120 up"""
    g = [1]
    for j in range(roots):
        r = EXP[(120 + j) % 255]
        g = [a ^ mul(b, r) for a, b in zip(g + [0], [0] + g)]
    rem = [0]*roots
    for d in data:
        f = d ^ rem[0]
        rem = [a ^ mul(f, c) for a, c in zip(rem[1:] + [0], g[1:])]
    return bytes(data) + bytes(rem)

def burst(word, coded, seed, esn0):
    bits = np.concatenate(([1, 0]*4, field(word, 36), octets(coded), [0, 0, 0, 0]))
    t = np.arange(-8, 9)/4
    g = np.exp(-2*(np.pi*0.5*t)**2/np.log(2))
    return fsk(2.0*bits - 1, 4, 1041667, 312500.0, np.convolve(g/g.sum(), np.ones(4)), esn0, seed)

def air(bursts, seed, esn0):
    """Each burst alone, 1.5 ms of the same noise before and after"""
    rng = np.random.default_rng(1000 + seed)
    sigma = 1e-3 if esn0 is None else np.sqrt(4/10**(esn0/10)/2)
    gap = lambda: (sigma*(rng.standard_normal(6000) + 1j*rng.standard_normal(6000))).astype(np.complex64)
    parts = [gap()]
    for k, (word, coded) in enumerate(bursts):
        parts += [burst(word, coded, seed + k, esn0), gap()]
    return np.concatenate(parts)

def signal_adsb(seed, esn0=None):
    rng = np.random.default_rng(seed)
    msgs = []
    for k in range(6):
        long = k % 2
        m = bytes([(int(rng.integers(1, 32)) << 3 if long else 0) | 1]) + bytes(rng.integers(0, 256, 33 if long else 17, dtype=np.uint8))
        msgs.append(m)
    return air([(0xEACDDA4E2, rs(m, 14 if len(m) == 34 else 12)) for m in msgs], seed, esn0), msgs

def check_adsb(got, msgs):
    ok = [m for m in got if m.crc_ok is not False]
    out = [bytes([m.fields["mdb_type"] << 3 | m.fields["address_qualifier"]]) + m.fields["address"].to_bytes(3, "big")
           + bytes(m.fields["data"]) for m in ok]
    assert out == msgs and [m.kind for m in ok] == ["long" if len(m) == 34 else "basic" for m in msgs]

def signal_uplink(seed, esn0=None):
    rng = np.random.default_rng(seed)
    data = [bytes(rng.integers(0, 256, 432, dtype=np.uint8)) for _ in range(2)]
    frames = []
    for d in data:
        blocks = [rs(d[72*b:72*b + 72], 20) for b in range(6)]
        sent = bytes(blocks[b][i] for i in range(92) for b in range(6))
        frames.append((0x153225B1D, sent))
    return air(frames, seed, esn0), data

def check_uplink(got, data):
    assert [bytes(m.fields["data"]) for m in got if m.crc_ok is not False] == data

@pytest.mark.parametrize("block", [None, 4096, 1777])
def test_uat_adsb(block):
    x, msgs = signal_adsb(1)
    check_adsb(receive("uat/adsb", x, 1041667, 4, block), msgs)

@pytest.mark.parametrize("block", [None, 4096])
def test_uat_uplink(block):
    x, data = signal_uplink(1)
    check_uplink(receive("uat/uplink", x, 1041667, 4, block), data)

@pytest.mark.parametrize("seed", range(6))
def test_uat_noise(seed):
    x, msgs = signal_adsb(seed, esn0=16)
    check_adsb(receive("uat/adsb", x, 1041667, 4, 3000), msgs)
    x, data = signal_uplink(seed, esn0=16)
    check_uplink(receive("uat/uplink", x, 1041667, 4, 3000), data)
