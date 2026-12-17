"""TETRA uplink bursts (profile/tetra/uplink: the control burst) against a mobile station written here from ETSI EN 300 392-2:
the block code, the rate 2/3 RCPC code, the (168, 13) interleaver, the extended-colour-code scrambler of 8.2.5, the burst's
tail bits and extended training sequence, pi/4-DQPSK at 18 ksym/s with a root raised cosine of 0.35.

Not checked against a real TETRA uplink: the text of the standard alone (the order of the colour code's fields, MCC first,
is read from clause 23)"""
import json
from pathlib import Path

import numpy as np
import pytest

import rpps as rp
from rpps.link.fields import Schema

SPS = 8
CONFIG = Path(__file__).parents[3]/"config"
DPHI = {(1, 1): -3, (0, 1): 3, (0, 0): 1, (1, 0): -1} # (b1, b2): multiples of pi/4

def crc16(bits):
    """x^16 + x^12 + x^5 + 1, all ones to start, the remainder inverted (EN 300 392-2 8.2.3.3)"""
    reg = 0xFFFF
    for b in bits:
        top = ((reg >> 15) & 1) ^ b
        reg = (reg << 1) & 0xFFFF
        if top:
            reg ^= 0x1021
    return [((reg ^ 0xFFFF) >> (15 - i)) & 1 for i in range(16)]

def rcpc(bits):
    """Rate 1/4 K=5 mother code (G1 23, G2 35, G3 27, G4 33 octal reversed to D^0 first), the first, second and fifth of every
    eight kept, four zero tail bits after the input (8.2.3.1)"""
    gens = ([1, 1, 0, 0, 1], [1, 0, 1, 1, 1], [1, 1, 1, 0, 1], [1, 1, 0, 1, 1])
    reg, mother = [0]*5, []
    for b in list(bits) + [0]*4:
        reg = [b] + reg[:4]
        mother += [sum(g[j]*reg[j] for j in range(5)) & 1 for g in gens]
    return [mother[i] for i in range(len(mother)) if i % 8 in (0, 1, 4)]

def rrc(sps, alpha=0.35, span=10):
    """Root raised cosine taps of unit energy"""
    t = np.arange(-span*sps, span*sps + 1)/sps
    h = np.zeros_like(t)
    for i, x in enumerate(t):
        if abs(x) < 1e-9:
            h[i] = 1 - alpha + 4*alpha/np.pi
        elif abs(abs(4*alpha*x) - 1) < 1e-9:
            h[i] = alpha/np.sqrt(2)*((1 + 2/np.pi)*np.sin(np.pi/(4*alpha)) + (1 - 2/np.pi)*np.cos(np.pi/(4*alpha)))
        else:
            h[i] = (np.sin(np.pi*x*(1 - alpha)) + 4*alpha*x*np.cos(np.pi*x*(1 + alpha)))/(np.pi*x*(1 - (4*alpha*x)**2))
    return h/np.sqrt(np.sum(h**2))
X = [int(c) for c in "100111010000111010011101000011"]
TAIL = [1, 1, 0, 0]

def ecc(mcc, mnc, cc):
    return [int(c) for c in format((mcc << 20) | (mnc << 6) | cc, "030b")]

def scramble(bits, e):
    """p(k) = sum c_i p(k-i), p(-31) = p(-30) = 1, p(-29..0) = e(30..1) (8.2.5.2)"""
    taps = (1, 2, 4, 5, 7, 8, 10, 11, 12, 16, 22, 23, 26, 32)
    p = {-31: 1, -30: 1}
    for k in range(-29, 1):
        p[k] = e[-k]
    out = []
    for k in range(1, len(bits) + 1):
        p[k] = sum(p[k - i] for i in taps) & 1
        out.append(bits[k - 1] ^ p[k])
    return out

def interleave(b3, a):
    K = len(b3)
    b4 = [0]*K
    for i in range(1, K + 1):
        b4[(a*i) % K] = b3[i - 1]
    return b4

def sch_hu(info, e):
    b1 = list(info)
    return scramble(interleave(rcpc(b1 + crc16(b1)), 13), e) # (rcpc ends the code on its four zero tail bits)

def symbols(bits):
    phase, sym = 0, []
    for i in range(0, len(bits), 2):
        phase += DPHI[(bits[i], bits[i + 1])]
        sym.append(np.exp(1j*np.pi/4*phase))
    return np.array(sym)

def control_burst(info, e):
    """Table 9.3: tail, 84 bits, extended training sequence, 84 bits, tail: 103 symbols"""
    cb = sch_hu(info, e)
    assert len(cb) == 168
    return symbols(TAIL + cb[:84] + X + cb[84:] + TAIL)

def wave(sym, rng, lead=30, noise=0.02):
    up = np.zeros(len(sym)*SPS, complex)
    up[::SPS] = sym
    x = np.convolve(up, rrc(SPS), "same")
    x = np.concatenate((np.zeros(lead*SPS, complex), x, np.zeros(lead*SPS, complex)))
    return (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, name="tetra/uplink", block=1 << 20, **params):
    rx, st, msgs = rp.profile.load(name, **params).rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=18000.0*SPS, sps=SPS, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

N1 = [int(c) for c in "1101000011101001110100"]
P1 = [int(c) for c in "0111101001000011011110"]

def block(info, e, n, a):
    return scramble(interleave(rcpc(list(info) + crc16(info)), a), e)

def normal_burst(train, b1, b2):
    """Table 9.5: tail, block 1, training sequence, block 2, tail: 231 symbols"""
    assert len(b1) == len(b2) == 216
    return symbols(TAIL + list(b1) + train + list(b2) + TAIL)

def full_slot(info, e):
    """SCH/F: one 432-bit block over both halves (8.3.1.4.5)"""
    b = block(info, e, 432, 103)
    assert len(b) == 432
    return normal_burst(N1, b[:216], b[216:])

def two_halves(info1, info2, e):
    """SCH/HD (or STCH) in each half: 216 bits each, (216, 101)"""
    return normal_burst(P1, block(info1, e, 216, 101), block(info2, e, 216, 101))

def air(bursts, rng, gap=40, noise=0.02):
    """the bursts one after another with `gap` quiet symbols between and a longer one first (the burst finder takes its
    noise floor from the quiet)"""
    parts = [np.zeros(150*SPS, complex)]
    for s in bursts:
        up = np.zeros(len(s)*SPS, complex)
        up[::SPS] = s
        parts += [np.convolve(up, rrc(SPS), "same"), np.zeros(gap*SPS, complex)]
    x = np.concatenate(parts)
    return (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def schema(header, bits):
    fields = [dict(f, value=bits) if f["name"] == "block" else f
              for f in json.loads((CONFIG/"header"/"link"/f"{header}.json").read_text())["fields"]]
    return Schema(fields, name=header)

HEADERS = {92: "tetra_mac_ul_subslot", 268: "tetra_mac_ul", 124: "tetra_mac_ul"}

def payload(m, n, header=None):
    """the block's n information bits again: the MAC header's fields written back, then the payload"""
    head = list(map(int, schema(header or HEADERS[n], n).build(m.fields)))
    return head + np.unpackbits(np.frombuffer(bytes(m.payload), np.uint8)).tolist()[:n - len(head)]

def split(info, header):
    """(header fields, payload bits) of a block's information bits"""
    fields, used = schema(header, len(info)).parse(np.asarray(info, bool))
    return fields, np.array(info[used:], bool)

def test_the_checks_are_the_specs():
    assert len(X) == 30 and len(N1) == len(P1) == 22
    assert len(control_burst([0]*92, ecc(0, 0, 0))) == 103
    assert len(full_slot([0]*268, ecc(0, 0, 0))) == len(two_halves([0]*124, [0]*124, ecc(0, 0, 0))) == 231

@pytest.mark.parametrize("block", [1 << 20, 4001])
def test_control_bursts_with_gaps(block):
    rng = np.random.default_rng(1)
    e = ecc(262, 1234, 7)
    infos = [list(rng.integers(0, 2, 92)) for _ in range(4)]
    got = receive(air([control_burst(i, e) for i in infos], rng), block=block, mcc=262, mnc=1234, cc=7)
    assert [m.crc_ok for m in got] == [True]*4
    assert [payload(m, 92) for m in got] == infos

def test_noise_and_a_carrier_offset():
    rng = np.random.default_rng(3)
    e = ecc(901, 16383, 63)
    infos = [list(rng.integers(0, 2, 92)) for _ in range(3)]
    x = air([control_burst(i, e) for i in infos], rng, noise=0.1)
    x = (x*np.exp(2j*np.pi*250*np.arange(len(x))/(18000.0*SPS))).astype(np.complex64)
    got = receive(x, mcc=901, mnc=16383, cc=63)
    assert [m.crc_ok for m in got] == [True]*3 and [payload(m, 92) for m in got] == infos

def test_another_colour_code_does_not_read():
    rng = np.random.default_rng(4)
    x = air([control_burst(list(rng.integers(0, 2, 92)), ecc(262, 1234, 7))], rng)
    assert not any(m.crc_ok for m in receive(x, mcc=262, mnc=1234, cc=8))

def test_noise_alone_gives_no_packet():
    rng = np.random.default_rng(5)
    z = (0.3*(rng.standard_normal(200000) + 1j*rng.standard_normal(200000))).astype(np.complex64)
    for name in ("tetra/uplink", "tetra/uplink_f", "tetra/uplink_hd"):
        assert not any(m.crc_ok for m in receive(z, name))

def test_a_full_slot_block():
    rng = np.random.default_rng(2)
    e = ecc(1, 2, 3)
    infos = [list(rng.integers(0, 2, 268)) for _ in range(3)]
    got = receive(air([full_slot(i, e) for i in infos], rng), "tetra/uplink_f", mcc=1, mnc=2, cc=3)
    assert [m.crc_ok for m in got] == [True]*3 and [payload(m, 268) for m in got] == infos

def test_two_half_slot_blocks():
    rng = np.random.default_rng(6)
    e = ecc(262, 1, 5)
    pairs = [(list(rng.integers(0, 2, 124)), list(rng.integers(0, 2, 124))) for _ in range(3)]
    got = receive(air([two_halves(a, b, e) for a, b in pairs], rng), "tetra/uplink_hd", mcc=262, mnc=1, cc=5)
    assert [m.crc_ok for m in got] == [True]*6
    assert [m.kind for m in got].count("mac_1") == 3
    assert sorted((payload(m, 124) for m in got), key=str) == sorted([a for a, b in pairs] + [b for a, b in pairs], key=str)

@pytest.mark.parametrize("name,branches", [("tetra/uplink", {"sch_hu": 90}), ("tetra/uplink_f", {"sch_f": 266})])
def test_transmit_is_the_mobiles_burst(name, branches):
    """the profile's transmitter against the one written here: the same waveform"""
    rng = np.random.default_rng(7)
    n = 92 if name == "tetra/uplink" else 268
    info = list(rng.integers(0, 2, n))
    p = rp.profile.load(name, mcc=262, mnc=1234, cc=7)
    tx = p.tx()
    key = next(iter(branches))
    said, body = split(info, HEADERS[n])
    y = tx([{key: body}], fields={"mac": said}, rate=18000)
    y2 = tx.flush()
    x = np.concatenate([np.asarray(d.data) for d in (y, y2) if d is not None])
    ref = wave((control_burst if n == 92 else full_slot)(info, ecc(262, 1234, 7)), rng, lead=0, noise=0)
    c = np.abs(np.correlate(x, ref, "full")).max()
    assert c/np.sqrt((np.abs(x)**2).sum()*(np.abs(ref)**2).sum()) > 0.99
    got = receive(np.concatenate((np.zeros(300, complex), x, np.zeros(300, complex))).astype(np.complex64), name, mcc=262, mnc=1234, cc=7)
    assert [m.crc_ok for m in got] == [True] and payload(got[0], n) == info

def test_listed():
    assert {"uplink", "uplink_f", "uplink_hd"} <= set(rp.profile.ls()["tetra"])
