"""TETRA downlink normal continuous bursts (profile/tetra/downlink_f, downlink_hd) against a base station written from ETSI
EN 300 392-2: Table 9.7's layout, the Reed-Muller (30,14) code of 8.2.3.2 and the block codes of the uplink's tests"""
import numpy as np
import pytest

from unit.standards.test_tetra_uplink import N1, P1, SPS, block, ecc, receive, scramble, symbols, wave

RM = """1001101101100000 0010110111100000 1111110000100000 1110000000111100 1001100000111010 0101010000110110 0010110000101110
1111111111011111 1000001100111001 0100001010110101 0010000110101101 0001001001110011 0000100101101011 0000010011100111""".split()

def aach(info, e):
    par = [sum(info[r]*int(RM[r][c]) for r in range(14)) & 1 for c in range(16)]
    return scramble(list(info) + par, e)

def burst(train, b1, bb, b2, rng):
    rest = lambda n: list(map(int, rng.integers(0, 2, n))) # (training sequence 3 and the phase adjustment bits: not read)
    bits = rest(14) + list(b1) + bb[:14] + train + bb[14:] + list(b2) + rest(12)
    assert len(bits) == 510
    return bits

E = ecc(234, 14, 9)
CODE = {"mcc": 234, "mnc": 14, "cc": 9}

def test_the_reed_muller_code_has_its_distance():
    gen = np.hstack((np.eye(14, dtype=int), np.array([[int(c) for c in r] for r in RM])))
    msgs = (np.arange(1, 1 << 14)[:, None] >> np.arange(14)) & 1
    assert ((msgs @ gen) & 1).sum(axis=1).min() == 8

@pytest.mark.parametrize("seed", range(2))
def test_full_slots(seed):
    rng = np.random.default_rng(seed)
    bits, infos, access = [], [], []
    for _ in range(12):
        info, a = list(map(int, rng.integers(0, 2, 268))), list(map(int, rng.integers(0, 2, 14)))
        b = block(info, E, 432, 103)
        bits += burst(N1, b[:216], aach(a, E), b[216:], rng)
        infos.append(info)
        access.append(a)
    msgs = receive(wave(symbols(bits), rng), "tetra/downlink_f", **CODE)
    mac = [m for m in msgs if m.kind == "mac" and m.crc_ok]
    got = [m for m in msgs if m.kind == "aach"]
    want = [(a[0]*2 + a[1], int("".join(map(str, a[2:8])), 2), int("".join(map(str, a[8:])), 2)) for a in access]
    read = [(m.fields["header"], m.fields["field1"], m.fields["field2"]) for m in got]
    assert len(mac) >= 10 and sum(r in want for r in read) >= 10 # (the access assignment has no check: a burst at an edge may misread)

def test_half_slots():
    rng = np.random.default_rng(7)
    bits = []
    for _ in range(12):
        i1, i2 = (list(map(int, rng.integers(0, 2, 124))) for _ in range(2))
        bits += burst(P1, block(i1, E, 216, 101), aach(list(map(int, rng.integers(0, 2, 14))), E), block(i2, E, 216, 101), rng)
    msgs = receive(wave(symbols(bits), rng), "tetra/downlink_hd", **CODE)
    for kind in ("mac_1", "mac_2"):
        assert len([m for m in msgs if m.kind == kind and m.crc_ok]) >= 10

def test_the_wrong_colour_code_does_not_check():
    rng = np.random.default_rng(8)
    bits = []
    for _ in range(8):
        b = block(list(map(int, rng.integers(0, 2, 268))), E, 432, 103)
        bits += burst(N1, b[:216], aach([0]*14, E), b[216:], rng)
    msgs = receive(wave(symbols(bits), rng), "tetra/downlink_f", mcc=234, mnc=14, cc=10)
    assert not [m for m in msgs if m.kind == "mac" and m.crc_ok]

# ---- the transmitters

Q = [1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1] # training sequence 3, q1..q22 (9.4.4.3.2)
STEP = {(0, 0): 1, (0, 1): 3, (1, 1): -3, (1, 0): -1} # a dibit's phase change in quarters of pi (clause 5)

def continuous(train, b1, bb, b2):
    """Table 9.7's 510 bits, the phase adjustment bits by 9.4.4.3.6"""
    bits = Q[10:] + [0, 0] + list(b1) + bb[:14] + train + bb[14:] + list(b2) + [0, 0] + Q[:10]
    def adjust(n1, n2):
        need = -sum(STEP[bits[2*n - 2], bits[2*n - 1]] for n in range(n1, n2 + 1)) % 8
        return list(next(d for d, v in STEP.items() if v % 8 == need))
    bits[12:14] = adjust(8, 122)
    bits[498:500] = adjust(123, 249)
    return bits

def dibits(x):
    """What a transmission's symbols say, read at whichever sample reads them best"""
    t = np.arange(-8*SPS, 8*SPS + 1)/SPS
    a = 0.35
    with np.errstate(all="ignore"):
        h = (np.sin(np.pi*t*(1 - a)) + 4*a*t*np.cos(np.pi*t*(1 + a)))/(np.pi*t*(1 - (4*a*t)**2))
    h[t == 0] = 1 - a + 4*a/np.pi
    h[~np.isfinite(h)] = 0
    y = np.convolve(x, h)
    out = []
    for k in range(SPS):
        z = y[k::SPS]
        d = np.angle(z[1:]*np.conj(z[:-1]))
        out.append("".join(("0" if v > 0 else "1") + ("1" if abs(v) > np.pi/2 else "0") for v in d))
    return out

@pytest.mark.parametrize("name, train", [("f", N1), ("hd", P1)])
def test_the_transmitters_send_table_9_7(name, train):
    import rpps as rp
    rng = np.random.default_rng(11)
    r = lambda n: rng.integers(0, 2, n).astype(np.uint8)
    frames, fields, want = [], [], []
    for _ in range(6):
        a = list(map(int, r(14)))
        said = {"aach": {"header": a[0]*2 + a[1], "field1": int("".join(map(str, a[2:8])), 2),
                         "field2": int("".join(map(str, a[8:])), 2)}}
        if name == "f":
            info = list(map(int, r(268)))
            coded = block(info, E, 432, 103)
            b1, b2 = coded[:216], coded[216:]
            frames.append({"aach": np.zeros(0, bool), "sch_f": np.array(info[2:], bool)})
            said["mac"] = {"pdu_type": info[0]*2 + info[1]}
        else:
            i1, i2 = list(map(int, r(124))), list(map(int, r(124)))
            b1, b2 = block(i1, E, 216, 101), block(i2, E, 216, 101)
            frames.append({"aach": np.zeros(0, bool), "sch_hd1": np.array(i1[2:], bool), "sch_hd2": np.array(i2[2:], bool)})
            said["mac_1"] = {"pdu_type": i1[0]*2 + i1[1]}
            said["mac_2"] = {"pdu_type": i2[0]*2 + i2[1]}
        fields.append(said)
        want.append("".join(map(str, continuous(train, b1, aach(a, E), b2))))
    tx = rp.profile.load(f"tetra/downlink_{name}", **CODE).tx()
    outs = [tx(frames, fields=fields, rate=18000), tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in outs if o is not None])
    stream = "".join(want)[2:] # (the first symbol's change is from whatever came before)
    assert any(stream in got for got in dibits(x))

def test_the_uplink_transmitter_sends_table_9_3():
    """The control burst: tail bits, half the coded SCH/HU block, the extended training sequence, the other half, tail bits"""
    import rpps as rp
    info = list(map(int, np.random.default_rng(12).integers(0, 2, 92)))
    coded = block(info, E, 168, 13)
    x30 = [int(c) for c in format(0x2743a743, "032b")[2:]]
    want = [1, 1, 0, 0] + list(coded[:84]) + x30 + list(coded[84:]) + [1, 1, 0, 0]
    tx = rp.profile.load("tetra/uplink", **CODE).tx()
    outs = [tx([{"sch_hu": np.array(info[2:], bool)}], fields=[{"mac": {"pdu_type": info[0]*2 + info[1]}}], rate=18000), tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in outs if o is not None])
    assert any("".join(map(str, want))[2:] in got for got in dibits(x))
