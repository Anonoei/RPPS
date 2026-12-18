"""TETRA downlink normal continuous bursts (profile/tetra/downlink_f, downlink_hd) against a base station written from ETSI
EN 300 392-2: Table 9.7's layout, the Reed-Muller (30,14) code of 8.2.3.2 and the block codes of the uplink's tests"""
import numpy as np
import pytest

from unit.standards.test_tetra_uplink import N1, P1, SPS, block, ecc, payload, receive, scramble, split, symbols, wave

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
            said["mac"], body = split(info, "tetra_mac_dl")
            frames.append({"aach": np.zeros(0, bool), "sch_f": body})
        else:
            i1, i2 = list(map(int, r(124))), list(map(int, r(124)))
            b1, b2 = block(i1, E, 216, 101), block(i2, E, 216, 101)
            said["mac_1"], body1 = split(i1, "tetra_mac_dl")
            said["mac_2"], body2 = split(i2, "tetra_mac_dl")
            frames.append({"aach": np.zeros(0, bool), "sch_hd1": body1, "sch_hd2": body2})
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
    said, body = split(info, "tetra_mac_ul_subslot")
    tx = rp.profile.load("tetra/uplink", **CODE).tx()
    outs = [tx([{"sch_hu": body}], fields=[{"mac": said}], rate=18000), tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in outs if o is not None])
    assert any("".join(map(str, want))[2:] in got for got in dibits(x))

# ---- the whole carrier: the three bursts of a continuous transmission

Y = [int(c) for c in "11000001100111001110100111000001100111"] # synchronization training sequence, y1..y38 (9.4.4.3.4)
FREQ = [1]*8 + [0]*64 + [1]*8 # frequency correction, f1..f80 (9.4.4.3.1)

def synchronization(sb, bb, b2):
    """Table 9.9's 510 bits, the phase adjustment bits by 9.4.4.3.6 (hc over symbols 8 to 108, hd over 109 to 249)"""
    bits = Q[10:] + [0, 0] + FREQ + list(sb) + Y + list(bb) + list(b2) + [0, 0] + Q[:10]
    assert len(bits) == 510
    def adjust(n1, n2):
        need = -sum(STEP[bits[2*n - 2], bits[2*n - 1]] for n in range(n1, n2 + 1)) % 8
        return list(next(d for d, v in STEP.items() if v % 8 == need))
    bits[12:14] = adjust(8, 108)
    bits[498:500] = adjust(109, 249)
    return bits

def carrier(slots=18, seed=21):
    """(the transmitter's frames and fields, the bits a base station written here sends, what is in them): slots of the
    three bursts in turn"""
    r = np.random.default_rng(seed)
    z = np.zeros(0, bool)
    frames, fields, want, said = [], [], [], []
    for k in range(slots):
        a = [0, 0] + [int(c) for c in format(k, "06b")] + [0, 0, 0, 1, 0, 1]
        access = {"header": 0, "field1": k, "field2": 5}
        kind = ("n1", "n2", "sync")[k % 3]
        if kind == "n1":
            info = list(map(int, r.integers(0, 2, 268)))
            info[:2] = [1, 1]
            head, body = split(info, "tetra_mac_dl")
            coded = block(info, E, 432, 103)
            frames.append({"aach": z, "sch_f": body})
            fields.append({"fs": {"word": kind}, "aach": access, "mac": head})
            want.append(continuous(N1, coded[:216], aach(a, E), coded[216:]))
            said.append([("mac", info)])
        elif kind == "n2":
            i1, i2 = (list(map(int, r.integers(0, 2, 124))) for _ in range(2))
            i1[:2] = i2[:2] = [1, 1]
            (h1, b1), (h2, b2) = split(i1, "tetra_mac_dl"), split(i2, "tetra_mac_dl")
            frames.append({"aach": z, "sch_hd1": b1, "sch_hd2": b2})
            fields.append({"fs": {"word": kind}, "aach": access, "mac_1": h1, "mac_2": h2})
            want.append(continuous(P1, block(i1, E, 216, 101), aach(a, E), block(i2, E, 216, 101)))
            said.append([("mac_1", i1), ("mac_2", i2)])
        else:
            i2 = list(map(int, r.integers(0, 2, 124)))
            i2[:2] = [1, 1]
            h2, b2 = split(i2, "tetra_mac_dl")
            sync = {"system_code": 1, "colour_code": 9, "timeslot": k % 4, "frame_number": 18, "multiframe": k, "tm_sdu": 77}
            f = lambda v, n: [int(c) for c in format(v, f"0{n}b")]
            pdu = f(1, 4) + f(9, 6) + f(k % 4, 2) + f(18, 5) + f(k, 6) + f(0, 2) + f(0, 3) + [0, 0, 0] + f(77, 29)
            frames.append({"aach_sync": z, "bsch": z, "sch_hd_sync": b2})
            fields.append({"fs": {"word": kind}, "aach_sync": access, "bsch": sync, "mac_sync": h2})
            want.append(synchronization(block(pdu, ecc(0, 0, 0), 120, 11), aach(a, E), block(i2, E, 216, 101)))
            said.append([("bsch", k), ("mac_sync", i2)])
    return frames, fields, want, said

def test_the_carrier_sends_all_three_bursts():
    import rpps as rp
    frames, fields, want, _ = carrier()
    tx = rp.profile.load("tetra/downlink", **CODE).tx()
    outs = [tx(frames, fields=fields, rate=18000), tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in outs if o is not None])
    stream = "".join("".join(map(str, b)) for b in want)[2:]
    assert any(stream in got for got in dibits(x))

def test_the_carrier_is_received_whole():
    _, _, want, said = carrier()
    rng = np.random.default_rng(3)
    msgs = receive(wave(symbols([b for slot in want for b in slot]), rng), "tetra/downlink", **CODE)
    got = {}
    for m in msgs:
        if m.crc_ok:
            got.setdefault(m.kind, []).append(m)
    sizes = {"mac": 268, "mac_1": 124, "mac_2": 124, "mac_sync": 124}
    read = {kind: [payload(m, sizes[kind], "tetra_mac_dl") for m in got[kind]] for kind in sizes}
    syncs = [m.fields["multiframe"] for m in got["bsch"]]
    every = [item for slot in said[6:-1] for item in slot] # (the timing may start a few slots in)
    for kind, value in every:
        assert value in (syncs if kind == "bsch" else read[kind]), kind
    access = {m.fields["field1"] for m in msgs if m.kind in ("aach", "aach_sync")}
    assert set(range(6, len(want) - 1)) <= access

@pytest.mark.parametrize("seed", range(4))
def test_the_carrier_is_received_from_its_first_slots(seed):
    """Every slot has the training sequence the receiver starts from: with noise, its best match is any of them"""
    _, _, want, said = carrier()
    rng = np.random.default_rng(3)
    x = wave(symbols([b for slot in want for b in slot]), rng)
    x = np.concatenate((np.zeros(3000, x.dtype), x))
    noise = np.random.default_rng(seed)
    x = x + 0.03*np.abs(x).max()*(noise.standard_normal(len(x)) + 1j*noise.standard_normal(len(x)))
    msgs = receive(x.astype(np.complex64), "tetra/downlink", **CODE)
    access = {m.fields["field1"] for m in msgs if m.kind in ("aach", "aach_sync")}
    assert set(range(2, len(want) - 1)) <= access
