"""HF Data Link (profile/hfdl/aircraft): a ground station's squitter as dumphfdl reads it off the air, and every rate and
slot through the air interface"""
import numpy as np
import pytest

import rpps as rp

MODES = ["300_single", "600_single", "1200_single", "1800_single", "300_double", "600_double", "1200_double", "1800_double"]
# A squitter's first 64 octets and their FCS, received on 21931 kHz
SQUITTER = bytes.fromhex("10845d19de010000000000000000000000000000000000000000f01f000000b70100bdd11c000000fe00fefefefe"
                         "fefefefefefe00345000 0082a10030780000b0f4".replace(" ", ""))

def lsb(data):
    return np.unpackbits(np.frombuffer(bytes(data), np.uint8), bitorder="little").astype(bool)

def test_the_squitter_checks():
    crc = rp.link.load("crc/crc16_x25").encoder
    assert crc.to_bytes(crc.compute(SQUITTER[:64])) == SQUITTER[64:66]
    header = rp.link.load("header/hfdl_pdu")
    fields, ok = header.parse(lsb(SQUITTER[:66]))
    assert ok and fields["mpdu"] == 0 and len(fields["squitter"]) == 63
    spoiled = lsb(SQUITTER[:66])
    spoiled[100] ^= True
    assert not header.parse(spoiled)[1]

def test_interleaver():
    """A coded bit's place in the frame sent, against the rows and columns as they are filled and read"""
    columns, shift = 54, 17
    table = {}
    row = col = 0
    for n in range(40*columns):
        table[row, col] = n
        row += 1
        if row == 40:
            row, col = 0, col + 1
        col = (col - shift) % columns
    order, row, col = [], 0, 0
    for _ in range(40*columns):
        order.append(table[row, col])
        row = (row + 9) % 40
        col += row == 0
    x = np.random.default_rng(1).integers(0, 2, 40*columns).astype(bool)
    want = np.zeros_like(x)
    want[order] = x
    got = rp.Data(x, Fs=1.0, sps=1, flush=True) * rp.code.load("interleave/block/hfdl", columns=columns, shift=shift)
    assert np.array_equal(np.asarray(got.data).astype(bool), want)

def mpdu(mode):
    crc = rp.link.load("crc/crc16_x25").encoder
    lpdu = bytearray(np.random.default_rng(MODES.index(mode)).integers(0, 256, 38, dtype=np.uint8).tobytes())
    lpdu += crc.to_bytes(crc.compute(bytes(lpdu)))
    header = bytes([0x07, 4, 255, 0, 0, 0, 39])
    return header + crc.to_bytes(crc.compute(header)), bytes(lpdu)

@pytest.mark.parametrize("mode", MODES)
def test_frame_of_every_rate_and_slot(mode):
    rate, slot = mode.split("_")
    bits = (72 if slot == "single" else 168)*30*{"300": 1, "600": 1, "1200": 2, "1800": 3}[rate]//(4 if rate == "300" else 2)
    head, lpdu = mpdu(mode)
    body = np.zeros(bits - 72, bool)
    body[:8*len(lpdu)] = np.unpackbits(np.frombuffer(lpdu, np.uint8))
    fields = {"mpdu": 1, "downlink": 1, "count": 1, "spare": 0, "ground": 4, "flag": 0, "aircraft": 255, "slots": 0,
              "lpdus": [{"size": 39}]}
    p = rp.profile.load("hfdl/aircraft")
    tx = p.tx()
    out = [tx([{"m" + mode: body}], fields=[{"fs": {"word": mode}, "pdu_" + mode: fields}], rate=1800), tx.flush()]
    rng = np.random.default_rng(5)
    gap = np.zeros(7200, np.complex64)
    x = np.concatenate([gap] + [np.asarray(v.data) for v in out if len(v.data)] + [gap]).astype(np.complex64)
    x += (0.005*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    rx = p.rx()
    rx(rp.Data(x, Fs=7200, sps=4, flush=True))
    got = [m for m in rx.take_messages() if m.crc_ok]
    assert [m.kind for m in got] == ["pdu_" + mode]
    assert lpdu in bytes(got[0].payload)

def burst(pdu):
    """A 300 bit/s single slot frame of `pdu` at 7200 S/s, from the air interface's description alone"""
    bits = np.zeros(540, int)
    bits[:8*len(pdu)] = lsb(pdu)
    reg, coded = 0, []
    for b in bits:
        reg = (reg >> 1) | (int(b) << 6)
        coded += [bin(reg & 0o133).count("1") & 1, bin(reg & 0o171).count("1") & 1]
    coded = np.repeat(coded, 2)
    # the receiver writes what arrives down this path and reads rows 9 apart, column by column
    table, row, col = {}, 0, 0
    for n in range(2160):
        table[row, col] = n
        row += 1
        if row == 40:
            row, col = 0, col + 1
        col = (col - 17) % 54
    sent, row, col = np.zeros(2160, int), 0, 0
    for k in range(2160):
        sent[table[row, col]] = coded[k]
        row = (row + 9) % 40
        col += row == 0
    state, pn = [1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1], []
    for _ in range(120):
        out = state[0] ^ state[14]
        pn.append(out)
        state = [out] + state[:-1]
    data = np.array(sent) ^ np.resize(pn, 2160)
    def words(name):
        return list(np.asarray(rp.sequence.load(name).bits).astype(int))
    a, m, t = words("hfdl_a"), words("hfdl_m"), words("hfdl_t")
    symbols = [0]*448 + a + a + [m[(72 + j) % 127] for j in range(127)] + [m[(72 + j) % 127] for j in range(15)] + t*9
    for k in range(72):
        symbols += list(data[30*k:30*k + 30]) + t
    up = np.zeros(4*len(symbols))
    up[::4] = 1 - 2*np.array(symbols)
    t_ = np.arange(-24, 25)/4
    beta = 0.35
    with np.errstate(divide="ignore", invalid="ignore"):
        h = (np.sin(np.pi*t_*(1 - beta)) + 4*beta*t_*np.cos(np.pi*t_*(1 + beta)))/(np.pi*t_*(1 - (4*beta*t_)**2))
    h[t_ == 0] = 1 - beta + 4*beta/np.pi
    h = np.nan_to_num(h)
    x = np.convolve(up, h)
    return x*np.exp(2j*np.pi*1440*np.arange(len(x))/7200)

def test_received():
    head, lpdu = mpdu("300_single")
    lpdu = lpdu[:20]
    header = bytes([0x07, 4, 255, 0, 0, 0, 19])
    crc = rp.link.load("crc/crc16_x25").encoder
    pdu = header + crc.to_bytes(crc.compute(header)) + lpdu
    rng = np.random.default_rng(9)
    gap = np.zeros(7200, complex)
    x = np.concatenate((gap, 0.3*burst(pdu), gap))
    x += 0.01*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    rx = rp.profile.load("hfdl/aircraft").rx()
    rx(rp.Data(x.astype(np.complex64), Fs=7200, sps=4, flush=True))
    got = [m for m in rx.take_messages() if m.crc_ok]
    assert [(m.kind, bytes(m.frame)[:len(pdu)]) for m in got] == [("pdu_300_single", pdu)]
