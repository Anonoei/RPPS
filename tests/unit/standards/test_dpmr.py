"""dPMR from its definitions (profile/dpmr/fdma), against a transmitter written here from ETSI TS 102 658"""
import numpy as np
import pytest

import rpps as rp
from support.radio_tx import field, crc, rrc, fsk, receive

FS1, FS2, FS3 = field(0x57FF5F75D577, 48), field(0x5FF77D, 24), field(0x7DDFF5, 24)
LEVEL = {(0, 1): 3, (0, 0): 1, (1, 0): -1, (1, 1): -3}
PARITY = [0b1110, 0b0111, 0b1010, 0b0101, 0b1011, 0b1100, 0b0110, 0b0011] # table 7.2

def scramble(bits):
    reg, out = [1]*9, []
    for b in bits:
        out.append(b ^ reg[0])
        reg = reg[1:] + [reg[4] ^ reg[0]]
    return np.array(out, np.uint8)

def hamming(bits):
    out = []
    for byte in np.asarray(bits).reshape(-1, 8):
        parity = 0
        for i, b in enumerate(byte):
            parity ^= PARITY[i]*int(b)
        out += [byte, field(parity, 4)]
    return np.concatenate(out)

def interleave(coded):
    """12 rows: written down the columns, read along the rows"""
    return coded.reshape(-1, 12).T.reshape(-1)

def coded(info, width=7, init=0, poly=0x09, il=True):
    word = hamming(np.concatenate((info, field(crc(info, width, poly, init), width))))
    return scramble(interleave(word)) if il else word

def signal(seed, esn0=None):
    rng = np.random.default_rng(seed)
    r = lambda n: rng.integers(0, 2, n).astype(np.uint8)
    called, own = int(rng.integers(1, 1 << 24)), int(rng.integers(1, 1 << 24))
    header = np.concatenate((field(0, 4), field(called, 24), field(own, 24), r(20)))
    hi = coded(header, 8, 0x00, 0x07)
    cch = []
    frames = [np.concatenate((FS1, hi, r(24), hi))]
    for sf in range(2):
        halves = (called >> 12, called & 0xFFF, own >> 12, own & 0xFFF)
        infos = [np.concatenate((field(fn, 2), field(halves[fn], 12), field(0, 3), field(0, 2), field(1, 2), field(0, 2),
                                 r(18))) for fn in range(4)]
        cch += infos
        for fn in (0, 2):
            frames.append(np.concatenate((FS2, coded(infos[fn]), r(288), r(24), coded(infos[fn + 1]), r(288))))
    end = np.concatenate((field(0, 2), field(1, 2), field(3, 4), field(17, 5), field(0, 4)))
    two = coded(end, il=False)
    frames.append(np.concatenate((FS3, scramble(np.concatenate((two, two))))))
    bits = np.concatenate(frames)
    levels = np.array([LEVEL[tuple(map(int, p))] for p in bits.reshape(-1, 2)], float)
    preamble = np.array([LEVEL[tuple(map(int, p))] for p in np.tile(field(0x5F, 8), 9).reshape(-1, 2)], float)
    quiet = lambda: rng.choice([-3.0, -1.0, 1.0, 3.0], 200)
    levels = np.concatenate((quiet(), preamble, levels, quiet(), quiet()))
    x = fsk(levels, 10, 2400, 350.0, rrc(0.2, 10), esn0=esn0, seed=seed)
    return x, called, own, header, cch, end

def check(msgs, called, own, header, cch, end):
    of = lambda kind: [m for m in msgs if m.kind == kind and m.crc_ok is not False]
    got = [(m.fields["called"], m.fields["own"]) for m in of("header")]
    assert got[:2] == [(called, own)]*2
    assert [(m.fields["fn"], m.fields["slow_data"]) for m in of("cch")] == \
           [(int(c[0]*2 + c[1]), int("".join(map(str, c[23:41])), 2)) for c in cch]
    assert all(m.crc_ok for m in of("cch"))
    assert [(m.fields["called"], m.fields["own"]) for m in of("ids")] == [(called, own)]*2
    assert [(m.fields["status"], m.fields["tx_wait"], m.crc_ok) for m in of("end")] == [(17, 3, True)]*2

@pytest.mark.parametrize("block", [None, 4096, 1777])
def test_dpmr(block):
    x, *sent = signal(1)
    check(receive("dpmr/fdma", x, 2400, 10, block), *sent)

@pytest.mark.parametrize("seed", range(6))
def test_dpmr_noise(seed):
    x, *sent = signal(seed, esn0=18)
    check(receive("dpmr/fdma", x, 2400, 10, 3000), *sent)

# ---- the transmitter

def test_the_transmitter_sends_the_specifications_frames():
    """Preamble, header frame (its copies, colour code), payload frames (control channels with the identity halves,
    payloads, colour code), end frame: what this file's transmitter sends, sample by sample"""
    import rpps as rp
    rng = np.random.default_rng(7)
    r = lambda n: rng.integers(0, 2, n).astype(np.uint8)
    called, own, cc = 0x123456, 0xABCDEF, r(24)
    info = dict(type=0, called=called, own=own, mode=5, version=1, format=2, emergency=0, pm=1, mi=0x2A5)
    header = np.concatenate([field(info[k], n) for k, n in (("type", 4), ("called", 24), ("own", 24), ("mode", 3),
                             ("version", 2), ("format", 2), ("emergency", 1), ("pm", 1), ("mi", 11))])
    hi = coded(header, 8, 0x00, 0x07)
    halves = (called >> 12, called & 0xFFF, own >> 12, own & 0xFFF)
    cchs = [dict(fn=fn, id=halves[fn], mode=0, version=0, format=1, emergency=0, reserved=0,
                 slow_data=int(rng.integers(0, 1 << 18))) for fn in range(4)]
    infos = [np.concatenate((field(c["fn"], 2), field(c["id"], 12), field(0, 3), field(0, 2), field(1, 2), field(0, 2),
                             field(c["slow_data"], 18))) for c in cchs]
    payloads = [r(576) for _ in range(2)]
    end = np.concatenate((field(0, 2), field(1, 2), field(3, 4), field(17, 5), field(0, 4)))
    two = coded(end, il=False)
    want = [np.concatenate((FS1, hi, cc, hi))]
    want += [np.concatenate((FS2, coded(infos[fn]), p[:288], cc, coded(infos[fn + 1]), p[288:]))
             for fn, p in zip((0, 2), payloads)]
    want.append(np.concatenate((FS3, scramble(np.concatenate((two, two))))))
    bits = np.concatenate(want)
    levels = np.array([LEVEL[tuple(map(int, q))] for q in np.concatenate((np.tile(field(0x5F, 8), 9), bits)).reshape(-1, 2)],
                      float)
    ref = fsk(levels, 10, 2400, 350.0, rrc(0.2, 10, span=25)) # (the pulse as long as the profile's)
    cc_f = {"cc": int("".join(map(str, cc)), 2)}
    frames = [{"header": np.zeros(0, bool), "header_cc": np.zeros(0, bool)}]
    each = [{"fs": {"word": "header"}, "header": [info]*2, "header_cc": cc_f}]
    for k, p in enumerate(payloads):
        frames.append({"payload": p.astype(bool)})
        each.append({"fs": {"word": "superframe"}, "cch": cchs[2*k:2*k + 2], "cc": cc_f})
    frames.append({"end": np.zeros(0, bool)})
    each.append({"fs": {"word": "end"}, "end": [{"end_type": 0, "arq": 1, "tx_wait": 3, "status": 17}]*2})
    tx = rp.profile.load("dpmr/fdma").tx()
    outs = [tx(frames, fields=each, rate=2400), tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in outs if o is not None])
    a, b = (np.angle(v[1:]*np.conj(v[:-1])) for v in (x, ref))
    lag = int(np.argmax(np.correlate(a, b, "full"))) - (len(b) - 1) # (the pulse's delay)
    assert 0 <= lag and len(a) - lag - len(b) <= 260
    assert np.linalg.norm(a[lag:lag + len(b)] - b) < 0.02*np.linalg.norm(b)
    msgs = receive("dpmr/fdma", np.concatenate((np.zeros(999, np.complex64), x, np.zeros(2400, np.complex64))), 2400, 10)
    assert [bytes(m.payload) for m in msgs if m.kind == "payload"] == \
           [np.packbits(p[a:a + 288]).tobytes() for p in payloads for a in (0, 288)]
    assert [m.fields["cc"] for m in msgs if m.kind in ("cc", "header_cc")] == [cc_f["cc"]]*3
    assert [(m.fields["called"], m.fields["own"]) for m in msgs if m.kind == "ids"] == [(called, own)]

# Headers received over the air (sigidwiki's dPMR recording): their 72 bits and the CRC-8 that followed them
ON_AIR = [("057ffff57ffff02703", 0xD7), ("057ffff57ffff02704", 0xC2), ("057ffff57ffff02705", 0xC5),
          ("057ffff57ffff02706", 0xCC), ("057ffff57ffff02708", 0xE6)]

@pytest.mark.parametrize("sent, check", ON_AIR)
def test_a_header_from_the_air_checks(sent, check):
    h = rp.link.load("header/dpmr_header")
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(sent) + bytes([check]), np.uint8)).astype(bool)
    fields, ok = h.parse(bits)
    assert ok and fields["called"] == fields["own"] == 0x57FFFF
    bits[11] ^= True
    assert not h.parse(bits)[1]
