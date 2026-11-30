"""dPMR from its definitions (profile/dpmr/fdma), against a transmitter written here from ETSI TS 102 658"""
import numpy as np
import pytest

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
    hi = coded(header, 8, 0xFF, 0x07)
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
    assert got[:2] == [(called, own)]*2 # (nothing checks a header: a chance sync match in data gives one of noise)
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
