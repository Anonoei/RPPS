"""Framing signatures in decoded bits, and the verdict on the rest (rpps.analysis.framing.payload)"""
import numpy as np

from rpps.analysis.framing import payload as P
from rpps.math import gf2


def rbits(rng, n):
    return rng.integers(0, 2, n).astype(np.uint8)

def bits_of(byts):
    return np.unpackbits(np.asarray(byts, dtype=np.uint8))

def shifted(rng, b, off=None):
    off = int(rng.integers(1, 200)) if off is None else off
    return np.concatenate((rbits(rng, off), b)), off

def test_e1():
    rng = np.random.default_rng(0)
    frames = []
    for f in range(400):
        fr = rbits(rng, 256)
        if f % 2 == 0:
            fr[1:8] = [0, 0, 1, 1, 0, 1, 1]
        else:
            fr[1] = 1
        frames.append(fr)
    b, off = shifted(rng, np.concatenate(frames))
    f = P.e1(b)
    assert f is not None and f.period == 512 and (f.offset - off - 1) % 512 == 0

def test_t1_superframe():
    rng = np.random.default_rng(1)
    pat = [1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0]
    frames = [np.concatenate(([pat[i % 12]], rbits(rng, 192))) for i in range(600)]
    b, off = shifted(rng, np.concatenate(frames))
    f = P.t1(b)
    assert f is not None and f.period == 193 and (f.offset - off) % 193 == 0 and "SF" in f.name

def test_atm():
    rng = np.random.default_rng(2)
    cells = []
    for _ in range(300):
        h = rng.integers(0, 256, 4)
        hec = int(P._crc(h[None, :], 0x07, 8)[0]) ^ 0x55
        cells.append(np.concatenate((h, [hec], rng.integers(0, 256, 48))))
    b, off = shifted(rng, bits_of(np.concatenate(cells)))
    f = P.atm(b)
    assert f is not None and (f.offset - off) % 424 == 0

def test_gfp():
    rng = np.random.default_rng(3)
    out = []
    for _ in range(60):
        pli = int(rng.integers(40, 200))
        core = np.array([pli >> 8, pli & 0xFF])
        chec = int(P._crc(core[None, :], 0x1021, 16)[0])
        hdr = np.array([pli >> 8, pli & 0xFF, chec >> 8, chec & 0xFF]) ^ np.array([0xB6, 0xAB, 0x31, 0xE0])
        out.append(np.concatenate((hdr, rng.integers(0, 256, pli))))
    b, off = shifted(rng, bits_of(np.concatenate(out)), 24)
    f = P.gfp(b)
    assert f is not None and f.hits > 40

def test_hdlc():
    rng = np.random.default_rng(4)
    out = []
    for _ in range(200):
        data = rbits(rng, 400)
        st, ones = [], 0
        for x in data: # bit stuffing
            st.append(x)
            ones = ones + 1 if x else 0
            if ones == 5:
                st.append(0)
                ones = 0
        out.append(np.concatenate(([0, 1, 1, 1, 1, 1, 1, 0], st)))
    assert P.hdlc(np.concatenate(out)) is not None

def test_ipv4():
    rng = np.random.default_rng(5)
    out = []
    for _ in range(20):
        h = rng.integers(0, 256, 20)
        h[0], h[2], h[3], h[10], h[11] = 0x45, 0, 60, 0, 0
        w = (h[0::2].astype(np.int64) << 8) | h[1::2]
        s = int(w.sum())
        while s >> 16:
            s = (s & 0xFFFF) + (s >> 16)
        c = ~s & 0xFFFF
        h[10], h[11] = c >> 8, c & 0xFF
        out.append(np.concatenate((h, rng.integers(0, 256, 40))))
    b, off = shifted(rng, bits_of(np.concatenate(out)), 3)
    f = P.ipv4(b)
    assert f is not None and f.hits >= 18

def test_sync_words():
    rng = np.random.default_rng(6)
    asm = bits_of([0x1A, 0xCF, 0xFC, 0x1D])
    b = np.concatenate([np.concatenate((asm, rbits(rng, 2016))) for _ in range(30)])
    f = P.sync_words(b)
    assert f is not None and f.period == 2048
    ts = np.concatenate([bits_of(np.concatenate(([0x47], rng.integers(0, 256, 187)))) for _ in range(60)])
    f = P.sync_words(shifted(rng, ts, 5)[0])
    assert f is not None and f.period == 1504 and f.offset == 5

def test_fixed_word():
    rng = np.random.default_rng(7)
    b = np.concatenate([np.concatenate((rbits(rng, 100), np.ones(24, np.uint8), rbits(rng, 500))) for _ in range(40)])
    f = P.fixed_word(b)
    assert f is not None and f.period == 624 and f.hits >= 24

def test_a_long_word_with_bit_errors():
    """A 100-byte unique word every 8800 bits, after a demodulator leaving 10% bit errors: found from 20 frames (12 do,
    over 9 seeds), where it sits, its bits by majority, and the errors a delimit step could allow"""
    for seed in range(4):
        rng = np.random.default_rng(seed)
        w = rbits(rng, 800)
        b = np.concatenate([np.concatenate((w, rbits(rng, 8000))) for _ in range(20)])
        b = np.roll(b ^ (rng.random(len(b)) < 0.1).astype(np.uint8), 3333)
        f = P.fixed_word(b)
        assert f is not None and f.period == 8800 and abs(f.offset - 3333) <= 4 and abs(f.bits - 800) <= 8
        got = np.unpackbits(np.frombuffer(int(f.word, 16).to_bytes((f.bits + 7)//8, "big"), np.uint8))[-f.bits:]
        k = 3333 - f.offset # (the word's bit j is the found one's j + k)
        j0, j1 = max(0, -k), min(800, f.bits - k)
        assert np.mean(got[j0 + k:j1 + k] != w[j0:j1]) < 0.01
        assert 60 < f.mismatches[0] < 100 and "errors" in f.detail

def test_a_scrambler_keystream_is_no_word():
    """Folded at a divisor of its period, an LFSR's keystream has columns that agree far beyond chance, but scattered:
    not a word"""
    k = np.zeros(100000, np.uint8)
    k[:15] = 1
    for i in range(15, len(k)):
        k[i] = k[i - 15] ^ k[i - 14]
    assert P.fixed_word(k) is None

def test_random_bits_have_nothing():
    assert P.signatures(rbits(np.random.default_rng(8), 200000)) == []

def test_verdicts():
    rng = np.random.default_rng(9)
    assert P.verdict(rbits(rng, 100000)).kind == "random-looking"
    # an LFSR keystream (taps 15, 14) over idle zeros
    k = np.zeros(100000, np.uint8)
    k[:15] = 1
    for i in range(15, len(k)):
        k[i] = k[i - 15] ^ k[i - 14]
    v = P.verdict(k)
    assert v.kind == "scrambled" and v.lc < 0.1
    assert P.verdict((rng.random(100000) < 0.3).astype(np.uint8)).kind == "structured"
    assert gf2.berlekamp_massey(k[:200])[1] == 15

# ---- AX.25, MPEG-2 sections, Ethernet: frames the checks of their own standards hold on, written out here

def crc16_x25(data):
    c = 0xFFFF
    for b in data:
        c ^= b
        for _ in range(8):
            c = (c >> 1) ^ 0x8408 if c & 1 else c >> 1
    return c ^ 0xFFFF

def crc32_mpeg(data):
    c = 0xFFFFFFFF
    for b in data:
        c ^= b << 24
        for _ in range(8):
            c = ((c << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if c & 0x80000000 else (c << 1) & 0xFFFFFFFF
    return c

def crc32_eth(data):
    c = 0xFFFFFFFF
    for b in data:
        c ^= b
        for _ in range(8):
            c = (c >> 1) ^ 0xEDB88320 if c & 1 else c >> 1
    return c ^ 0xFFFFFFFF

def stuffed(bits):
    out, run = [], 0
    for b in bits:
        out.append(b)
        run = run + 1 if b else 0
        if run == 5:
            out.append(0)
            run = 0
    return out

def lsb_bits(data):
    return [(b >> i) & 1 for b in data for i in range(8)]

def ax25_frame(rng, info):
    def addr(call, ssid, last):
        return bytes(c << 1 for c in call.ljust(6).encode()) + bytes([0x60 | ssid << 1 | last])
    body = addr("APRS", 0, 0) + addr("N0CALL", 7, 1) + b"\x03\xf0" + info
    return body + crc16_x25(body).to_bytes(2, "little")

def test_ax25_frames_are_found_not_every_hdlc():
    rng = np.random.default_rng(10)
    flag = [0, 1, 1, 1, 1, 1, 1, 0]
    air = list(rbits(rng, 77)) + flag
    for i in range(12):
        air += stuffed(lsb_bits(ax25_frame(rng, bytes(rng.integers(32, 120, 20 + i, dtype=np.uint8))))) + flag
    f = P.ax25(np.array(air, np.uint8))
    assert f is not None and f.hits == 12 and "AX.25" in f.name
    # HDLC with the same FCS but no addresses (PPP): flags, not AX.25
    air = flag + [b for i in range(12) for b in stuffed(lsb_bits(bytes(rng.integers(0, 256, 30, dtype=np.uint8)) + b"")) + flag]
    assert P.ax25(np.array(air, np.uint8)) is None

def test_mpeg_sections_by_their_crc():
    rng = np.random.default_rng(11)
    out = []
    for i in range(10):
        body = bytes([0x3E, 0xB0 | 0, 0]) + bytes(rng.integers(0, 256, 40 + i, dtype=np.uint8))
        n = len(body) - 3 + 4
        body = bytes([0x3E, 0xB0 | (n >> 8), n & 255]) + body[3:]
        out.append(body + crc32_mpeg(body).to_bytes(4, "big"))
    b, off = shifted(rng, np.concatenate([bits_of(np.frombuffer(bytes(rng.integers(0, 256, 9, dtype=np.uint8)) + o, np.uint8)) for o in out]))
    f = P.sections(b)
    assert f is not None and f.hits == 10
    bad = b.copy()
    bad[::97] ^= 1 # (errors everywhere: no section's CRC holds)
    assert P.sections(bad) is None

def test_ethernet_frames_by_their_fcs():
    rng = np.random.default_rng(12)
    air = []
    for i in range(8):
        frame = bytes(rng.integers(0, 256, 60 + 3*i, dtype=np.uint8))
        air += lsb_bits(b"\x55"*7 + b"\xd5" + frame + crc32_eth(frame).to_bytes(4, "little")) + list(rbits(rng, 40))
    b, off = shifted(rng, np.array(air, np.uint8), 13)
    f = P.ethernet(b)
    assert f is not None and f.hits == 8 and f.offset == 13
    assert P.ethernet(rbits(rng, 20000)) is None

def test_signatures_list_them_and_random_bits_have_none_of_them():
    rng = np.random.default_rng(13)
    assert not [f for f in P.signatures(rbits(rng, 400000)) if f.name.split()[0] in ("AX.25", "MPEG-2", "Ethernet")]
