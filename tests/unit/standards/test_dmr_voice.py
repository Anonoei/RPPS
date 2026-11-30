"""DMR voice superframes (profile/dmr/voice), against a transmitter written here from ETSI TS 102 361-1 (5.1.2, 6.1,
9.1, B.2.1, B.3)"""
import numpy as np
import pytest

from support.radio_tx import field, octets, fsk, receive

VOICE = {"bs": 0x755FD7DF75F7, "ms": 0x7F7D5DD57DFD} # the voice sync words
LEVEL = {(0, 1): 3, (0, 0): 1, (1, 0): -1, (1, 1): -3}
# table B.16: the parity bits of each information bit of Hamming (16,11,4)
H16 = ["10011", "11010", "11111", "11100", "01110", "10101", "01011", "10110", "11001", "01101", "00111"]

def hamming16(info):
    parity = np.zeros(5, np.uint8)
    for b, row in zip(info, H16):
        if b:
            parity ^= np.array([int(c) for c in row], np.uint8)
    return np.concatenate((info, parity))

def qr16(v):
    """QR (16,7,6): the cyclic (15,7) code of x^8 + x^5 + x^4 + x^3 + 1, and even parity"""
    r = v << 8
    for i in range(14, 7, -1):
        if r >> i & 1:
            r ^= 0x139 << (i - 8)
    w = v << 8 | r
    return field(w << 1 | bin(w).count("1") & 1, 16)

def embedded(lc):
    bits = octets(lc)
    cs = field(sum(lc) % 31, 5)
    rows = [bits[0:11], bits[11:22]]
    rows += [np.concatenate((bits[22 + 10*r:32 + 10*r], cs[r:r + 1])) for r in range(5)]
    m = np.array([hamming16(r) for r in rows])
    m = np.vstack((m, m.sum(axis=0) % 2))
    return m.T.reshape(-1).astype(np.uint8) # down the columns

def superframe(rng, sync, cc, lc):
    four = embedded(lc)
    bursts, voice = [], []
    for k in range(6):
        v = rng.integers(0, 2, 216).astype(np.uint8)
        voice.append(v)
        if k == 0:
            mid = field(sync, 48)
        else:
            lcss = (None, 1, 3, 3, 2, 0)[k]
            emb = qr16(cc << 3 | lcss)
            body = four[32*(k - 1):32*k] if k < 5 else np.zeros(32, np.uint8)
            mid = np.concatenate((emb[:8], body, emb[8:]))
        bursts.append(np.concatenate((v[:108], mid, v[108:])))
    return bursts, voice

def signal(seed, esn0=None):
    """Two slots, each a superframe twice, burst by burst: slot 1, the CACH, slot 2, the CACH"""
    rng = np.random.default_rng(seed)
    lcs = [bytes(rng.integers(0, 256, 9, dtype=np.uint8)) for _ in range(2)]
    slots, voices = [], []
    for s, (cc, lc) in enumerate(zip((5, 11), lcs)):
        got = [superframe(rng, VOICE["bs"], cc, lc) for _ in range(2)]
        slots.append(got[0][0] + got[1][0])
        voices.append(got[0][1] + got[1][1])
    parts = []
    for a, b in zip(*slots):
        for burst in (a, b):
            parts += [rng.integers(0, 2, 24).astype(np.uint8), burst]
    bits = np.concatenate(parts)
    levels = np.array([LEVEL[tuple(map(int, p))] for p in bits.reshape(-1, 2)], float)
    quiet = lambda: rng.choice([-3.0, -1.0, 1.0, 3.0], 300)
    levels = np.concatenate((quiet(), levels, quiet()))
    t = np.arange(-80, 81)/10 # a raised cosine 0.2 on the frequency
    pulse = np.sinc(t)*np.cos(np.pi*0.2*t)/(1 - (0.4*t)**2 + 1e-12)
    return fsk(levels, 10, 4800, 648.0, pulse*10/pulse.sum(), esn0, seed), lcs, voices

def check(msgs, lcs, voices):
    of = lambda kind: [m for m in msgs if m.kind == kind and m.crc_ok is not False]
    lc = of("lc")
    assert len(lc) == 4 and all(m.crc_ok for m in lc)
    got = [bytes([m.fields["pf"] << 7 | m.fields["reserved"] << 6 | m.fields["flco"], m.fields["fid"]])
           + bytes(m.fields["data"]) for m in lc]
    assert got == [lcs[0], lcs[1], lcs[0], lcs[1]]
    emb = [(m.fields["cc"], m.fields["lcss"]) for m in of("emb")]
    assert emb == [(cc, l) for _ in range(2) for l in (1, 3, 3, 2, 0) for cc in (5, 11)] # (in time order: the slots take turns)
    voice = [np.unpackbits(np.frombuffer(bytes(m.fields["voice"]), np.uint8)) for m in of("voice")]
    want = [voices[s][k] for k in range(12) for s in range(2)]
    assert len(voice) == len(want) and np.mean(np.array(voice) != np.array(want)) < 0.005 # (no code over the vocoder bits)

@pytest.mark.parametrize("block", [None, 4096, 1777])
def test_dmr_voice_two_slots(block):
    x, *sent = signal(1)
    check(receive("dmr/voice", x, 4800, 10, block), *sent)

@pytest.mark.parametrize("seed", range(6))
def test_dmr_voice_noise(seed):
    x, *sent = signal(seed, esn0=20)
    check(receive("dmr/voice", x, 4800, 10, 3000), *sent)
