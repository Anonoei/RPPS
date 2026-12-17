"""DMR voice superframes (profile/dmr/voice), against a transmitter written here from ETSI TS 102 361-1 (5.1.2, 6.1,
9.1, B.2.1, B.3)"""
import numpy as np
import pytest

import rpps as rp

from support.radio_tx import crc, field, octets, fsk, receive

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

def rc(span):
    """A raised-cosine frequency pulse, roll-off 0.2, at 10 samples a symbol, `span` symbols long (taps summing to 10)"""
    t = np.arange(-5*span, 5*span + 1)/10
    edge = np.isclose(np.abs(t), 2.5) # (where 1 - (2 beta t)^2 is zero: the limit, pi/4 sinc(1/(2 beta)))
    p = np.where(edge, np.pi/4*np.sinc(2.5), np.sinc(t)*np.cos(np.pi*0.2*t)/np.where(edge, 1, 1 - (0.4*t)**2))
    return p*10/p.sum()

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
    return fsk(levels, 10, 4800, 648.0, rc(16), esn0, seed), lcs, voices

def check(msgs, lcs, voices):
    # (each slot's superframe comes out when its LC is read, so which call gives a slot's messages depends on the cuts:
    # the order checked is the one in the stream)
    msgs = sorted(msgs, key=lambda m: m.sample)
    of = lambda kind: [m for m in msgs if m.kind == kind and m.crc_ok is not False]
    lc = of("lc")
    assert len(lc) == 4 and all(m.crc_ok for m in lc)
    got = [bytes([m.fields["pf"] << 7 | m.fields["reserved"] << 6 | m.fields["flco"], m.fields["fid"]])
           + bytes(m.fields["data"]) for m in lc]
    assert got == [lcs[0], lcs[1], lcs[0], lcs[1]]
    emb = [(m.fields["cc"], m.fields["lcss"]) for m in of("emb")]
    assert emb == [(cc, l) for _ in range(2) for l in (1, 3, 3, 2, 0) for cc in (5, 11)] # (in time order: the slots take turns)
    voice = [np.unpackbits(np.frombuffer(bytes(m.payload), np.uint8)) for m in of("voice")]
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

# ---- the transmitter

def lc_fields(lc):
    return {"pf": lc[0] >> 7, "reserved": lc[0] >> 6 & 1, "flco": lc[0] & 63, "fid": lc[1], "data": lc[2:]}

def transmitted(word, cc, lc, voices, cut=False):
    """The profile's transmitter on superframes of these vocoder bits (six bursts' 216 each), all in one call or one a call"""
    import rpps as rp
    tx = rp.profile.load("dmr/voice").tx()
    frames = [{"voice": np.concatenate(v).astype(bool)} for v in voices]
    fields = {"fs": {"word": word}, "emb": {"cc": cc}, "lc": lc_fields(lc)}
    outs = [tx([f], fields=fields, rate=4800) for f in frames] if cut else [tx(frames, fields=fields, rate=4800)]
    outs.append(tx.flush())
    return np.concatenate([np.asarray(o.data) for o in outs])

def test_a_mobile_keys_its_bursts_alone():
    """MS sourced (inbound, or direct mode): burst A's sync, the EMB and embedded LC of B to E, burst F's null embedded
    message, each burst 27.5 ms keyed on in its 60 ms (10.2.3.1), nothing between"""
    rng = np.random.default_rng(4)
    lc = bytes(rng.integers(0, 256, 9, dtype=np.uint8))
    got = [superframe(rng, VOICE["ms"], 9, lc) for _ in range(3)]
    gap = np.zeros(312, np.uint8)
    bits = np.concatenate([np.concatenate((b, gap)) for bursts, _ in got for b in bursts])
    levels = np.array([LEVEL[tuple(map(int, q))] for q in bits.reshape(-1, 2)], float)
    ref = fsk(levels, 10, 4800, 648.0, rc(25)) # (the pulse as long as the profile's)
    x = transmitted("ms_voice", 9, lc, [v for _, v in got])
    assert np.array_equal(x, transmitted("ms_voice", 9, lc, [v for _, v in got], cut=True))
    on = np.abs(x) > 0.5
    starts, ends = np.flatnonzero(np.diff(on.astype(int)) == 1) + 1, np.flatnonzero(np.diff(on.astype(int)) == -1) + 1
    assert len(starts) == len(ends) == 18 and np.all(np.abs(np.diff(starts) - 2880) <= 1) # (a burst every 60 ms)
    assert np.all(np.abs(ends - starts - 1380) <= 1) # (132 symbols and half of each ramp)
    assert np.abs(x[ends[0] + 120:starts[1] - 120]).max() < 1e-6 # (off between)
    a, b = (np.angle(v[1:]*np.conj(v[:-1])) for v in (x, ref))
    a = np.where(on[1:], a, 0)
    lag = int(np.argmax(np.correlate(a, b, "full"))) - (len(b) - 1) # (the pulse's delay)
    assert 0 <= lag <= 200
    for s in starts: # each burst's frequency as the reference's, its 132 symbols
        assert np.abs(a[s + 40:s + 1330] - b[s + 40 - lag:s + 1330 - lag]).max() < 0.01 # (the reference's noise)

def test_a_mobile_is_received():
    rng = np.random.default_rng(6)
    lcs = [bytes(rng.integers(0, 256, 9, dtype=np.uint8))]
    voices = [[rng.integers(0, 2, 216).astype(np.uint8) for _ in range(6)] for _ in range(2)]
    x = transmitted("ms_voice", 5, lcs[0], voices)
    x = np.concatenate((np.zeros(3000, x.dtype), x, np.zeros(3000, x.dtype)))
    msgs = receive("dmr/voice", x, 4800, 10, 2000)
    assert [m.crc_ok for m in msgs if m.kind == "lc"] == [True, True]
    assert [(m.fields["cc"], m.fields["lcss"]) for m in msgs if m.kind == "emb"] == [(5, l) for l in (1, 3, 3, 2, 0)]*2
    assert [np.unpackbits(np.frombuffer(bytes(m.payload), np.uint8)).tolist() for m in msgs if m.kind == "voice"] == \
        [v.tolist() for s in voices for v in s]

# The base station's gaps, from ETSI TS 102 361-1's text: CACH (6.3, 9.1.4, B.2.3, B.4.1) and idle bursts (D.2)
H7 = ["101", "111", "110", "011"] # table B.17: the parity bits of each information bit of Hamming (7,4)
H17 = ["11011", "11111", "11101", "11100", "01110", "00111", "10001", "11010", "01101", "10100", "01010", "00101"] # B.13
GOLAY = ["001111011010", "110110011001", "011011001101", "001101100111", # table B.11, parity of each information bit
         "110111000110", "101010010111", "100100111110", "100011101011"]
# figure B.9: what each of a CACH's 24 bits is, TX(23) first: the TACT's 7 (A: AT, T: TC, L/l: LCSS, h: parity), P(16..0)
CACH = ["A", 16, 15, 14, "T", 13, 12, 11, "L", 10, 9, 8, "l", 7, "h2", 6, 5, 4, "h1", 3, 2, 1, "h0", 0]
IDLE = ["000111111110100", "100000111101101", "111110001011101", "110011001000101", "000100101000111", # figure D.1: the
        "111011010001101", "111100111110010", "001101100011101", "010100100010101", "010011100100011", # idle message,
        "101100111101100", "001000010000100", "010010101110110"]                                       # BPTC encoded
DATA_SYNC = 0xDFF57D75DF5D # the base station's data sync

def parity(info, rows):
    out = np.zeros(len(rows[0]), np.uint8)
    for b, row in zip(info, rows):
        if b:
            out ^= np.array([int(c) for c in row], np.uint8)
    return np.concatenate((np.asarray(info, np.uint8), out))

def short_lc_fragments(slco, data):
    """A short LC's four 17-bit CACH payloads: its 28 bits and CRC-8 in 3 x 12, rows Hamming (17,12), a parity row, read
    down the columns"""
    info = np.concatenate((field(slco, 4), field(data, 24)))
    info = np.concatenate((info, field(crc(info, 8, 0x07), 8)))
    m = np.array([parity(info[12*r:12*r + 12], H17) for r in range(3)])
    m = np.vstack((m, m.sum(axis=0) % 2))
    return m.T.reshape(-1).reshape(4, 17)

def cach(at, tc, lcss, payload):
    tact = parity([at, tc, lcss >> 1, lcss & 1], H7)
    named = {"A": tact[0], "T": tact[1], "L": tact[2], "l": tact[3], "h2": tact[4], "h1": tact[5], "h0": tact[6]}
    return np.array([named[c] if isinstance(c, str) else payload[16 - c] for c in CACH], np.uint8)

def idle_burst(cc):
    coded = np.concatenate(([0], [int(c) for row in IDLE for c in row])) # R(3), then the matrix row by row
    info = np.zeros(196, np.uint8)
    info[(np.arange(196)*181) % 196] = coded # (B.1: index i is sent at 181 i mod 196)
    slot = parity(field(cc << 4 | 9, 8), GOLAY) # (data type 9: idle)
    return np.concatenate((info[:98], slot[:10], field(DATA_SYNC, 48), slot[10:], info[98:]))

@pytest.mark.parametrize("slot", [1, 2])
def test_a_base_station_sends_the_cach_and_idles_the_other_slot(slot):
    """BS sourced: each CACH's TACT (the inbound slot of the channel after it busy, that channel, the short LC's LCSS)
    and its short LCs, and the other slot's idle bursts: as table D.2's idle message, with the colour code's slot type"""
    rng = np.random.default_rng(8)
    lc = bytes(rng.integers(0, 256, 9, dtype=np.uint8))
    got = [superframe(rng, VOICE["bs"], 7, lc) for _ in range(2)]
    slcs = [(int(rng.integers(1, 16)), int(rng.integers(0, 1 << 24))) for _ in range(6)]
    frags = [f for slco, data in slcs for f in short_lc_fragments(slco, data)]
    bits, n = [], 0
    for bursts, _ in got:
        for b in bursts:
            for ours in (False, True): # a burst, then the CACH before the other slot's, its idle burst, the CACH before ours
                if not ours:
                    bits += [b]
                bits.append(cach(int(ours), slot - 1 if ours else 2 - slot, (1, 3, 3, 2)[n % 4], frags[n])) # (ours busy)
                n += 1
                if not ours:
                    bits.append(idle_burst(7))
    bits = np.concatenate(bits)
    import rpps as rp
    tx = rp.profile.load("dmr/voice", slot=slot).tx()
    fields = {"fs": {"word": "bs_voice"}, "emb": {"cc": 7}, "lc": lc_fields(lc)}
    outs = [tx({"voice": np.concatenate(v).astype(bool)}, fields={**fields, "slc": [{"slco": a, "data": d} for a, d in
                                                                                    slcs[3*k:3*k + 3]]}, rate=4800)
            for k, (_, v) in enumerate(got)]
    x = np.concatenate([np.asarray(o.data) for o in outs + [tx.flush()]])
    tx = rp.profile.load("dmr/voice", slot=slot).tx() # (the same, sent in one call)
    each = [{**fields, "slc": [{"slco": a, "data": d} for a, d in slcs[3*k:3*k + 3]]} for k in range(2)]
    one = [tx([{"voice": np.concatenate(v).astype(bool)} for _, v in got], fields=each, rate=4800), tx.flush()]
    assert np.array_equal(x, np.concatenate([np.asarray(o.data) for o in one]))
    levels = np.array([LEVEL[tuple(map(int, q))] for q in bits.reshape(-1, 2)], float)
    ref = fsk(levels, 10, 4800, 648.0, rc(25))
    a, b = (np.angle(v[1:]*np.conj(v[:-1])) for v in (x, ref))
    lag = 125 # (the pulse's delay: symbol k at sample 125 + 10 k)
    keep = slice(200, len(b) - 200) # (both ends: the transmitter's start, and the frame after the last not sent)
    assert np.abs(a[lag:lag + len(b)][keep] - b[keep]).max() < 0.01 # (the reference's noise)

@pytest.mark.parametrize("snr_db", [50, 40, 30])
def test_a_mobile_is_received_with_noise_between_its_bursts(snr_db):
    """The carrier is off between a mobile's bursts, and what a receiver hears there is noise, not zeros: the relative
    squelch ahead of the discriminator keeps the noise of the gaps and of the power ramps out of the timing (before it,
    tens of the six hundred vocoder bits a superframe came out wrong at 50 dB)"""
    rng = np.random.default_rng(6)
    lcs = [bytes(rng.integers(0, 256, 9, dtype=np.uint8))]
    voices = [[rng.integers(0, 2, 216).astype(np.uint8) for _ in range(6)] for _ in range(2)]
    x = transmitted("ms_voice", 5, lcs[0], voices)
    x = np.concatenate((np.zeros(3000, x.dtype), x, np.zeros(3000, x.dtype)))
    sigma = 10**(-snr_db/20)/np.sqrt(2)
    x = (x + sigma*(rng.normal(size=len(x)) + 1j*rng.normal(size=len(x)))).astype(x.dtype)
    msgs = receive("dmr/voice", x, 4800, 10, 2000)
    assert [m.crc_ok for m in msgs if m.kind == "lc"] == [True, True]
    got = [np.unpackbits(np.frombuffer(bytes(m.payload), np.uint8)) for m in msgs if m.kind == "voice"]
    want = [v for s in voices for v in s]
    assert len(got) == len(want) and sum(int(np.sum(g[:216] != w)) for g, w in zip(got, want)) <= 12


@pytest.mark.parametrize("off", [-400.0, 400.0, 1000.0])
def test_off_frequency(off):
    """A carrier off frequency is a constant on the discriminator's output: the sync word's fit takes it off"""
    sig, lcs, voices = signal(0, esn0=20)
    x = np.asarray(getattr(sig, "data", sig))
    z = (x*np.exp(2j*np.pi*off/48e3*np.arange(len(x)))).astype(np.complex64)
    d = rp.profile.Decoder("dmr/voice", 48e3)
    check(list(d.feed(z, flush=True)), lcs, voices)
