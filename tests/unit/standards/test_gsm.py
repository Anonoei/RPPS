"""GSM's downlink (3GPP TS 45.002-45.004, 44.018): profile/gsm/downlink and gsm/tch_fs against a transmitter written here
from the text (its own parities, convolutional code, interleaving formulas and GMSK, none of the definitions but the
training sequences, which are checked against bits typed from the tables); CRC check values; no capture has been decoded"""
import numpy as np
import pytest

import rpps as rp

# TS 45.002 Table 5.2.5-3 (the synchronization burst's extended training sequence) and Table 5.2.3a, TSC 0 and 7
TRAIN = "1011100101100010000001000000111100101101010001010111011000011011"
TSC = {0: "00100101110000100010010111", 5: "01001110101100000100111010", 7: "11101111000100101110111100"}
SPS, FS = 4, 4*1625e3/6

def bits(s):
    return [int(c) for c in s]

def test_training_sequences():
    assert "".join(str(int(b)) for b in rp.sequence.load("gsm_sch").bits) == TRAIN
    for k, s in TSC.items():
        assert "".join(str(int(b)) for b in rp.sequence.load("gsm_tsc", tsc=k).bits) == s

@pytest.mark.parametrize("name, check", [("crc40_gsm", 0xd4164fc646), ("crc10_gsm", 0x12a), ("crc3_gsm", 0x4)])
def test_crc_check_values(name, check):
    """The CRC catalogue's check values of CRC-40/GSM, CRC-10/GSM and CRC-3/GSM"""
    assert rp.link.load(f"crc/{name}").encoder.compute(b"123456789") == check

# ---- the transmitter


def parity(bits, taps, width):
    """Remainder of bits(D) D^width mod g(D), g = D^width + sum D^taps, inverted"""
    r = [0]*width
    for b in list(bits):
        fb = r[0] ^ int(b)
        r = r[1:] + [0]
        for t in taps:
            r[width - 1 - t] ^= fb
    return [v ^ 1 for v in r]

def conv(u):
    u = [0, 0, 0, 0] + [int(b) for b in u]
    out = []
    for k in range(4, len(u)):
        out += [u[k] ^ u[k-3] ^ u[k-4], u[k] ^ u[k-1] ^ u[k-3] ^ u[k-4]]
    return out

def sch_bits(ncc, bcc, fn):
    t1 = fn // (26*51); t2 = fn % 26; t3 = fn % 51; t3p = (t3 - 1)//10
    d = [0]*25
    put = lambda at, v, n: [d.__setitem__(at + i, (v >> i) & 1) for i in range(n)]
    put(0, t1 >> 9, 2); put(2, bcc, 3); put(5, ncc, 3); put(8, (t1 >> 1) & 255, 8)
    put(16, t3p >> 1, 2); put(18, t2, 5); put(23, t1 & 1, 1); put(24, t3p & 1, 1)
    return conv(d + parity(d, [8, 6, 5, 4, 2, 0], 10) + [0]*4)

def xcch_coded(octets):
    d = [(o >> m) & 1 for o in octets for m in range(8)]
    # g = (D^23+1)(D^17+D^3+1)
    return conv(d + parity(d, [26, 23, 17, 3, 0], 40) + [0]*4)

def xcch_bursts(octets):
    c = xcch_coded(octets)
    i = [[0]*114 for _ in range(4)]
    for k in range(456):
        i[k % 4][2*((49*k) % 57) + (k % 8)//4] = c[k]
    return [b[:57] + [1, 1] + b[57:] for b in i]

class TchFs:
    """Speech frames to bursts, block diagonal: frames(list of 260-bit d) -> list of 116-bit bursts (len 4*(n+1))"""
    @staticmethod
    def coded(d):
        p = parity(d[:50], [1, 0], 3)
        u = [0]*189
        for k in range(91):
            u[k] = d[2*k]; u[184 - k] = d[2*k + 1]
        u[91:94] = p
        return conv(u) + list(d[182:260])
    def bursts(self, frames):
        n = len(frames)
        out = [[0]*116 for _ in range(4*n + 4)]
        for m, d in enumerate(frames):
            c = self.coded(d)
            assert len(c) == 456
            for k in range(456):
                B = 4*m + (k % 8)
                j = 2*((49*k) % 57) + (k % 8)//4
                out[B][j if j < 57 else j + 2] = c[k]
        return out

def nb(enc, tsc):
    return [0, 0, 0] + list(enc[:58]) + list(tsc) + list(enc[58:]) + [0, 0, 0]

def sb(enc, train):
    return [0, 0, 0] + list(enc[:39]) + list(train) + list(enc[39:]) + [0, 0, 0]

def modulate(frames, sps=4, over=4, slots="equal"):
    """frames: lists of 8 bursts (148 bits each, or None: the carrier on, a dummy of ones). GMSK BT 0.3 of the differentially
    encoded bit stream, one continuous phase, guard periods 1s; returns complex samples at sps a symbol"""
    fs = sps*over
    nsym = 1250*len(frames)
    stream = np.ones(nsym*fs)         # alpha(t) as impulses placed at each bit's own instant
    imp = np.zeros(nsym*fs + 16*fs)
    start = {"equal": [625*i/4 for i in range(8)], "integer": [0, 157, 313, 469, 625, 782, 938, 1094]}[slots]
    edges = start + [1250]
    for f, bursts in enumerate(frames):
        for tn in range(8):
            b = bursts[tn]
            length = edges[tn + 1] - edges[tn]
            n = int(np.floor(length))
            bits = list(b) if b is not None else [1]*148
            bits = bits + [1]*(n - 148)
            prev = 1
            for i, d in enumerate(bits):
                a = 1 - 2*(d ^ prev); prev = d
                pos = int(round((1250*f + start[tn] + i)*fs))
                imp[pos + 8*fs] += a
            # the fraction of a symbol a 156.25-symbol slot leaves is a gap in the impulses
    delta = np.sqrt(np.log(2))/(2*np.pi*0.3)
    t = np.arange(-4*fs, 4*fs + 1)/fs
    h = np.exp(-t**2/(2*delta**2))/(np.sqrt(2*np.pi)*delta)/fs
    rect = np.ones(fs)/fs
    g = np.convolve(h, rect)*fs           # frequency pulse g(t), area 1 symbol
    g /= g.sum()
    freq = np.convolve(imp, g, mode="same")
    phase = np.pi/2*np.cumsum(freq)
    x = np.exp(1j*phase)[8*fs:8*fs + nsym*fs]
    return x[::over].astype(np.complex64)

def downlink(rng, frames, slots="equal", bcc=5, fn0=26*51*7 + 51*3, traffic=2):
    """`frames` TDMA frames from frame number fn0: timeslot 0's 51-multiframe (FCCH, SCH, control blocks), a TCH/FS on
    timeslot `traffic` (from the first block boundary on), random bursts elsewhere: (bursts, blocks, speech)"""
    tsc, train = bits(TSC[bcc]), bits(TRAIN)
    speech = [rng.integers(0, 2, 260).tolist() for _ in range(frames//4)]
    tch, n, started = TchFs().bursts(speech), 0, False
    out, blocks, cur = [], [], None
    for F in range(frames):
        fn = fn0 + F
        t3, t26 = fn % 51, fn % 26
        s = [nb(rng.integers(0, 2, 116).tolist(), tsc) for _ in range(8)]
        if t3 % 10 == 1:
            s[0] = sb(sch_bits(2, bcc, fn), train)
        elif t3 % 10 == 0 and t3 < 50:
            s[0] = [0]*148                                  # frequency correction burst
        elif t3 == 50:
            s[0] = None
        else:
            rel = (t3 - 2) % 10
            if rel in (0, 4):
                octets = bytes(rng.integers(0, 256, 23).astype(np.uint8))
                cur = xcch_bursts(list(octets))
                if F + 3 < frames:
                    blocks.append(octets)
            s[0] = nb(cur[rel % 4], tsc) if cur is not None else None
        if t26 not in (12, 25):
            started |= t26 in (0, 13)
            if started:
                s[traffic] = nb(tch[n], tsc)
                n += 1
        out.append(s)
    return out, blocks, speech[:max(n//4 - 1, 0)] # (those whose eight bursts are all sent)

def capture(rng, frames, slots="equal", snr=15.0, cfo=1500.0, lead=3000):
    x = modulate(frames, slots=slots)
    x = np.concatenate((np.zeros(lead), x*np.exp(2j*np.pi*cfo*np.arange(len(x))/FS + 0.4j), np.zeros(2000)))
    noise = rng.normal(size=len(x)) + 1j*rng.normal(size=len(x))
    return (x + noise*np.sqrt(0.5*SPS*10**(-snr/10))).astype(np.complex64)

def receive(profile, x, block):
    rx, msgs, at = profile.rx(), [], 0
    for blk in rp.source.Memory(x, Fs=FS)(block):
        blk + rx
        msgs += rx.take_messages()
    return msgs + rx.take_messages()

def sch_fn(f):
    t1 = f["t1h"]*512 + f["t1m"]*2 + f["t1l"]
    t3 = 10*(f["t3h"]*2 + f["t3l"]) + 1
    return 51*((t3 - f["t2"]) % 26) + t3 + 51*26*t1

# ---- the receivers

@pytest.mark.parametrize("slots, snr, cfo", [("equal", 8.0, 2500.0), ("integer", 15.0, -3000.0)])
def test_downlink_sch_and_control_blocks(rng, slots, snr, cfo):
    frames, blocks, _ = downlink(rng, 55, slots)
    msgs = receive(rp.profile.load("gsm/downlink"), capture(rng, frames, slots, snr, cfo), 7001)
    sch = [m for m in msgs if m.kind == "sch" and m.crc_ok]
    assert [sch_fn(m.fields) for m in sch] == [26*51*7 + 51*3 + k for k in (1, 11, 21, 31, 41, 52)]
    assert {(m.fields["ncc"], m.fields["bcc"]) for m in sch} == {(2, 5)}
    got = [bytes(m.fields["l2"]) for m in msgs if m.kind == "block" and m.crc_ok]
    assert got == blocks and len(blocks) >= 9

def _speech(m):
    c = [(m.fields["class1a"] >> (49 - i)) & 1 for i in range(50)]
    return c + np.unpackbits(np.frombuffer(m.payload, np.uint8))[:210].tolist()

@pytest.mark.parametrize("slots", ["equal", "integer"])
def test_traffic_channel_on_its_timeslot(rng, slots):
    fn0 = 26*51*7 + 51*3
    frames, _, speech = downlink(rng, 110, slots, fn0=fn0)
    p = rp.profile.load("gsm/tch_fs", timeslot=2, phase26=(fn0 + 1) % 26, slots=slots)
    msgs = receive(p, capture(rng, frames, slots), 20011)
    got = [m for m in msgs if m.kind == "speech" and m.crc_ok]
    first = speech.index(_speech(got[0])) # (reading starts at the multiframe after the first synchronization burst)
    n = len(speech) - first
    assert n >= 12 and [_speech(m) for m in got[:n]] == speech[first:]

def test_output_does_not_depend_on_the_blocks(rng):
    """Empty blocks, single samples, and blocks that cut bursts anywhere give what one block does"""
    frames, blocks, _ = downlink(rng, 12)
    x = capture(rng, frames, lead=500)
    whole = receive(rp.profile.load("gsm/downlink"), x, len(x))
    rx, msgs = rp.profile.load("gsm/downlink").rx(), []
    cuts = [0, 0] + list(range(900, 930)) + [930, 930] + sorted(rng.integers(931, len(x), 60).tolist()) + [len(x)]
    stream = None
    for i, (u, v) in enumerate(zip([0] + cuts, cuts)):
        d = rp.Data(x[u:v], Fs=FS, stream=stream, flush=(i == len(cuts) - 1))
        stream = d.stream
        d + rx
        msgs += rx.take_messages()
    key = lambda ms: [(m.kind, m.sample, m.crc_ok, m.payload, m.fields.get("l2")) for m in ms]
    assert key(msgs) == key(whole) and [bytes(m.fields["l2"]) for m in msgs if m.kind == "block" and m.crc_ok] == blocks

# ---- the pieces

def test_block_diagonal_interleaving_is_forney_and_block(rng):
    """TS 45.003 3.1.3: bit k of block n in burst 4n + (k mod 8), position 2((49 k) mod 57) + ((k mod 8) div 4); the
    definitions (a block interleaver of four bursts, then a Forney interleaver delaying positions by a block) place the
    same bits there"""
    blocks = rng.integers(0, 2, (6, 456))
    want = np.zeros((6*4 + 4, 116), int)
    for n in range(6):
        for k in range(456):
            j = 2*((49*k) % 57) + (k % 8)//4
            want[4*n + k % 8, j if j < 57 else j + 2] = blocks[n, k]
    block, forney = rp.code.load("interleave/block/gsm/burst4"), rp.code.load("interleave/forney/gsm/tch_fs")
    coded = np.concatenate((blocks, np.zeros((6, 8), int)), axis=1).reshape(-1).astype(bool)
    state = {}
    sent = forney.encoder.encode(block.encoder.encode(coded), state=state).reshape(6, 4, 116).astype(int)
    assert np.array_equal(sent.reshape(24, 116), want[:24])
    back = forney.decoder.decode(sent.reshape(-1).astype(bool), state={})
    assert np.array_equal(block.decoder.decode(back).reshape(5, 464)[:, :456], blocks[:5])
