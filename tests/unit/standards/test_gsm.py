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
    got = [bytes(m.payload) for m in msgs if m.kind == "block" and m.crc_ok]
    assert got == blocks and len(blocks) >= 9

def _speech(m):
    c = [(m.fields["class1a"] >> (49 - i)) & 1 for i in range(50)]
    return c + np.unpackbits(np.frombuffer(m.payload, np.uint8))[:210].tolist()

@pytest.mark.parametrize("slots, start", [("equal", 0), ("integer", 9), ("equal", 20)])
def test_traffic_channel_on_its_timeslot(rng, slots, start):
    """The frame number from the SCH (T2), counted on: reading starts at a block's first frame wherever the capture does"""
    fn0 = 26*51*7 + 51*3 + start
    frames, _, speech = downlink(rng, 110, slots, fn0=fn0)
    p = rp.profile.load("gsm/tch_fs", timeslot=2, slots=slots)
    msgs = receive(p, capture(rng, frames, slots), 20011)
    got = [m for m in msgs if m.kind == "speech" and m.crc_ok]
    first = speech.index(_speech(got[0])) # (reading starts at the first block after the first SCH decoded)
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
    key = lambda ms: [(m.kind, m.sample, m.crc_ok, m.payload) for m in ms]
    assert key(msgs) == key(whole) and [bytes(m.payload) for m in msgs if m.kind == "block" and m.crc_ok] == blocks

# ---- the base station

# TS 45.002 5.2.6: the dummy burst's mixed bits, BN3 to BN144
MIXED = ("1111101101110110000010100100111000001001000100000001111100011100010111000101110001010111010010100011001100111001"
         "111010011111000100101111101010")

def c0_bursts(frames, fn0, bcc, ncc, blocks):
    """The broadcast carrier written from 45.002 6.5.1 and 7 (table 5, non-combined): timeslot 0's FCCH, SCH and
    BCCH/CCCH blocks in the 51-multiframe, a dummy burst in its idle frame and in every other timeslot"""
    dummy, tsc, train, q, cur, out = [0]*3 + bits(MIXED) + [0]*3, bits(TSC[bcc]), bits(TRAIN), list(blocks), None, []
    for F in range(frames):
        fn = fn0 + F
        t3 = fn % 51
        s = [dummy]*8
        if t3 % 10 == 1:
            s[0] = sb(sch_bits(ncc, bcc, fn), train)
        elif t3 % 10 == 0:
            s[0] = [0]*148 if t3 < 50 else dummy
        else:
            if (t3 - 2) % 10 in (0, 4):
                cur = xcch_bursts(list(q.pop(0)))
            s[0] = nb(cur[(t3 - 2) % 10 % 4], tsc)
        out.append(s)
    return out

def test_a_base_station_sends_its_broadcast_carrier(rng):
    """gsm/downlink's transmitter against the one written here: every timeslot of every frame (the modulators' first
    two symbols aside), a continuous GMSK 2 symbols behind (its pulse starts at its symbol); received again; and one call
    gives what several do"""
    fn0, bcc, ncc, frames = 26*51*7 + 51*3 + 40, 5, 2, 70
    starts = lambda a, b: sum((fn0 + k) % 51 % 10 in (2, 6) for k in range(a, b)) # (blocks that start in frames a to b)
    blocks = [bytes(rng.integers(0, 256, 23).astype(np.uint8)) for _ in range(starts(0, frames))]
    p = rp.profile.load("gsm/downlink", bcc=bcc, ncc=ncc, fn0=fn0)
    y = np.asarray(p.tx()({"ccch": blocks}, frames=frames, rate=1625e3/6).data)
    x = modulate(c0_bursts(frames, fn0, bcc, ncc, blocks), slots="integer")
    assert len(y) == len(x)
    lag = 2*SPS
    a, b = y[lag + 2*SPS:], x[2*SPS:len(x) - lag] # (the modulators start differently)
    a = a*np.exp(-1j*np.angle(np.vdot(b, a)))
    assert np.abs(a - b).max() < 2e-3 # (the reference's pulse is cut at 4 symbols)
    msgs = receive(rp.profile.load("gsm/downlink"), np.concatenate((np.zeros(3000, np.complex64), y)), 7001)
    sch = [m for m in msgs if m.kind == "sch" and m.crc_ok]
    assert [sch_fn(m.fields) - fn0 for m in sch] == [k for k in range(frames) if (fn0 + k) % 51 % 10 == 1]
    assert {(m.fields["ncc"], m.fields["bcc"]) for m in sch} == {(ncc, bcc)}
    got = [bytes(m.payload) for m in msgs if m.kind == "block" and m.crc_ok]
    assert len(got) >= 9 and got == blocks[:len(got)]
    tx, parts = p.tx(), []
    for n, given in [(1, blocks[:3]), (9, []), (0, blocks[3:5]), (30, []), (30, blocks[5:])]: # (drawn on when wanted)
        parts.append(np.asarray(tx({"ccch": given} if given else None, frames=n, rate=1625e3/6).data))
    assert np.array_equal(np.concatenate(parts), y)

def with_traffic(bursts, fn0, tn, speech, sacch, tsc):
    """A TCH/F on timeslot tn over c0_bursts: speech in frames 0-11 and 13-24 of the 26-multiframe from a block's first,
    the SACCH (45.002 table 1: B(12, 38, 64, 90) turned 13*tn frames) from its block's first, else the dummy left"""
    tch, sb_ = TchFs().bursts(speech), [x for b in sacch for x in xcch_bursts(list(b))]
    n = j = 0
    for F, s in enumerate(bursts):
        fn = fn0 + F
        t2 = fn % 26
        if t2 % 13 != 12 and (n or t2 % 13 % 4 == 0):
            s[tn] = nb(tch[n], tsc)
            n += 1
        elif t2 == 12 + 13*(tn % 2) and (j or fn % 104 == 12 + 13*tn):
            s[tn] = nb(sb_[j], tsc)
            j += 1
    return bursts

def test_a_base_station_sends_a_traffic_channel(rng):
    """gsm/tch_fs's transmitter: gsm/downlink's carrier with speech and the SACCH on timeslot 3, against the one written
    here; received again; one call or several"""
    fn0, bcc, ncc, tn, frames = 26*51*7 + 51*3 + 40, 5, 2, 3, 130
    starts = lambda a, b: sum((fn0 + k) % 51 % 10 in (2, 6) for k in range(a, b))
    blocks = [bytes(rng.integers(0, 256, 23).astype(np.uint8)) for _ in range(starts(0, frames))]
    speech = [rng.integers(0, 2, 260).tolist() for _ in range(frames//4 + 2)]
    sacch = [bytes(rng.integers(0, 256, 23).astype(np.uint8)) for _ in range(2)]
    p = rp.profile.load("gsm/tch_fs", bcc=bcc, ncc=ncc, fn0=fn0, timeslot=tn, slots="integer")
    as_sent = lambda d: {"fields": {"class1a": int("".join(map(str, d[:50])), 2)}, "payload": np.array(d[50:], bool)}
    data = {"ccch": blocks, "tch": [as_sent(d) for d in speech], "sacch": sacch} # (speech as the receiver gives it)
    y = np.asarray(p.tx()(data, frames=frames, rate=1625e3/6).data)
    x = modulate(with_traffic(c0_bursts(frames, fn0, bcc, ncc, blocks), fn0, tn, speech, sacch, bits(TSC[bcc])),
                 slots="integer")
    a, b = y[2*SPS + 2*SPS:], x[2*SPS:len(x) - 2*SPS]
    a = a*np.exp(-1j*np.angle(np.vdot(b, a)))
    assert len(y) == len(x) and np.abs(a - b).max() < 2e-3
    msgs = receive(rp.profile.load("gsm/tch_fs", timeslot=tn, slots="integer"),
                   np.concatenate((np.zeros(3000, np.complex64), y)), 20011)
    got = [_speech(m) for m in msgs if m.kind == "speech" and m.crc_ok]
    first = speech.index(got[0])
    assert len(got) >= 20 and got == speech[first:first + len(got)]
    assert [bytes(m.payload) for m in msgs if m.kind == "sacch" and m.crc_ok] == sacch[:1]
    again = [m for m in msgs if m.kind == "speech" and m.crc_ok] # (the receiver's messages, sent as they are)
    given = {**data, "tch": [as_sent(d) for d in speech[:first]] + again + [as_sent(d) for d in speech[first + len(got):]]}
    tx, parts = p.tx(), []
    for n, cut in [(1, slice(0, 3)), (40, slice(3, 3)), (0, slice(3, 20)), (89, slice(20, None))]:
        parts.append(np.asarray(tx({k: v[cut] for k, v in given.items()}, frames=n, rate=1625e3/6).data))
    assert np.array_equal(np.concatenate(parts), y)

def test_the_end_sends_every_block_it_began(rng):
    """Frames asked for that end partway through a block's bursts, then the end: frames go on until every block drawn is
    out, the last speech block's second half (block diagonal) with the first of a speech frame of zeros (\"idle\")"""
    tn, frames = 2, 130
    speech = [{"fields": {"class1a": int(rng.integers(0, 1 << 50))}, "payload": rng.integers(0, 2, 210).astype(bool)}
              for _ in range(40)]
    sacch = [bytes(rng.integers(0, 256, 23).astype(np.uint8)) for _ in range(2)]
    tx = rp.profile.load("gsm/tch_fs", timeslot=tn, slots="integer").tx()
    y = np.concatenate([np.asarray(tx({"tch": speech, "sacch": sacch}, frames=frames, rate=1625e3/6).data),
                        np.asarray(tx.flush().data)])
    drawn = len(speech) - len(tx.chains["tch"].queue)
    msgs = receive(rp.profile.load("gsm/tch_fs", timeslot=tn, slots="integer"),
                   np.concatenate((np.zeros(3000, np.complex64), y)), 20011)
    got = [np.unpackbits(np.frombuffer(bytes(m.payload), np.uint8))[:210].astype(bool) for m in msgs
           if m.kind == "speech" and m.crc_ok]
    assert len(got) == drawn - 1 and np.array_equal(got[-1], speech[drawn - 1]["payload"]) # (the first: before the SCH)
    assert [bytes(m.payload) for m in msgs if m.kind == "sacch" and m.crc_ok] == sacch[:2 - len(tx.chains["sacch"].queue)]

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
    block, forney = rp.code.load("interleave/block/gsm_burst4"), rp.code.load("interleave/forney/gsm_tch_fs")
    coded = np.concatenate((blocks, np.zeros((6, 8), int)), axis=1).reshape(-1).astype(bool)
    state = {}
    sent = forney.encoder.encode(block.encoder.encode(coded), state=state).reshape(6, 4, 116).astype(int)
    assert np.array_equal(sent.reshape(24, 116), want[:24])
    back = forney.decoder.decode(sent.reshape(-1).astype(bool), state={})
    assert np.array_equal(block.decoder.decode(back).reshape(5, 464)[:, :456], blocks[:5])

# ---- EGPRS MCS-5 downlink (TS 45.003 5.1.9.1, 45.004 3)

EDGE_TSC5 = None # (set below: table 5.2.3f, TSC 5)
L8 = {"111": 0, "011": 1, "010": 2, "000": 3, "001": 4, "101": 5, "100": 6, "110": 7} # TS 45.004 table 1

def crc_inverted(bits, taps, width):
    return parity(bits, taps, width)

def conv3(u, state):
    """Rate 1/3, K = 7: G4, G7, G5; state: the six bits before u (newest last)"""
    s = list(state) + list(u)
    out = []
    for k in range(6, len(s)):
        d = lambda i: s[k - i]
        out += [d(0) ^ d(2) ^ d(3) ^ d(5) ^ d(6), d(0) ^ d(1) ^ d(2) ^ d(3) ^ d(6), d(0) ^ d(1) ^ d(4) ^ d(6)]
    return out

def mcs5_block(header, data):
    """25 header bits and 450 data bits (puncturing P1) to the four bursts' 348 encrypted bits"""
    u2 = list(header) + parity(header, [6, 3, 0], 8)
    hc = conv3(u2, u2[-6:])
    hc.append(hc[98])
    dc = conv3(list(data) + parity(data, [11, 10, 8, 5, 4, 0], 12) + [0]*6, [0]*6)
    cut = ({2 + 9*j for j in range(154)} | {1388 + 3*j for j in range(6)}) - {47, 371, 695, 1019}
    dc = [b for k, b in enumerate(dc) if k not in cut]
    assert len(dc) == 1248
    # the data's interleaver: a 1392-bit block's, the header's positions removed and the rest renumbered
    where = []
    for k in range(1392):
        B, d = k % 4, k % 464
        j = 3*((2*((25*d) % 58)) + (d % 8)//4 + 2*(-1)**B*(d//232)) + k % 3
        where.append((B, j))
    kept = [(B, j) for B, j in where if not 156 <= j <= 191]
    rank = {p: r for r, p in enumerate(sorted(kept))}
    di = [0]*1248
    for k, p in enumerate(kept):
        di[rank[p]] = dc[k]
    hi = [0]*100
    for k in range(100):
        hi[25*(k % 4) + (17*k) % 25] = hc[k]
    usf, q = [0, 1]*18, [0]*8
    bursts = []
    for B in range(4):
        e = [None]*348
        for j in range(348):
            if j < 156: e[j] = di[312*B + j]
            elif j < 168: e[j] = hi[25*B + j - 156]
            elif j < 174: e[j] = usf[9*B + j - 168]
            elif j < 176: e[j] = q[2*B + j - 174]
            elif j < 179: e[j] = usf[9*B + j - 170]
            elif j < 192: e[j] = hi[25*B + j - 167]
            else: e[j] = di[312*B + j - 36]
        for a, b in [(142, 155), (144, 158), (145, 161), (147, 164), (148, 167), (150, 170), (151, 173), (176, 195),
                     (179, 196), (182, 198), (185, 199), (188, 201), (191, 202), (194, 204)]:
            e[a], e[b] = e[b], e[a]
        bursts.append(e)
    return bursts

def c0(sps):
    """The linearised GMSK pulse of TS 45.004 3.5, sampled sps a symbol over 0..5T, from its formulas"""
    from math import erfc, sqrt, pi, log
    fine = 64
    t = np.arange(0, 4*sps*fine + 1)/(sps*fine)
    Q = lambda v: 0.5*np.array([erfc(a/sqrt(2)) for a in v])
    g = (Q(2*pi*0.3*(t - 2.5)/sqrt(log(2))) - Q(2*pi*0.3*(t - 1.5)/sqrt(log(2))))/2
    G = np.concatenate(([0], np.cumsum((g[1:] + g[:-1])/2)))/(sps*fine)
    n = sps*fine
    def S(i): # i: fine samples from 0
        if 0 <= i <= 4*n: return np.sin(pi*G[i])
        if 4*n < i <= 8*n: return np.sin(pi/2 - pi*G[i - 4*n])
        return 0.0
    return np.array([np.prod([S(s*fine + k*n) for k in range(4)]) for s in range(5*sps + 1)])

def modulate_8psk(frames, tn, bursts_by_frame, sps=4):
    """The 8PSK bursts of timeslot tn alone, {frame: encrypted bits and training}: y(t') = sum s_i c0(t' - iT + 2T), in
    this transmitter's time (symbol i's period centred where `modulate` centres bit i)"""
    h = c0(sps)
    x = np.zeros(1250*len(frames)*sps + 8*sps, complex)
    for F, bits in bursts_by_frame.items():
        s = np.array([np.exp(2j*np.pi*L8["".join(map(str, bits[3*i:3*i + 3]))]/8) for i in range(148)])
        s = s*np.exp(1j*3*np.pi/8*np.arange(148))
        imp = np.zeros(148*sps, complex)
        imp[::sps] = s
        y = np.convolve(imp, h)
        start = (1250*F*4 + 625*tn)*sps//4 - len(h)//2 # the pulse's middle on the symbol
        a = max(start, 0)
        x[a:start + len(y)] += y[a - start:]
    return x[:1250*len(frames)*sps].astype(np.complex64)

# TS 45.002 Table 5.2.3f, 8PSK training sequence code 5, by symbol
TSC8_5 = ("111 001 111 111 001 001 001 111 001 111 001 001 111 111 111 111 111 001 111 111 001 001 001 111 001 111")

def test_egprs_mcs5_header_and_data(rng):
    """Radio blocks on timeslot 3 among GMSK bursts: header and data of every block, each with its check"""
    frames_n, tn, fn0 = 110, 3, 26*51*7 + 51*3
    frames, _, _ = downlink(rng, frames_n, fn0=fn0, traffic=tn)
    tsc = [int(c) for c in TSC8_5.replace(" ", "")]
    blocks, sent, cur, m = {}, [], None, 0
    started = False
    for F in range(frames_n):
        fn = fn0 + F
        frames[F][tn] = None
        if fn % 13 == 12:
            continue
        started |= fn % 13 == 0
        if not started:
            continue
        if m % 4 == 0:
            header, data = rng.integers(0, 2, 25).tolist(), rng.integers(0, 2, 450).tolist()
            cur = mcs5_block(header, data)
            if F + 4 < frames_n:
                sent.append((header, data))
        e = cur[m % 4]
        blocks[F] = [1]*9 + e[:174] + tsc + e[174:] + [1]*9
        m += 1
    x = modulate(frames) # (timeslot 3 silent: the 8PSK bursts go in its place)
    for F in range(frames_n): # the carrier off where an 8PSK burst or nothing is
        a = (1250*F*4 + 625*tn)
        x[a:a + 625] = 0
    x = x + modulate_8psk(frames, tn, blocks)
    x = np.concatenate((np.zeros(3000), x*np.exp(2j*np.pi*1000*np.arange(len(x))/FS + 0.4j), np.zeros(2000)))
    x = (x + (rng.normal(size=len(x)) + 1j*rng.normal(size=len(x)))*np.sqrt(0.5*SPS*10**(-22/10))).astype(np.complex64)
    p = rp.profile.load("gsm/edge_mcs5", timeslot=tn)
    msgs = receive(p, x, 30011)
    got_h = [[(mm.fields["rlc_mac"] >> (24 - i)) & 1 for i in range(25)] for mm in msgs if mm.kind == "header" and mm.crc_ok]
    got_d = [np.unpackbits(np.frombuffer(mm.payload, np.uint8))[:450].tolist() for mm in msgs if mm.kind == "data" and mm.crc_ok]
    first = [h for h, _ in sent].index(got_h[0])
    n = len(sent) - first
    assert n >= 8 and got_h[:n] == [h for h, _ in sent[first:]] and got_d[:n] == [d for _, d in sent[first:]]

def test_uep_tail_biting(rng):
    c = rp.code.load("block/uep/gsm_mcs5_header")
    u = rng.integers(0, 2, 5*33).astype(bool)
    w = c.encoder.encode(u)
    assert (c.encoder.num, c.encoder.den) == (33, 1392) and np.array_equal(c.decoder.decode(w), u)
    assert w[:99].astype(int).tolist() == conv3(u[:33].astype(int).tolist(), u[27:33].astype(int).tolist())

@pytest.mark.parametrize("name, taps, width", [("crc8_gsm_edge", [6, 3, 0], 8), ("crc12_gsm_edge", [11, 10, 8, 5, 4, 0], 12)])
def test_egprs_checks_are_the_polynomials(name, taps, width):
    """The definitions' check values are not published ones: against this file's long division"""
    msg = [int(b) for b in np.unpackbits(np.frombuffer(b"123456789", np.uint8))]
    assert rp.link.load(f"crc/{name}").encoder.compute(b"123456789") == int("".join(map(str, parity(msg, taps, width))), 2)
