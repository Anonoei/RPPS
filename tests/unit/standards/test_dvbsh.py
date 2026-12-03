"""DVB-SH (EN 302 583): the 3GPP2 turbo code and interleavers, the time interleaver, and the TDM and OFDM profiles,
against a transmitter written here from the clauses (the tables typed again, not read from the definitions)"""
import functools

import numpy as np
import pytest

import rpps as rp

# ---- 5.3: the turbo code

LOOKUP = {1146: (6, [3, 27, 15, 13, 29, 5, 1, 31, 3, 9, 15, 31, 17, 5, 39, 1, 19, 27, 15, 13, 45, 5, 33, 15, 13, 9, 15,
                     31, 17, 5, 15, 33]),
          12282: (9, [13, 335, 87, 15, 15, 1, 333, 11, 13, 1, 121, 155, 1, 175, 421, 5, 509, 215, 47, 425, 295, 229, 427,
                      83, 409, 387, 193, 57, 501, 313, 489, 391])}

# Tables 5.2 and 5.3: per Punct_Pat_ID the data periods and the six tail periods, counts of X Y0 Y1 X' Y'0 Y'1; and 5.7
PATTERNS = {
    0: ("111011", "311000 311000 311000 000311 000311 000311", 247, 61440),
    1: ("101011 111011 111001 111011", "311000 311000 211000 000211 000211 000311", 245, 55296),
    4: ("110010", "210000 210000 210000 000210 000210 000210", 185, 36864),
    10: ("100000 100000 100000 101001", "100000 101000 101000 000100 000101 000101", 125, 18432)}

@functools.cache
def addresses(n_in):
    """5.3.3, steps 1-9, one counter value at a time"""
    n, table = LOOKUP[n_in]
    assert n_in <= 1 << (n + 5) and n_in > 1 << (n + 4)
    out = []
    for c in range(1 << (n + 5)):
        msb = ((c >> 5) + 1) & ((1 << n) - 1)
        lsb = (msb*table[c & 31]) & ((1 << n) - 1)
        a = (int(f"{c & 31:05b}"[::-1], 2) << n) | lsb
        if a < n_in:
            out.append(a)
    return np.array(out)

def constituent(bits):
    """Figure 5.7: (X, Y0, Y1) of every bit time, the three tail times included. Registers d1 d2 d3, feedback d(D) =
    1 + D^2 + D^3, Y0 of 1 + D + D^3, Y1 of 1 + D + D^2 + D^3"""
    d1 = d2 = d3 = 0
    out = []
    for t in range(len(bits) + 3):
        fed = d2 ^ d3
        x = int(bits[t]) if t < len(bits) else fed # (termination: the switch down)
        a = x ^ fed
        out.append((x, a ^ d1 ^ d3, a ^ d1 ^ d2 ^ d3))
        d1, d2, d3 = a, d1, d2
    assert (d1, d2, d3) == (0, 0, 0)
    return out

@functools.cache
def puncturing(length, pattern):
    """The (bit time, which of the six) of every bit sent, the tail times after the data's `length`"""
    data, tail, mult, n_out = PATTERNS[pattern]
    data, tail = data.split(), tail.split()
    times, which = [], []
    for t in range(length + 6):
        counts = data[t % len(data)] if t < length else tail[t - length]
        sent = [j for j in range(6) for _ in range(int(counts[j]))]
        times += [t]*len(sent)
        which += sent
    return np.array(times), np.array(which)

def turbo(bits, pattern):
    a, b = constituent(bits), constituent(bits[addresses(len(bits))])
    n = len(bits)
    # The data's bit times, then three tail times of the first constituent beside three of the second
    six = np.array([(*a[t], *b[t]) for t in range(n)] + [(*a[n + t % 3], *b[n + t % 3]) for t in range(6)], bool)
    out = six[puncturing(n, pattern)]
    assert len(out) == (n + 6)*{0: 5, 1: 4.5, 4: 3, 10: 1.5}[pattern] # = n_out for 12282 bits
    return out

def channel_word(bits, pattern):
    """5.4.2: the bit-wise interleaver, and for payload words the last 2 of every 128 bits not sent"""
    word = turbo(bits, pattern)
    if len(bits) == 1146:
        return word[(73*np.arange(5760)) % 5760]
    _, _, mult, n = PATTERNS[pattern]
    assert len(word) == n
    mixed = word[(mult*np.arange(n)) % n]
    return mixed[np.arange(n) % 128 < 126]

@pytest.mark.parametrize("length", [1146, 12282])
def test_the_turbo_interleaver(length):
    got = rp.code.load("interleave/block/3gpp2_turbo", length=length).encoder.src
    np.testing.assert_array_equal(got, addresses(length))

@pytest.mark.parametrize("pattern", [0, 1, 4, 10])
def test_payload_words(rng, pattern):
    code = rp.code.load("block/turbo/dvbsh", pattern=pattern)
    u = rng.integers(0, 2, 12282).astype(bool)
    sent = (rp.Data(u) * code).bits()
    np.testing.assert_array_equal(sent, channel_word(u, pattern))
    # QPSK at 1 dB above what the rate needs in the limit, or more
    sigma = {0: 1.3, 1: 1.2, 4: 0.9, 10: 0.55}[pattern]
    llr = (2/sigma**2)*((1 - 2.0*sent) + sigma*rng.normal(size=len(sent)))
    got = rp.base.Mod(llr.astype(np.float32), dt=rp.dtype.LLR, rep=rp.Rep.CHANNEL) / code
    assert np.array_equal(got.bits(), u) and got.failed is None

def test_every_patterns_word_is_the_tables_size():
    sizes = [60480, 54432, 48384, 42336, 36288, 36288, 30240, 30240, 24192, 24192, 18144, 18144] # table 5.8
    for p, n in enumerate(sizes):
        assert rp.code.load("block/turbo/dvbsh", pattern=p).encoder.den == n

def test_the_signalling_word(rng):
    code = rp.code.load("block/turbo/dvbsh_signalling")
    u = rng.integers(0, 2, 1146).astype(bool)
    sent = (rp.Data(u) * code).bits()
    np.testing.assert_array_equal(sent, channel_word(u, 0))
    llr = 3.0*((1 - 2.0*sent) + 0.9*rng.normal(size=len(sent)))
    got = rp.base.Mod(llr.astype(np.float32), dt=rp.dtype.LLR, rep=rp.Rep.CHANNEL) / code
    assert np.array_equal(got.bits(), u)

# ---- 5.4.3: the time interleaver

def tap_delays(cm, late, slices, distance, increment, data_cus):
    """TS 102 584 figure 7.12: L(0) .. L(47), in each branch's own interleaving units"""
    taps = [None]*48
    for j in range(late):
        taps[j] = j*cm
    if late < 48:
        late_slices = 1 if late else 0
        count = slices - late_slices
        per = (48 - late)//count
        for s in range(count):
            for t in range(per):
                taps[late + s*per + t] = (late_slices + s)*(data_cus//3)*distance + t*cm*increment
    return taps

def delays_of(**kw):
    code = rp.code.load("interleave/forney/dvbsh", **kw).encoder
    return [max(code.delays) - d for d in code.delays] # the deinterleaver's

@pytest.mark.parametrize("profile,largest", [
    ((8, 48, 1, 0, 0, 816), 376), ((16, 0, 1, 0, 40, 420), 30080), ((8, 0, 1, 0, 40, 816), 15040)])
def test_the_guidelines_transit_delays(profile, largest):
    """TS 102 584 7.2.3.3.4.2, examples 1 and 2"""
    keys = ("common_multiplier", "late_taps", "slices", "slice_distance", "non_late_increment", "data_cus")
    got = delays_of(**dict(zip(keys, profile)))
    assert max(got) == largest and got == tap_delays(*profile)

@pytest.mark.parametrize("profile", [(5, 48, 1, 0, 0, 816), (40, 0, 12, 4, 2, 816), (20, 24, 9, 10, 12, 810),
                                     (10, 24, 2, 1, 4, 420)])
def test_tap_delays(profile):
    keys = ("common_multiplier", "late_taps", "slices", "slice_distance", "non_late_increment", "data_cus")
    assert delays_of(**dict(zip(keys, profile))) == tap_delays(*profile)

def interleave(bits, deinterleaved):
    """The transmitter: unit n goes through branch n % 48, which holds it max(L) - L(j) of the branch's units"""
    units = bits.reshape(-1, 126)
    out = np.zeros_like(units)
    top = max(deinterleaved)
    for j in range(48):
        d = top - deinterleaved[j]
        mine = units[j::48]
        out[j::48][d:] = mine[:len(mine) - d]
    return out.reshape(-1)

# ---- 5.1, 5.2: EFRAMEs

def bits_of(value, n):
    return np.array([(value >> (n - 1 - i)) & 1 for i in range(n)], bool)

def crc16(bits):
    r = 0xFFFF
    for b in bits:
        r = ((r << 1) & 0xFFFF) ^ (0x1021 if ((r >> 15) ^ int(b)) & 1 else 0)
    return bits_of(r, 16)

def prbs(n):
    """5.2.2: 1 + X^14 + X^15 loaded with 100101010000000"""
    reg = [int(c) for c in "100101010000000"]
    out = np.zeros(n, bool)
    for i in range(n):
        b = reg[13] ^ reg[14]
        out[i] = b
        reg = [b] + reg[:-1]
    return out

SCRAMBLE = prbs(12282)

def eframe(rng, k):
    """(the scrambled EFRAME, its transport packets less the sync byte)"""
    packets = [bytes([0x01, k % 251, 0x10 | i]) + rng.bytes(184) for i in range(8)]
    field = []
    for p in packets:
        b = np.unpackbits(np.frombuffer(p, np.uint8)).astype(bool)
        field += [b, crc16(b)]
    field = np.concatenate(field)
    head = np.concatenate([bits_of(v, n) for v, n in ((3, 2), (1504, 16), (len(field), 16), (0x47, 8), (0, 32),
                                                      (0, 14), (k % 1024, 10))])
    frame = np.concatenate((head, crc16(head), field, np.zeros(12282 - 114 - len(field), bool)))
    return frame ^ SCRAMBLE, packets

# ---- 5.6: TDM

def gold(n, code=0):
    """5.6.4.3: R(i) = 2 z(i + 131072) + z(i), z of the Gold code `code`"""
    need = n + 131072
    x = np.zeros(need + code + 18, np.int8)
    y = np.ones(need + 18, np.int8)
    x[0] = 1
    for i in range(need + code):
        x[i + 18] = x[i + 7] ^ x[i]
    for i in range(need):
        y[i + 18] = y[i + 10] ^ y[i + 7] ^ y[i + 5] ^ y[i]
    z = x[code:code + len(y)] ^ y
    return 2*z[131072:131072 + n] + z[:n]

SOF = bytes.fromhex("F3484536B855DF1B6FD32468F368BC5A6CD02627074CB0A41197970508F31EDDACCF9E4F")

def tdm(rng, frames, frame_cus=24, pattern=10, cm=1):
    """(QPSK symbols of `frames` SH frames, the transport packets in order, the signalling field's bits)"""
    codeword = {10: 9, 4: 18}[pattern]
    words = (frame_cus - 3)//codeword
    data_cus = words*codeword
    sent, packets = [], []
    for k in range(frames*words):
        f, p = eframe(rng, k)
        sent.append(channel_word(f, pattern))
        packets += p
    data = interleave(np.concatenate(sent), tap_delays(cm, 48, 1, 0, 0, data_cus))
    fields = np.concatenate([bits_of(v, n) for v, n in ((0, 8), (0, 8), (frame_cus, 12), (pattern, 4), (cm, 6), (48, 6),
                                                        (1, 6), (0, 8), (0, 6), (0, 32))])
    signalling = np.concatenate((fields, crc16(fields), np.zeros(1146 - 112, bool)))
    header = np.concatenate((np.unpackbits(np.frombuffer(SOF, np.uint8)).astype(bool), channel_word(signalling, 0)))
    padding = prbs((frame_cus - 3 - data_cus)*2016)
    slots = frame_cus//2
    turn = np.exp(0.5j*np.pi*gold(2176))
    out = []
    for f in range(frames):
        bits = np.concatenate((header, data[f*data_cus*2016:(f + 1)*data_cus*2016], padding))
        assert len(bits) == frame_cus*2016
        s = ((1 - 2.0*bits[0::2]) + 1j*(1 - 2.0*bits[1::2]))/np.sqrt(2) # figure 5.17: I the first bit
        for k in range(slots):
            pilot = np.full(80, (1 + 1j)/np.sqrt(2))
            half = s[k*2016:(k + 1)*2016]
            out.append(np.concatenate((pilot, half[:1008], pilot, half[1008:]))*turn)
    return np.concatenate(out), packets, signalling

def run(p, x, sizes, **meta):
    """{branch: its output joined} of a profile over x cut into blocks"""
    rx, stream, got, at = p.rx(), None, {}, 0
    for k, n in enumerate(sizes):
        d = rp.Data(x[at:at + n], stream=stream, flush=k == len(sizes) - 1, **meta)
        stream, at = d.stream, at + n
        for name, out in rx(d).items():
            got.setdefault(name, []).append(np.asarray(out.data))
    return {name: np.concatenate(v) for name, v in got.items()}

def packets_in(bits, packets):
    """How many of `packets` (in order, from some point) the output's 187-byte pieces are: all of them must be"""
    got = np.packbits(bits.astype(np.uint8)).tobytes()
    assert len(got) % 187 == 0
    got = [got[i:i + 187] for i in range(0, len(got), 187)]
    first = packets.index(got[0])
    assert got == packets[first:first + len(got)]
    return first, len(got)

@pytest.mark.kernels
@pytest.mark.parametrize("pattern, cm", [(10, 1), (4, 1)])
def test_tdm_profile(rng, pattern, cm):
    """The pattern and the time interleaver come from the signalling field: the profile is given neither"""
    frames, sps = 13, 2
    symbols, packets, signalling = tdm(rng, frames, pattern=pattern, cm=cm)
    per_frame = (24 - 3)//{10: 9, 4: 18}[pattern]*8 # transport packets
    shaped = np.asarray((rp.Data(symbols.astype(np.complex64), sps=1, flush=True)
                         + rp.wave.Shape(sps, rp.signal.filters.load("pulse/rrc/0p35"))).data)
    x = np.concatenate((np.zeros(777), shaped, np.zeros(2000)))
    x = x*np.exp(2j*np.pi*2.1e-4*np.arange(len(x)) + 0.7j)
    sd = np.sqrt(np.mean(np.abs(shaped)**2)*sps/10**(8/10)/2) # Es/N0 8 dB, rate 2/3
    x = (x + sd*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    def profile():
        return rp.profile.load("dvbsh/tdm", sps=sps, frame_cus=24)
    whole = run(profile(), x, [len(x)], Fs=2.0, sps=sps)
    # The interleaver's delay is 47*48 units: 7.8 frames of 288
    first, count = packets_in(whole["data"], packets)
    assert first <= per_frame and first + count >= (frames - 9)*per_frame and count >= 3*per_frame
    # Every frame's signalling field reads, and what follows its checked bits comes out
    assert np.array_equal(whole["signalling"], np.tile(signalling[112:], len(whole["signalling"])//1034))
    assert len(whole["signalling"]) >= (frames - 1)*1034
    sizes = [0, 5000, 1, 70001, 0] + [111111]*(len(x)//111111)
    sizes.append(len(x) - sum(sizes) if sum(sizes) < len(x) else 0)
    cut = run(profile(), x, sizes, Fs=2.0, sps=sps)
    for name in whole:
        np.testing.assert_array_equal(cut[name], whole[name])

@pytest.mark.kernels
def test_tdm_found(rng):
    """The modulation found at acquisition, the frame's length learned from the signalling field"""
    sps = 2
    symbols, packets, _ = tdm(rng, 14, pattern=10, cm=1)
    x = (rp.Data(symbols.astype(np.complex64), sps=1, flush=True) + rp.wave.Shape(sps, rp.signal.filters.load("pulse/rrc/0p35")))
    x = np.concatenate((np.zeros(777), np.asarray(x.data), np.zeros(2000)))
    x = (x + 0.1*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    rx = rp.profile.load("dvbsh/tdm_auto", sps=sps).rx()
    out = rx(rp.Data(x, Fs=2.0, sps=sps, flush=True))
    assert rx.found == {"modulation": "qpsk", "frame_cus": 24}
    data = np.concatenate([np.asarray(o["data"].data) for o in out if "data" in o])
    assert packets_in(data, packets) [1] >= 90

@pytest.mark.kernels
def test_tdm_found_8psk(rng):
    """8PSK, sent by the profile: found from its signalling field"""
    tx, packets = rp.profile.load("dvbsh/tdm", modulation="8psk", frame_cus=24, sps=2).tx(), 16*14
    fields = {"signalling": {"frame_width_cus": 24, "punct_pat_id": 10, "common_multiplier": 1, "late_taps": 48, "slices": 1}}
    payload = rng.integers(0, 2, packets*1496).astype(bool)
    frames = [{"signalling": b"", "data": part} for part in np.split(payload, 14)]
    for f in frames:
        f["signalling"] = np.zeros(1034, bool)
    x = np.concatenate([np.asarray(o.data) for o in (tx(frames, fields=[fields]*14, rate=1.0), tx.flush())])
    x = np.concatenate((np.zeros(500), x, np.zeros(2000)))
    x = (x + 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    rx = rp.profile.load("dvbsh/tdm_auto", sps=2).rx()
    out = rx(rp.Data(x, Fs=2.0, sps=2, flush=True))
    assert rx.found == {"modulation": "8psk", "frame_cus": 24}
    assert len(np.concatenate([np.asarray(o["data"].data) for o in out if "data" in o])) >= 40*1496

# ---- 5.7: OFDM, 1K

CONTINUAL_1K = [0, 48, 54, 87, 141, 156, 192, 201, 255, 279, 282, 333, 432, 450, 483, 525, 531, 618, 636, 714, 759, 765,
                786, 813, 852]
TPS_1K = [34, 209, 346, 413, 569, 688, 790]

def pilot_prbs(n):
    """5.7.4.2.2: X^11 + X^2 + 1 from all ones, the first bit out on the first carrier"""
    reg = [1]*11
    out = []
    for _ in range(n):
        out.append(reg[10])
        reg = [reg[8] ^ reg[10]] + reg[:-1]
    assert out[:13] == [1]*11 + [0, 0]
    return np.array(out)

def permutation_1k():
    """5.7.2: H(q), table 5.16"""
    row = [7, 5, 1, 8, 2, 6, 0, 3, 4] # R_i positions of R'_i bits 8 .. 0
    out, r = [], 0
    for i in range(1024):
        if i == 2:
            r = 1
        elif i > 2:
            r = (r >> 1) | (((r ^ (r >> 5)) & 1) << 8)
        h = (i % 2) << 9
        for j in range(9):
            h += ((r >> (8 - j)) & 1) << row[j]
        if h < 756:
            out.append(h)
    return np.array(out)

def tps_bits(symbol, pattern=4, cell_id=0, cm=1):
    """5.7.4.3: the 68 bits of the TPS block symbol `symbol` is in, 1K QPSK, guard 1/32 (16 frames of 68 symbols a SH
    frame), the interleaver with the common multiplier `cm` and all 48 taps late. s0, the reference, is 0"""
    frame = symbol//68 % 16
    number, superframe = frame % 4, frame//4
    config = [int(c) for c in f"{cm:06b}{48:06b}{1:06b}{0:08b}{0:06b}"] # table 5.38, B1 to B32
    B = [0] + config
    # Figure 5.36: the configuration's bits each frame of the super frame carries
    s34, s48 = [(1, 2), (11, 12), (17, 18), (27, 28)][number]
    if number == 0:
        code = f"{pattern:04b}"
    elif number == 2:
        code = "0000" # (no low priority stream)
    else:
        code = "".join(str(b) for b in B[7:11] ) if number == 1 else "".join(str(b) for b in B[23:27])
    s = [0]
    s += [int(c) for c in ("0011010111101110" if number % 2 == 0 else "1100101000010001")]
    s += [int(c) for c in "100101"] # 37 bits in use
    s += [number >> 1, number & 1]
    s += [0, 0] + [0, 0, 0]         # QPSK, no hierarchy
    s += [int(c) for c in code]
    s += [B[s34]]
    s += [superframe >> 1 if number % 2 == 0 else superframe & 1]
    s += [0, 0] + [1, 1]            # guard 1/32, 1K
    s += [int(c) for c in f"{(cell_id >> 8 if number % 2 == 0 else cell_id & 255) & 255:08b}"]
    s += B[s48:s48 + 5]
    s += [1]                        # DVB-SH
    assert len(s) == 54
    # BCH (67, 53): the remainder of s1..s53 x^14 by x^14 + x^9 + x^8 + x^6 + x^5 + x^4 + x^2 + x + 1
    remainder = 0
    for bit in s[1:] + [0]*14:
        remainder = remainder << 1 | bit
        if remainder >> 14:
            remainder ^= 1 << 14 | 1 << 9 | 1 << 8 | 1 << 6 | 1 << 5 | 1 << 4 | 1 << 2 | 1 << 1 | 1
    return s + [int(c) for c in f"{remainder:014b}"]

def stream(rng, frames, pattern):
    """(a stream's channel bits: `frames` SH frames of 45 turbo words and padding through the time interleaver, its
    transport packets)"""
    n_words = {4: 45}[pattern]
    sent, packets = [], []
    for f in range(frames):
        for k in range(n_words):
            e, p = eframe(rng, k)
            sent.append(channel_word(e, pattern))
            packets += p
        sent.append(prbs((816 - 810)*2016))
    return interleave(np.concatenate(sent), tap_delays(1, 48, 1, 0, 0, 816)), packets

def ofdm(rng, frames, pattern=4, signalled=False, alpha=None):
    """(samples of `frames` SH frames of 1K QPSK, guard 1/32; the transport packets). signalled: the TPS as the standard
    sends it, else random bits"""
    bits, packets = stream(rng, frames, pattern)
    if alpha is None: # QPSK
        cells = ((1 - 2.0*bits[0::2]) + 1j*(1 - 2.0*bits[1::2]))/np.sqrt(2)
    else: # 5.7.1.2, 5.7.3: y0 y1 the high priority stream's (the quadrant), y2 y3 the low priority's (figures 5.31-5.33)
        low, packets_lp = stream(rng, frames, pattern)
        packets = (packets, packets_lp)
        level = lambda q, inner: (1 - 2.0*q)*np.where(inner, alpha, alpha + 2)
        cells = level(bits[0::2], low[0::2].astype(bool)) + 1j*level(bits[1::2], low[1::2].astype(bool))
        cells /= np.sqrt(2*(alpha**2 + (alpha + 2)**2)/2)
    H = permutation_1k()
    w = pilot_prbs(853)
    tps = np.zeros(853)
    out = []
    for s in range(len(cells)//756):
        l = s % 68
        v = cells[756*s:756*(s + 1)]
        y = np.zeros(756, complex)
        if l % 2 == 0:
            y[H] = v
        else:
            y = v[H]
        c = np.zeros(853, complex)
        pilot = np.zeros(853, bool)
        pilot[np.arange(3*(l % 4), 853, 12)] = True
        pilot[CONTINUAL_1K] = True
        c[pilot] = (4/3)*2*(0.5 - w[pilot])
        flip = (1 - 2*tps_bits(s, pattern, cell_id=0x1234)[l]) if signalled else rng.choice((-1, 1))
        tps = 2*(0.5 - w) if l == 0 else tps*flip # (differential: the same bit on every TPS carrier)
        c[TPS_1K] = tps[TPS_1K]
        data = ~pilot
        data[TPS_1K] = False
        assert data.sum() == 756
        c[data] = y
        grid = np.zeros(1024, complex)
        grid[np.arange(-426, 427) % 1024] = c
        t = np.fft.ifft(grid)*np.sqrt(1024)
        out.append(np.concatenate((t[-32:], t)))
    return np.concatenate(out), packets

@pytest.mark.kernels
def test_ofdm_profile(rng):
    x, packets = ofdm(rng, 2)
    echo = x.copy()
    echo[7:] += 0.4j*x[:-7]
    echo = echo*np.exp(2j*np.pi*(2.3/1024)*np.arange(len(x)))
    sd = np.sqrt(np.mean(np.abs(echo)**2)/10**(12/10)/2)
    y = (echo + sd*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    p = rp.profile.load("dvbsh/ofdm", mode="1k", common_multiplier=1)
    got = run(p, y, [len(y)], Fs=64e6/7/8)
    first, count = packets_in(got["data"], packets)
    # The interleaver holds 47*48 units back, and whole SH frames come out: the first, of 45 words
    assert first == 0 and count == 45*8
    sizes = [0, 1000, 1, 0] + [300001]*(len(y)//300001)
    sizes.append(len(y) - sum(sizes) if sum(sizes) < len(y) else 0)
    p = rp.profile.load("dvbsh/ofdm", mode="1k", common_multiplier=1)
    np.testing.assert_array_equal(run(p, y, sizes, Fs=64e6/7/8)["data"], got["data"])

@pytest.mark.kernels
def test_ofdm_frame_start_from_the_tps(rng):
    """An input that begins inside a SH frame: the next one is found, where its first super frame says"""
    x, packets = ofdm(rng, 3, signalled=True)
    y = x[100*1056 + 321:]
    sd = np.sqrt(np.mean(np.abs(y)**2)/10**(12/10)/2)
    y = (y + sd*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))).astype(np.complex64)
    p = rp.profile.load("dvbsh/ofdm", mode="1k", common_multiplier=1, start="tps")
    got = run(p, y, [len(y)], Fs=64e6/7/8)["data"]
    # From the second SH frame: the interleaver starts there, so only its first frame of 45 words is whole
    assert packets_in(got, packets) == (45*8, 45*8)
    p = rp.profile.load("dvbsh/ofdm", mode="1k", common_multiplier=1, start="tps")
    sizes = [5000]*(len(y)//5000)
    np.testing.assert_array_equal(run(p, y, sizes + [len(y) - sum(sizes)], Fs=64e6/7/8)["data"], got)

@pytest.mark.parametrize("code", [0, 1, 137])
def test_the_scrambling_codes(code):
    """5.6.4.3: R(i) of the Gold code n, a PL slot of it"""
    s = rp.sequence.load("dvbs2_pl", n=code)
    np.testing.assert_array_equal(2*s.bits(2176, 131072) + s.bits(2176), gold(2176, code))

@pytest.mark.kernels
@pytest.mark.parametrize("alpha", [1, 4])
def test_ofdm_hierarchical(rng, alpha):
    """A high and a low priority stream in one 16QAM signal, each with its own interleaver, padding and code"""
    x, (high, low) = ofdm(rng, 2, alpha=alpha)
    sd = np.sqrt(np.mean(np.abs(x)**2)/10**(22/10)/2)
    y = (x + sd*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    p = rp.profile.load("dvbsh/ofdm", mode="1k", common_multiplier=1, hierarchy=str(alpha))
    got = run(p, y, [len(y)], Fs=64e6/7/8)
    # (the streams come out as their interleavers give them: past the first frame's words)
    assert all(first == 0 and count >= 45*8 for first, count in
               (packets_in(got["hp"], high), packets_in(got["lp"], low)))

@pytest.mark.kernels
def test_one_physical_service(rng):
    """EFRAMEs 10 to 14 of every SH frame, picked by their position counters"""
    x, packets = ofdm(rng, 2)
    y = (x + 0.05*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    p = rp.profile.load("dvbsh/ofdm", mode="1k", common_multiplier=1, service_first=10, service_count=5, multiplex=45)
    got = np.packbits(run(p, y, [len(y)], Fs=64e6/7/8)["data"].astype(np.uint8)).tobytes()
    assert got == b"".join(packets[8*10:8*15]) # (only the first SH frame's words are out of the interleaver)

def test_the_ship():
    """Annex A: a SH frame Initialization Packet with a service synchronization function of three services"""
    def field(v, n):
        return [(v >> (n - 1 - i)) & 1 for i in range(n)]
    services = [17, 8, 20]
    body = field(1, 1) + field(0, 8) + field(3, 10) + sum((field(v, 16) for v in services), []) + field(0, 1) + field(0, 4)
    function = field(8, 8) + field(2 + len(body)//8, 8) + body
    loop = field(0, 16) + field(len(function)//8, 8) + function
    packet = (field(0, 1) + field(1, 1) + field(1, 1) + field(0x15, 13) + field(0, 2) + field(1, 2) + field(7, 4)
              + field(0, 8) + field(0, 8) + field(321, 16) + field(1, 1) + field(0, 14) + field(1, 1) + field(5000, 24)
              + field(9000, 24) + field(0x12345678, 32) + field(len(loop)//8, 8) + loop + field(0xDEADBEEF, 32))
    packet = np.array(packet + [1]*(1496 - len(packet)), bool)
    fcs = rp.link.load("crc/crc16_ccitt_false").encoder.field(packet)
    link = rp.link.load("header/dvbsh_up")
    d = rp.Data(np.concatenate((packet, fcs)), flush=True)
    d/link
    (m,) = rp.base.control.of(d.stream).messages
    ship = m[2]["payload"]["ship"] # (the message's fields)
    assert ship["pointer"] == 321 and ship["crc_32"] == 0xDEADBEEF
    sync = ship["transmitters"][0]["functions"][0]["service_sync"]
    assert (sync["start_flag"], sync["position_index"], [s["eframes"] for s in sync["services"]]) == (1, 3, services)

def test_the_16qam_demultiplexer():
    """5.7.1.2: x0, x1, x2, x3 to b0, b2, b1, b3"""
    op = rp.code.load("interleave/block/dvbsh_demux_16qam")
    assert np.asarray(op.encoder.encode(np.arange(8))).tolist() == [0, 2, 1, 3, 4, 6, 5, 7]
