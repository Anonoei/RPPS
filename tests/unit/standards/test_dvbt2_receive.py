"""profiles dvbt2/base and dvbt2/auto against a DVB-T2 transmitter written here from EN 302 755: input processing, bit-interleaved coding
and modulation, L1 signalling, frame builder, pilots, OFDM and the P1 symbol. Shared with the receiver: the LDPC and BCH
encoders (their tables checked in test_dvbt2), the continual pilot, reserved tone and P1 tables (checked against the
text's cell counts and its P1 example)"""
from dataclasses import dataclass

import numpy as np
import pytest

import rpps as rp
from rpps import _config
from support.dvbt2 import FI, L1, l1_frame, sequence_h

def params(ref):
    obj = _config.read(_config.find("ofdm", ref))
    return {k: v["default"] for k, v in obj["params"].items()}

def bits(*fields):
    """(value, width) pairs, most significant bit first"""
    return np.array([(v >> i) & 1 for v, n in fields for i in range(n - 1, -1, -1)], dtype=bool)

def crc(data, poly, width, init, xorout=0):
    """Annex F: the shift register, the data's bits into its top"""
    r = init
    for b in data:
        top = ((r >> (width - 1)) & 1) ^ int(b)
        r = (r << 1) & ((1 << width) - 1)
        if top:
            r ^= poly
    return bits((r ^ xorout, width))

def prbs(n, state):
    """5.2.4: 1 + x^14 + x^15 from the register's 15 bits (stage 1 first)"""
    reg = [int(c) for c in state]
    out = np.zeros(n, bool)
    for i in range(n):
        b = reg[13] ^ reg[14]
        out[i] = b
        reg = [b] + reg[:-1]
    return out

CRC32 = dict(poly=0x04C11DB7, width=32, init=0xFFFFFFFF)

def signal_crc(b):
    return np.r_[b, crc(b, **CRC32)]

# ---- input processing (5.1)

def ts_packets(n, rng):
    p = rng.integers(0, 256, (n, 188)).astype(np.uint8)
    p[:, 0] = 0x47
    p[:, 1], p[:, 2] = 0, 33 # PID 33, no error flag
    return p

def bbframes(packets, kbch, count, hem):
    """`count` BBFRAMEs of kbch bits carrying the packets back to back (5.1.7, 5.1.8)"""
    stream, starts, previous = [], [], 0
    at = 0
    for p in packets:
        b = np.unpackbits(p).astype(bool)
        if hem:
            up = b[8:] # the sync byte removed
        else:
            up = np.r_[bits((previous, 8)), b[8:]] # CRC-8 of the packet before in the sync byte's place
            previous = int("".join("1" if x else "0" for x in crc(b[8:], 0xD5, 8, 0)), 2)
        starts.append(at)
        stream.append(up)
        at += len(up)
    stream = np.concatenate(stream)
    dfl = kbch - 80
    assert count*dfl <= len(stream)
    out = []
    for f in range(count):
        a = f*dfl
        syncd = next((s - a for s in starts if a <= s < a + dfl), 65535)
        matype = bits((3, 2), (1, 1), (1, 1), (0, 1), (0, 1), (0, 2), (0, 8)) # TS, single, CCM
        if hem:
            head = np.r_[matype, bits((0, 16), (dfl, 16), (0, 8), (syncd, 16))]
        else:
            head = np.r_[matype, bits((188*8, 16), (dfl, 16), (0x47, 8), (syncd, 16))]
        head = np.r_[head, crc(head, 0xD5, 8, 0, int(hem))]
        frame = np.r_[head, stream[a:a + dfl]]
        out.append(frame ^ prbs(kbch, "100101010000000"))
    return out

# ---- bit-interleaved coding and modulation (6)

TWIST = {("16qam", 16200): [0, 0, 0, 1, 7, 20, 20, 21], ("64qam", 16200): [0, 0, 0, 2, 2, 2, 3, 3, 3, 6, 7, 7]}
DEMUX = {("16qam", "other"): [7, 1, 4, 2, 5, 3, 6, 0], ("64qam", "other"): [11, 7, 3, 10, 6, 2, 9, 5, 1, 8, 4, 0],
         ("qpsk", "other"): None}
ETA = {"bpsk": 1, "qpsk": 2, "16qam": 4, "64qam": 6}
NORM = {"qpsk": 2, "16qam": 10, "64qam": 42}
ANGLE = {"qpsk": 29.0, "16qam": 16.8, "64qam": 8.6}

def fec_frame(frame, rate, modulation, rotated):
    """One BBFRAME as a FEC block of cells"""
    r = rate.replace("/", "_")
    word = np.asarray(rp.code.load(f"block/bch/dvbs2_short_{r}").encoder.encode(frame))
    k = len(word)
    ldpc = "dvbt2_16200_3_5" if rate == "3/5" else f"dvbs2_16200_{r}"
    word = np.asarray(rp.code.load(f"block/ldpc/{ldpc}").encoder.encode(word)).astype(bool)
    if modulation != "qpsk":
        q = (16200 - k)//360
        u = word.copy()
        for t in range(q):
            for s in range(360):
                u[k + 360*t + s] = word[k + q*s + t]
        tc = TWIST[modulation, 16200]
        nc = len(tc)
        nr = 16200//nc
        table = np.zeros((nr, nc), bool)
        for i in range(16200):
            c = i//nr
            table[(i + tc[c]) % nr, c] = u[i]
        v = table.reshape(-1)
        e = DEMUX[modulation, "other"] if rate != "3/5" else DEMUX[modulation, "other"]
        out = np.zeros_like(v).reshape(-1, len(e))
        for di in range(len(e)):
            out[:, e[di]] = v.reshape(-1, len(e))[:, di]
        word = out.reshape(-1)
    cells = mapped(word, modulation)
    if rotated:
        cells = cells*np.exp(1j*np.radians(ANGLE[modulation]))
        cells = cells.real + 1j*np.roll(cells.imag, 1)
    return cells

def mapped(word, modulation):
    """6.2.2, tables 14 and 15: the even bits of a cell word on I, the odd ones on Q, Gray from the far side"""
    if modulation == "bpsk":
        return 1.0 - 2.0*word
    eta = ETA[modulation]
    w = word.reshape(-1, eta).astype(int)
    half = eta//2
    def axis(b): # b[:, 0] the sign (1: negative), the rest Gray to the magnitude
        level = np.zeros(len(b), int)
        acc = np.zeros(len(b), int)
        for j in range(1, b.shape[1]):
            acc ^= b[:, j]
            level = 2*level + acc
        mag = 2**half - 1 - 2*level if half > 1 else np.ones(len(b), int)
        return (1 - 2*b[:, 0])*mag
    return (axis(w[:, 0::2]) + 1j*axis(w[:, 1::2]))/np.sqrt(NORM[modulation])

def cell_interleave(blocks, ti):
    """6.4 and 6.5: the FEC blocks of an Interleaving Frame cell interleaved, split into TI-blocks and time interleaved"""
    n = len(blocks[0])
    nd = int(np.ceil(np.log2(n)))
    taps = {11: (0, 3), 12: (0, 2), 13: (0, 1, 4, 6)}[nd]
    l0, r = [], 0
    for i in range(1 << nd):
        if i == 2:
            r = 1
        elif i > 2:
            top = 0
            for t in taps:
                top ^= (r >> t) & 1
            r = (r >> 1) | (top << (nd - 2))
        s = ((i % 2) << (nd - 1)) + (r if i >= 2 else 0)
        if s < n:
            l0.append(s)
    l0 = np.array(l0)
    shifts, k = [], 0
    while len(shifts) < len(blocks):
        p = int(format(k, f"0{nd}b")[::-1], 2)
        k += 1
        if p < n:
            shifts.append(p)
    if ti == 0: # no time interleaving: every block shifted by P(0), none interleaved in time
        out = []
        for block in blocks:
            d = np.zeros(n, complex)
            d[(l0 + shifts[0]) % n] = block
            out.append(d)
        return np.concatenate(out)
    small = len(blocks)//ti
    sizes = [small]*(ti - len(blocks) % ti) + [small + 1]*(len(blocks) % ti)
    out, at = [], 0
    for size in sizes:
        columns = []
        for j in range(size):
            d = np.zeros(n, complex)
            d[(l0 + shifts[j]) % n] = blocks[at + j]
            columns += list(d.reshape(5, n//5))
        at += size
        if size:
            out.append(np.stack(columns, axis=1).reshape(-1))
    return np.concatenate(out)

# ---- frame (7, 8, 9)

@dataclass
class Mode:
    fft: str = "2k"
    guard: str = "1/8"
    pp: int = 2
    symbols: int = 8
    extended: int = 0
    tones: int = 0
    modulation: str = "64qam"
    rate: str = "2/3"
    rotated: int = 1
    blocks: tuple = (4, 3, 4)
    ti: int = 2
    l1_mod: str = "16qam"
    scrambled: int = 1
    hem: int = 1
    sub_slices: int = 1
    plp: int = 5
    start: int = 37
    others: int = 0 # further pipes signalled ahead of the one read (PLP_IDs from 100, none mapped)
    pi: int = 1 # T2 frames an Interleaving Frame is carried in (blocks then count Interleaving Frames)

N = {"1k": 1024, "2k": 2048}
KU = {"1k": 853, "2k": 1705}
NP2 = {"1k": 16, "2k": 8}
CFC = {("2k", 2): 1309, ("2k", 4): 1415, ("1k", 1): 402} # table 50
NTR = {"1k": 10, "2k": 18}
DX = {1: (3, 4), 2: (6, 2), 3: (6, 4), 4: (12, 2)}
ASP = {1: 4/3, 2: 4/3, 3: 7/4, 4: 7/4}

def pilot_map(m):
    """Per symbol: the carriers' pilot amplitudes (0: none), reserved tones and data carriers (9.2, 9.3)"""
    p = params("dvbt2/frame")
    k, np2 = KU[m.fft], NP2[m.fft]
    ix = ["1k", "2k"].index(m.fft)
    dx, dy = DX[m.pp]
    lf = np2 + m.symbols
    fc = (m.guard, m.pp) in {("1/8", 2), ("1/8", 3), ("1/4", 1), ("1/16", 4)}
    kmod = 1632
    cps = {c % kmod for c in p["continual"][m.pp - 1][:p["groups"][m.pp - 1][ix]]}
    out = []
    for l in range(lf):
        amp, reserved = np.zeros(k), np.zeros(k, bool)
        u = np.arange(k)
        if l < np2:
            amp[u % 3 == 0] = np.sqrt(31)/5
            tones = p["p2tones"][ix]
            reserved[tones] = True
        elif fc and l == lf - 1:
            amp[(u % dx == 0) | (u == k - 1)] = ASP[m.pp]
            if m.tones:
                reserved[p["p2tones"][ix]] = True
        else:
            amp[sorted(cps)] = 4/3
            amp[u % (dx*dy) == dx*(l % dy)] = ASP[m.pp]
            amp[[0, k - 1]] = ASP[m.pp]
            if m.tones:
                reserved[np.array(p["datatones"][ix]) + dx*(l % dy)] = True
        amp[reserved] = 0
        out.append((amp, reserved, (amp == 0) & ~reserved))
    return out, fc

def l1_signalling(m, frame_idx, n_blocks):
    """(L1-pre cells, L1-post cells, L1-post cells a frame)"""
    np2 = NP2[m.fft]
    eta = ETA[m.l1_mod]
    cod = ["1/2", "3/5", "2/3", "3/4", "4/5", "5/6"].index(m.rate)
    other = [bits((100 + j, 8), (1, 3), (3, 5), (0, 1), (0, 3), (0, 8), (0, 8), (0, 3), (0, 3), (0, 1), (0, 2), (1, 10), (1, 8),
                  (1, 8), (0, 1), (0, 2), (0, 11), (1, 2), (0, 2)) for j in range(m.others)]
    conf = bits((m.sub_slices, 15), (1 + m.others, 8), (0, 4), (0, 8), (0, 3), (578000000, 32))
    conf = np.r_[conf, np.concatenate([np.zeros(0, bool), *other]), bits(
                (m.plp, 8), (2 if m.sub_slices > 1 else 1, 3), (3, 5), (0, 1), (0, 3), (0, 8), (0, 8), (cod, 3),
                (["qpsk", "16qam", "64qam", "256qam"].index(m.modulation), 3), (m.rotated, 1), (0, 2), (max(m.blocks), 10),
                (1, 8), (m.pi if m.pi > 1 else m.ti, 8), (int(m.pi > 1), 1), (0, 1), (0, 1), (0, 11), (2 if m.hem else 1, 2), (0, 1), (0, 1),
                (0, 2), (0, 30))]
    per = n_blocks*(16200//ETA[m.modulation])//(m.sub_slices*m.pi)
    dyn = np.r_[bits((frame_idx, 8), (per*1 if m.sub_slices > 1 else 0, 22), (0, 22), (0, 8), (0, 3), (0, 8)),
                np.concatenate([np.zeros(0, bool), *[bits((100 + j, 8), (0, 22), (0, 10), (0, 8)) for j in range(m.others)]]),
                bits((m.plp, 8), (m.start, 22), (n_blocks, 10), (0, 8), (0, 8))]
    info = np.r_[conf, dyn]
    k_sig = len(info) + 32 # one block
    post = signal_crc(info)
    if m.scrambled:
        post = post ^ prbs(k_sig, "100101010000000")
    temp = max(np2*eta - 1, int(np.floor(6/5*(7032 - k_sig))))
    post_temp = k_sig + 168 + 9000 - temp
    n_post = int(np.ceil(post_temp/(np2*eta)))*np2*eta
    n_punc = temp - (n_post - post_temp)
    word = l1_frame(post, k_sig, "1_2", 7032, 7200, *L1[m.l1_mod if eta >= 4 else "bpsk"], n_punc)
    assert len(word) == n_post
    if eta >= 4:
        nc = {4: 8, 6: 12}[eta]
        word = word.reshape(nc, -1).T.reshape(-1)
        e = DEMUX[m.l1_mod, "other"]
        out = np.zeros_like(word).reshape(-1, len(e))
        for di in range(len(e)):
            out[:, e[di]] = word.reshape(-1, len(e))[:, di]
        word = out.reshape(-1)
    post_cells = mapped(word, m.l1_mod)
    size = len(post_cells)
    guard = ["1/32", "1/16", "1/8", "1/4", "1/128", "19/128", "19/256"].index(m.guard)
    s2 = {"1k": 3, "2k": 0}[m.fft] << 1
    pre = bits((0, 8), (m.extended, 1), (0, 3), (s2, 4), (0, 1), (guard, 3), (2 if m.tones else 0, 4), # (PAPR: tone reservation)
               (["bpsk", "qpsk", "16qam", "64qam"].index(m.l1_mod), 4), (0, 2), (0, 2), (size, 18), (len(info), 18),
               (m.pp - 1, 4), (0, 8), (1, 16), (2, 16), (3, 16), (2, 8), (m.symbols, 12), (0, 3), (0, 1), (1, 3), (0, 3),
               (2, 4), (m.scrambled, 1), (0, 1), (0, 4))
    assert len(pre) == 168
    word = l1_frame(signal_crc(pre), 200, "1_4", 3072, 3240, *L1["pre"], 11488)
    return mapped(word, "bpsk"), post_cells

def frame_cells(m, frame_idx, plp_cells, n_blocks, rng):
    """Each symbol's data cells (8.3)"""
    np2 = NP2[m.fft]
    symbols, fc = pilot_map(m)
    counts = [int(s[2].sum()) for s in symbols]
    sym = [np.zeros(c, complex) for c in counts]
    pre, post = l1_signalling(m, frame_idx, n_blocks)
    d_pre, d_post = len(pre), len(post)
    for i, c in enumerate(pre):
        sym[i % np2][i//np2] = c
    for i, c in enumerate(post):
        sym[i % np2][d_pre//np2 + i//np2] = c
    first = (d_pre + d_post)//np2
    usable = [CFC[m.fft, m.pp] - m.tones*NTR[m.fft] if fc and l == len(sym) - 1 else counts[l] for l in range(len(sym))]
    where = [(l, p) for l in range(np2) for p in range(first, counts[l])]
    where += [(l, p) for l in range(np2, len(sym)) for p in range(usable[l])]
    data = (1.0 - 2.0*prbs(len(where), "100101010000000")).astype(complex) # dummy cells, over which the pipe
    per = len(plp_cells)//m.sub_slices
    for j in range(m.sub_slices):
        a = m.start + j*per # sub-slices one behind the other (one pipe)
        data[a:a + per] = plp_cells[j*per:(j + 1)*per]
    for (l, p), c in zip(where, data):
        sym[l][p] = c
    return sym, symbols

def interleaved(m, sym):
    """8.5"""
    nr, taps, row0, row1 = FI[m.fft]
    out = []
    for l, v in enumerate(sym):
        h = sequence_h(nr, taps, row1 if l % 2 else row0, len(v))
        out.append(v[h])
    return out

def p1(m):
    """9.8"""
    d = rp._config.read(rp._config.find("sequence", "preamble/dvbt2_p1"))
    s1, s2 = d["fields"][0]["words"][0], d["fields"][1]["words"][{"1k": 3, "2k": 0}[m.fft] << 1]
    word = lambda h: [int(c) for c in format(int(h, 16), f"0{4*len(h)}b")]
    mss = word(s1) + word(s2) + word(s1)
    sign, values = 1, []
    scr = prbs(384, "100111001000110")
    for i, b in enumerate(mss):
        sign *= -1 if b else 1
        values.append(sign*(-1 if scr[i] else 1))
    t = np.arange(1024)
    a = sum(v*np.exp(2j*np.pi*k*t/1024) for v, k in zip(values, d["carriers"]))/np.sqrt(384)
    shift = np.exp(2j*np.pi*np.arange(2048)/1024)
    return np.r_[a[:542]*shift[:542], a, a[542:]*shift[1566:]]

def t2_frame(m, frame_idx, plp_cells, n_blocks, rng):
    sym, symbols = frame_cells(m, frame_idx, plp_cells, n_blocks, rng)
    sym = interleaved(m, sym)
    n, k = N[m.fft], KU[m.fft]
    w = [] # 9.2.2.1: x^11 + x^2 + 1 from all ones
    reg = [1]*11
    for _ in range(k):
        w.append(reg[10])
        reg = [reg[8] ^ reg[10]] + reg[:-1]
    pn = _config.read(_config.find("sequence", "word/dvbt2_pn"))["word"]
    pn = [int(c) for c in format(int(pn, 16), "02624b")]
    num, den = map(int, m.guard.split("/"))
    cp = n*num//den
    out = [None]
    power = []
    for l, ((amp, reserved, data), cells) in enumerate(zip(symbols, sym)):
        c = np.zeros(k, complex)
        c[data] = cells
        pilots = amp > 0
        c[pilots] = amp[pilots]*(1 - 2*(np.array(w)[pilots] ^ pn[l]))
        grid = np.zeros(n, complex)
        grid[(np.arange(k) - (k - 1)//2) % n] = c
        t = np.fft.ifft(grid)*np.sqrt(n)
        out.append(np.r_[t[-cp:], t])
        power.append(np.mean(np.abs(t)**2))
    out[0] = p1(m)*np.sqrt(np.mean(power))
    return np.concatenate(out)

def transmit(m, rng):
    """(samples, the transport packets) of len(m.blocks) T2 frames"""
    kbch = {"1/2": 7032, "3/5": 9552, "2/3": 10632, "3/4": 11712}[m.rate]
    count = sum(m.blocks)
    packets = ts_packets(count*(kbch - 80)//1496 + 2, rng)
    frames = bbframes(packets, kbch, count, m.hem)
    out, at = [], 0
    for i, n in enumerate(m.blocks):
        blocks = [fec_frame(f, m.rate, m.modulation, m.rotated) for f in frames[at:at + n]]
        at += n
        for j, part in enumerate(np.split(cell_interleave(blocks, m.ti), m.pi)):
            out.append(t2_frame(m, i*m.pi + j, part, n, rng))
    return np.concatenate(out), packets, count*(kbch - 80)

def channel(x, rng, m, snr=30.0, cfo=2.3, lead=1717):
    """Noise ahead, two paths, a carrier offset of `cfo` data subcarriers, noise"""
    x = np.r_[np.zeros(lead), x, np.zeros(4000)]
    y = x.copy()
    y[11:] += 0.2*np.exp(1.1j)*x[:-11]
    y *= np.exp(2j*np.pi*cfo*np.arange(len(y))/N[m.fft])
    s = np.sqrt(np.mean(np.abs(x[lead:-4000])**2)/10**(snr/10)/2)
    return (y + s*(rng.normal(size=len(y)) + 1j*rng.normal(size=len(y)))).astype(np.complex64)

def given(m):
    """The profile's parameters for what mode m sends"""
    return dict(fft=m.fft, guard=m.guard, pilots=m.pp, symbols=m.symbols, extended=m.extended, tones=m.tones)

def receive(m, x, cuts, profile="dvbt2/base"):
    own = {"plp": m.plp, "bbmode": "high efficiency" if m.hem else "normal"}
    rx = rp.profile.load(profile, **own, **(given(m) if profile == "dvbt2/base" else {})).rx()
    got, messages, stream = [], [], None
    edges = [0, *cuts, len(x)]
    for a, b in zip(edges, edges[1:]):
        block = rp.Data(x[a:b], Fs=64e6/7, stream=stream, flush=b == len(x))
        stream = block.stream
        out = rx(block)
        for piece in out if isinstance(out, list) else [out]: # (detection: the outputs of what it ran)
            got.append(np.asarray(piece["plp"].bits()))
        messages += rx.take_messages()
    return np.concatenate(got) if got else np.zeros(0, bool), messages, rx

def check(m, cuts_seed=None, **kw):
    rng = np.random.default_rng(3)
    x, packets, sent = transmit(m, rng)
    y = channel(x, rng, m, **kw)
    cuts = []
    if cuts_seed is not None:
        r = np.random.default_rng(cuts_seed)
        cuts = sorted(r.integers(0, len(y), 25).tolist())
        cuts += [cuts[3]] # an empty block
        cuts.sort()
    got, messages, rx = receive(m, y, cuts)
    by = {}
    for msg in messages:
        by.setdefault(msg.kind, []).append(msg)
    assert [v.fields["s2"] for v in by["p1"]] == [({"1k": 3, "2k": 0}[m.fft]) << 1]*len(m.blocks)
    for kind in ("l1pre", "l1post"):
        assert [v.crc_ok for v in by[kind]] == [True]*len(m.blocks), kind
    assert [v.fields["dyn_blocks"] for v in by["l1post"]] == list(m.blocks)
    assert [v.crc_ok for v in by["bbheader"]] == [True]*sum(m.blocks)
    whole = sent//1496 - (0 if m.hem else 1) # (NM: a packet's check comes with the next)
    ts = got.reshape(-1, 1504)
    assert len(ts) >= whole
    np.testing.assert_array_equal(np.packbits(ts[:whole], axis=1), packets[:whole])
    return got, [(v.kind, v.sample) for v in messages]

def test_a_pipe_of_rotated_64qam_in_time_interleaver_blocks():
    m = Mode()
    got, messages = check(m)
    got2, messages2 = check(m, cuts_seed=1)
    np.testing.assert_array_equal(got, got2)
    assert sorted(messages, key=lambda v: (v[1], v[0])) == sorted(messages2, key=lambda v: (v[1], v[0]))

@pytest.mark.parametrize("mode", [
    Mode(modulation="16qam", rate="3/4", rotated=0, blocks=(3, 3), ti=1, l1_mod="64qam", scrambled=0, hem=0, sub_slices=3, others=2,
         guard="1/16", pp=4, symbols=9, tones=1),
    Mode(fft="1k", modulation="qpsk", rate="1/2", blocks=(1, 2), ti=1, l1_mod="bpsk", hem=1, guard="1/4", pp=1, symbols=16,
         start=0),
    Mode(modulation="16qam", rate="3/5", blocks=(2, 3), ti=0, l1_mod="qpsk"),
], ids=["type 2, normal mode, tone reservation", "1k, qpsk, bpsk signalling", "no time interleaving, 3/5"])
def test_other_modes(mode):
    check(mode, cfo=-3.6, snr=28.0)

def test_time_interleaving_over_two_t2_frames():
    """Taken up from the second frame on: the pipe starts with the first Interleaving Frame that starts there"""
    m = Mode(modulation="16qam", rate="1/2", blocks=(3, 2, 3), ti=1, pi=2, l1_mod="qpsk", start=0)
    rng = np.random.default_rng(5)
    x, packets, _ = transmit(m, rng)
    one = (len(x))//(2*len(m.blocks)) # samples a T2 frame
    y = channel(x[one:], rng, m, lead=900)
    got, messages, _ = receive(m, y, [])
    assert [v.fields["frame_idx"] for v in messages if v.kind == "l1post"] == [1, 2, 3, 4, 5]
    assert [v.crc_ok for v in messages if v.kind == "bbheader"] == [True]*5
    got = np.packbits(got.reshape(-1, 1504), axis=1)
    first = int(np.flatnonzero((packets == got[0]).all(axis=1))[0])
    assert first >= 3*(7032 - 80)//1496 and len(got) >= 5*(7032 - 80)//1496 - 2
    np.testing.assert_array_equal(got, packets[first:first + len(got)])

# ---- dvbt2/auto

@pytest.mark.parametrize("mode", [
    Mode(modulation="16qam", rate="3/4", rotated=0, blocks=(3, 3), ti=1, l1_mod="64qam", scrambled=0, hem=0, sub_slices=3, others=2,
         guard="1/16", pp=4, symbols=9, tones=1),
    Mode(fft="1k", modulation="qpsk", rate="1/2", blocks=(1, 2), ti=1, l1_mod="bpsk", hem=1, guard="1/4", pp=1, symbols=16,
         start=0),
], ids=["2k, 1/16, PP4, tone reservation", "1k, 1/4, PP1"])
def test_auto_finds_the_frames_parameters(mode):
    """FFT size and guard at acquisition, the rest from the first L1-pre: then dvbt2/base with them, from the first
    sample"""
    x, packets, sent = transmit(mode, np.random.default_rng(3))
    y = channel(x, np.random.default_rng(4), mode, cfo=-3.6, snr=28.0)
    got, messages, rx = receive(mode, y, [], "dvbt2/auto")
    assert rx.found == given(mode)
    base, same, _ = receive(mode, y, [])
    key = lambda ms: sorted((v.sample, v.kind, str(v.crc_ok), bytes(v.payload or b"")) for v in ms)
    assert key(messages) == key(same)
    np.testing.assert_array_equal(got, base)
    whole = sent//1496 - (0 if mode.hem else 1)
    assert len(got) >= whole*1504
    np.testing.assert_array_equal(np.packbits(got[:whole*1504].reshape(-1, 1504), axis=1), packets[:whole])

def test_auto_block_cuts():
    m = Mode(modulation="16qam", rate="1/2", blocks=(2, 2), ti=1, l1_mod="qpsk")
    x, _, _ = transmit(m, np.random.default_rng(3))
    y = channel(x, np.random.default_rng(4), m)
    got, messages, rx = receive(m, y, [], "dvbt2/auto")
    cuts = sorted(np.random.default_rng(1).integers(0, len(y), 20).tolist())
    cuts = sorted(cuts + [cuts[3]]) # (an empty block)
    again, messages2, rx2 = receive(m, y, cuts, "dvbt2/auto")
    assert rx.found == rx2.found == given(m) and len(got)
    np.testing.assert_array_equal(got, again)
    key = lambda ms: sorted((v.sample, v.kind, str(v.crc_ok), bytes(v.payload or b"")) for v in ms)
    assert key(messages) == key(messages2)
