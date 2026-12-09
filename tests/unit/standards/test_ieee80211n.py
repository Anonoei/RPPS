"""IEEE 802.11n HT (IEEE 802.11-05/1102r4, the joint proposal): the LDPC matrices, the HT definitions, and
ieee80211n/ht_mixed and ht40_mixed against a transmitter written here from the text's formulas (nothing of the profile's definitions
in it but the LDPC mother codes, whose matrices are checked above it)"""
import zlib

import numpy as np
import pytest

import rpps as rp

# ---- LDPC

@pytest.mark.parametrize("n", [648, 1296, 1944])
@pytest.mark.parametrize("rate", ["1_2", "2_3", "3_4", "5_6"])
def test_ieee80211n_ldpc(n, rate, rng):
    """Systematic, of table 12's sizes, the parity part the dual diagonal, and decoding in noise"""
    p, q = map(int, rate.split("_"))
    d = rp._config.read(rp._config.find("fec", f"ldpc/ieee80211n_{n}_{rate}", "block"))
    z, B = d["z"], d["shifts"]
    assert z == n//24 and len(B) == 24 - 24*p//q and all(len(r) == 24 and -1 <= min(r) and max(r) < z for r in B)
    k = 24*p//q
    first = [r[k] for r in B]
    assert first[0] == first[-1] == 1 and sorted(first)[-3:] == [0, 1, 1] and sum(v >= 0 for v in first) == 3
    for j in range(1, 24 - k):
        assert [i for i, r in enumerate(B) if r[k + j] >= 0] == [j - 1, j] and B[j - 1][k + j] == B[j][k + j] == 0
    code = rp.code.load(f"block/ldpc/ieee80211n_{n}_{rate}")
    enc = code.encoder
    assert (enc.num, enc.den) == (n*p//q, n)
    u = rng.integers(0, 2, enc.num).astype(bool)
    w = enc.encode(u)
    assert np.array_equal(w[:enc.num], u) and not any(w[c].sum() & 1 for c in enc.checks)
    sigma = {"1_2": 0.65, "2_3": 0.55, "3_4": 0.5, "5_6": 0.42}[rate]
    y = 1.0 - 2.0*w + sigma*rng.standard_normal(n)
    assert np.array_equal(np.asarray(code.decoder.decode(2*y/sigma**2)).astype(bool), u)

# ---- the transmitter, from the text

# MCS 0-7: coded bits per carrier, code rate (tables A-1 to A-4: MCS 8n + m is MCS m on n + 1 streams)
MCS = [(1, 1, 2), (2, 1, 2), (2, 3, 4), (4, 1, 2), (4, 3, 4), (6, 2, 3), (6, 3, 4), (6, 5, 6)]
CSD_LEGACY = [[0], [0, -4], [0, -2, -4], [0, -1, -2, -3]]      # table 4, samples at 20 MS/s
CSD_HT = [0, -8, -4, -12]                                       # table 6
P_LTF = [[1, -1, 1, 1], [1, 1, -1, 1], [1, 1, 1, -1], [-1, 1, 1, 1]]
PSI = [[[1, 1, 1, -1]],                                         # table 16
       [[1, 1, -1, -1], [1, -1, -1, 1]],
       [[1, 1, -1, -1], [1, -1, 1, -1], [-1, 1, 1, -1]],
       [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]]

def crc8(bits):
    """3.6.3: x^8+x^2+x+1, all ones to start, sent inverted, c7 first"""
    reg = 0xFF
    for b in bits:
        top = (reg >> 7) ^ int(b)
        reg = ((reg << 1) & 0xFF) ^ (0x07 if top else 0)
    return [((reg ^ 0xFF) >> i) & 1 for i in range(7, -1, -1)]

def test_ieee80211n_htsig_crc():
    """A worked example kept from the earlier definition (the joint proposal prints none), and the definition's check"""
    m = [int(c) for c in "1111000100100110000000001110000000"]
    assert crc8(m) == [1, 0, 1, 0, 1, 0, 0, 0]
    assert list(rp.link.load("header/ieee80211n_htsig").crc.field(np.array(m, bool))) == crc8(m)

def lsb(v, n):
    return [(v >> i) & 1 for i in range(n)]

def scramble(bits, seed):
    """IEEE Std 802.11a 17.3.5.4: x^7 + x^4 + 1"""
    s = lsb(seed, 7)
    out = []
    for b in bits:
        f = s[6] ^ s[3]
        s = [f] + s[:6]
        out.append(int(b) ^ f)
    return np.array(out, np.uint8)

def convolve(bits, p=1, q=2):
    """K = 7, g0 = 133, g1 = 171 (octal), punctured (IEEE Std 802.11a 17.3.5.6; rate 5/6 figure 10)"""
    x = np.concatenate((np.zeros(6, np.uint8), np.asarray(bits, np.uint8)))
    taps = lambda g: [int(c) for c in f"{g:07b}"]
    a, b = (sum(t*x[6 - d:len(x) - d] for d, t in enumerate(taps(g))) % 2 for g in (0o133, 0o171))
    keep = {(1, 2): ([1], [1]), (2, 3): ([1, 1], [1, 0]), (3, 4): ([1, 1, 0], [1, 0, 1]),
            (5, 6): ([1, 1, 0, 1, 0], [1, 0, 1, 0, 1])}[(p, q)]
    both = np.stack((a, b), axis=1)
    mask = np.stack([np.resize(k, len(a)) for k in keep], axis=1)
    return both[mask.astype(bool)].astype(np.uint8)

def interleave(bits, ncbps, nbpsc, ncol, stream=0, nrot=11):
    """4.4.2: the two permutations of 802.11a over ncol columns, then stream `stream`'s frequency rotation"""
    s, nrow = max(nbpsc//2, 1), ncbps//ncol
    k = np.arange(ncbps)
    i = nrow*(k % ncol) + k//ncol
    j = s*(i//s) + (i + ncbps - ncol*i//ncbps) % s
    r = (j - ((stream*2) % 3 + 3*(stream//3))*nrot*nbpsc) % ncbps
    out = np.zeros((len(bits)//ncbps, ncbps), bits.dtype)
    out[:, r] = bits.reshape(-1, ncbps)
    return out.reshape(-1)

def parse_streams(bits, nss, nbpsc):
    """4.4.1: max(nbpsc/2, 1) bits to each stream in turn"""
    s = max(nbpsc//2, 1)
    return [bits.reshape(-1, nss, s)[:, i].reshape(-1) for i in range(nss)]

def modulate(bits, nbpsc):
    """IEEE Std 802.11a 17.3.5.7: Gray levels on each axis, the first half of the bits on I"""
    if nbpsc == 1:
        return 2.0*bits - 1 + 0j
    h = nbpsc//2
    levels = {1: [-1, 1], 2: [-3, -1, 3, 1], 3: [-7, -5, -1, -3, 7, 5, 1, 3]}[h]
    b = bits.reshape(-1, nbpsc).astype(int)
    index = lambda part: part @ (1 << np.arange(h - 1, -1, -1))
    levels = np.array(levels)
    return (levels[index(b[:, :h])] + 1j*levels[index(b[:, h:])])/np.sqrt({2: 2, 4: 10, 6: 42}[nbpsc])

def ldpc_encode(payload, ncbps, p, q, stbc):
    """4.3.3.4: the payload (scrambled service and PSDU bits) over LDPC codewords; (coded bits, OFDM symbols,
    (codewords, their length, a symbol added, bits punctured, bits repeated))"""
    npld, m = len(payload), 2 if stbc else 1
    r = p/q
    av = ncbps*m*int(np.ceil(npld/(ncbps*r*m) - 1e-9))
    if av <= 648:
        ncw, L = 1, 1296 if av >= npld + 912*(1 - r) - 1e-9 else 648
    elif av <= 1296:
        ncw, L = 1, 1944 if av >= npld + 1464*(1 - r) - 1e-9 else 1296
    elif av <= 1944:
        ncw, L = 1, 1944
    elif av <= 2592:
        ncw, L = 2, 1944 if av >= npld + 2916*(1 - r) - 1e-9 else 1296
    else:
        ncw, L = int(np.ceil(npld/(1944*r) - 1e-9)), 1944
    k = L*p//q
    shrt = ncw*k - npld
    punc = max(0, ncw*L - av - shrt)
    parity = ncw*(L - k)
    more = False
    if (punc > 0.1*parity + 1e-9 and shrt < 1.2*punc*r/(1 - r) - 1e-9) or punc > 0.3*parity + 1e-9:
        av += ncbps*m
        more = True
        punc = max(0, ncw*L - av - shrt)
    rep = max(0, av - parity - npld)
    share = lambda total, i: total//ncw + (i < total % ncw)
    enc = rp.code.load(f"block/ldpc/ieee80211n_{L}_{p}_{q}").encoder
    out, at = [], 0
    for i in range(ncw):
        s = share(shrt, i)
        u = np.zeros(k, bool)
        u[:k - s] = payload[at:at + k - s]
        at += k - s
        w = np.asarray(enc.encode(u)).astype(np.uint8)
        sent = np.concatenate((w[:k - s], w[k:L - share(punc, i)]))
        usable = np.concatenate((w[:k - s], w[k:]))
        out.append(np.concatenate((sent, np.resize(usable, share(rep, i)))))
    out = np.concatenate(out)
    assert at == npld and len(out) == av
    return out, av//ncbps, (ncw, L, more, punc, rep)

# L-LTF, carriers -26 .. 26 (IEEE Std 802.11a 17.3.3)
LTF = [1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 0,
       1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1]
HT_LTF = {-28: 1, -27: 1, 27: -1, 28: -1, **{k: LTF[k + 26] for k in range(-26, 27) if k}} # 3.6.5
# L-STF and HT-STF: 12 carriers, each (1 + j) or its negative, times sqrt(13/6)
STF = {-24: 1, -20: -1, -16: 1, -12: -1, -8: -1, -4: 1, 4: -1, 8: -1, 12: 1, 16: 1, 20: 1, 24: 1}
POLARITY = 1 - 2.0*scramble(np.zeros(127, int), 127)

def ofdm(carriers, tones, length=80, prefix=16, shift=0, n=64):
    """One OFDM symbol, cyclically shifted by `shift` samples (negative: earlier); n: the FFT, 128 at 40 MHz, where
    everything on the upper half is sent turned 90 degrees (4.7.3)"""
    grid = np.zeros(n, complex)
    for k, v in carriers.items():
        grid[k % n] = v*np.exp(-2j*np.pi*k*shift/n)*(1j if n == 128 and k >= 0 else 1)
    t = np.fft.ifft(grid)*n/np.sqrt(tones)
    return t[(np.arange(length) - prefix) % n]

def twice(carriers):
    """A 20 MHz symbol's carriers about -32 and again about +32 (3.5)"""
    return {k + c: v for c in (-32, 32) for k, v in carriers.items()}

# 40 MHz: the HT-LTF (3.6.5), data carriers and pilots (table 17)
HT_LTF_40 = {**twice({k: LTF[k + 26] for k in range(-26, 27) if k}),
             **dict(zip([-32, -5, -4, -3, -2, 2, 3, 4, 5, 32], [1, -1, -1, -1, 1, -1, 1, 1, -1, 1]))}
PILOTS_40 = (-53, -25, -11, 11, 25, 53)
HT_DATA_40 = [k for k in range(-58, 59) if abs(k) > 1 and abs(k) not in (11, 25, 53)]
PSI_40 = [[[1, 1, 1, -1, -1, 1]],
          [[1, 1, -1, -1, -1, -1], [1, 1, 1, -1, 1, 1]],
          [[1, 1, -1, -1, -1, -1], [1, 1, 1, -1, 1, 1], [1, -1, 1, -1, -1, 1]],
          [[1, 1, -1, -1, -1, -1], [1, 1, 1, -1, 1, 1], [1, -1, 1, -1, -1, 1], [-1, 1, 1, 1, -1, 1]]]

L_DATA = [k for k in range(-26, 27) if k and abs(k) not in (7, 21)]
HT_DATA = [k for k in range(-28, 29) if k and abs(k) not in (7, 21)]
PILOTS = (-21, -7, 7, 21)

def legacy_fields(cells, nchain, wide=False):
    """L-STF, L-LTF and a 48-carrier symbol per row of `cells` (L-SIG first), on each transmit chain; wide: in both
    halves of 40 MHz"""
    out = []
    w = 2 if wide else 1
    both = twice if wide else dict
    for d in CSD_LEGACY[nchain - 1]:
        d *= w
        parts = [ofdm(both({k: v*(1 + 1j)*np.sqrt(1/2) for k, v in STF.items()}), 12*w, 160*w, 0, d, 64*w),
                 ofdm(both({k: LTF[k + 26] for k in range(-26, 27) if k}), 52*w, 160*w, 32*w, d, 64*w)]
        for p, row in enumerate(cells):
            c = dict(zip(L_DATA, row))
            c.update({k: POLARITY[p]*v for k, v in zip(PILOTS, (1, 1, 1, -1))})
            parts.append(ofdm(both(c), 52*w, 80*w, 16*w, d, 64*w))
        out.append(np.concatenate(parts))
    return np.array(out)/np.sqrt(nchain)

def burst(psdu, mcs=0, seed=93, ldpc=0, short_gi=0, stbc=0, wide=False, **sig):
    """One HT mixed-format PPDU's samples (samples, transmit chains); wide: 40 MHz; sig: HT-SIG fields to send
    otherwise"""
    nss, (nbpsc, p, q) = mcs//8 + 1, MCS[mcs % 8]
    nsts = nss + stbc
    w = 2 if wide else 1
    nsd, ncol, nrot = (108, 18, 29) if wide else (52, 13, 11)
    data, pilots, psi, ltf = ((HT_DATA_40, PILOTS_40, PSI_40, HT_LTF_40) if wide else (HT_DATA, PILOTS, PSI, HT_LTF))
    tones = 114 if wide else 56
    stf = {k: v*(1 + 1j)*np.sqrt(1/2) for k, v in STF.items()}
    ncbps = nsd*nbpsc*nss
    ndbps = ncbps*p//q
    L = len(psdu)
    bits = np.zeros(16 + 8*L, np.uint8)
    bits[16:] = np.unpackbits(np.frombuffer(psdu, np.uint8), bitorder="little")
    if ldpc:
        coded, nsym, _ = ldpc_encode(scramble(bits, seed), ncbps, p, q, stbc)
        streams = parse_streams(coded, nss, nbpsc)
    else:
        m = 2 if stbc else 1
        nsym = m*-(-(16 + 8*L + 6)//(m*ndbps))
        bits = scramble(np.concatenate((bits, np.zeros(nsym*ndbps - len(bits), np.uint8))), seed)
        bits[16 + 8*L:22 + 8*L] = 0
        streams = [interleave(s, nsd*nbpsc, nbpsc, ncol, i, nrot) for i, s in
                   enumerate(parse_streams(convolve(bits, p, q), nss, nbpsc))]
    cells = [modulate(s, nbpsc).reshape(nsym, nsd) for s in streams]
    if stbc: # table 15
        a = cells[0]
        b = np.zeros_like(a)
        b[0::2], b[1::2] = -np.conj(a[1::2]), np.conj(a[0::2])
        cells = [a, b]
    # L-SIG: 6 Mb/s, a length that covers the PPDU
    nltf = [1, 2, 4, 4][nsts - 1]
    length = 3*(nltf + 3 + (-(-9*nsym//10) if short_gi else nsym)) - 3 # (TXTIME: short GI symbols 3.6 us)
    lsig = [1, 1, 0, 1, 0] + lsb(length, 12)
    lsig += [sum(lsig) & 1] + [0]*6
    f = {"mcs": mcs, "cbw": int(wide), "length": L, "smoothing": 1, "not_sounding": 1, "reserved": 1, "aggregation": 0,
         "stbc": stbc, "ldpc": ldpc, "short_gi": short_gi, "ness": 0, **sig}
    widths = (7, 1, 16, 1, 1, 1, 1, 2, 1, 1, 2)
    htsig = sum((lsb(v, n) for v, n in zip(f.values(), widths)), [])
    htsig += crc8(htsig) + [0]*6
    sig_rows = [modulate(interleave(convolve(lsig), 48, 1, 16), 1)]
    sig_cells = 1j*modulate(interleave(convolve(htsig), 48, 1, 16), 1) # QBPSK
    sig_rows += [sig_cells[:48], sig_cells[48:]]
    head = legacy_fields(sig_rows, nsts, wide)
    chains = []
    for i in range(nsts):
        d = CSD_HT[i]*w
        parts = [ofdm(twice(stf) if wide else stf, 12*w, 80*w, 16*w, d, 64*w)]
        parts += [ofdm({k: v*P_LTF[i][n] for k, v in ltf.items()}, tones, 80*w, 16*w, d, 64*w) for n in range(nltf)]
        for n in range(nsym):
            c = dict(zip(data, cells[i][n]))
            c.update({k: POLARITY[(n + 3) % 127]*psi[nsts - 1][i][(n + j) % len(pilots)] for j, k in enumerate(pilots)})
            prefix = (8 if short_gi else 16)*w
            parts.append(ofdm(c, tones, 64*w + prefix, prefix, d, 64*w))
        chains.append(np.concatenate(parts)/np.sqrt(nsts))
    return np.concatenate((head, np.array(chains)), axis=1).T.astype(np.complex64)

def ofdm_a(psdu):
    """An 802.11a PPDU at 6 Mb/s"""
    L = len(psdu)
    nsym = -(-(16 + 8*L + 6)//24)
    bits = np.zeros(nsym*24, np.uint8)
    bits[16:16 + 8*L] = np.unpackbits(np.frombuffer(psdu, np.uint8), bitorder="little")
    bits = scramble(bits, 93)
    bits[16 + 8*L:22 + 8*L] = 0
    sig = [1, 1, 0, 1, 0] + lsb(L, 12)
    sig += [sum(sig) & 1] + [0]*6
    coded = interleave(convolve(np.concatenate((sig, bits))), 48, 1, 16)
    return legacy_fields(modulate(coded, 1).reshape(-1, 48), 1).T.astype(np.complex64)

def a_mpdu(mpdus):
    """An A-MPDU: each MPDU after its delimiter (4 reserved bits, 12 of length, CRC-8, the signature 0x4E), all but
    the last padded to 4 octets"""
    out = b""
    for i, m in enumerate(mpdus):
        head = [0]*4 + lsb(len(m), 12)
        out += np.packbits(np.array(head + crc8(head) + lsb(0x4E, 8), np.uint8), bitorder="little").tobytes() + m
        if i < len(mpdus) - 1:
            out += bytes(-len(out) % 4)
    return out

def frame(rng, octets):
    body = rng.integers(0, 256, octets - 4, np.uint8).tobytes()
    return body + zlib.crc32(body).to_bytes(4, "little")

# the echoes from transmit chain t to receive antenna r of a fixed channel (samples apart: delays)
def paths(ntx, nrx, seed=7):
    rng = np.random.default_rng(seed)
    h = (rng.standard_normal((nrx, ntx, 3)) + 1j*rng.standard_normal((nrx, ntx, 3)))*np.array([0.7, 0.3, 0.15])
    return h/np.linalg.norm(h, axis=(1, 2), keepdims=True)*np.sqrt(ntx)

def channel(bursts, rng, snr_db=35, cfo=120e3/20e6, echoes=(1, 0, 0, 0.35j, 0, -0.15), rx=1, h=None):
    """The bursts with gaps through echoes (several antennas or chains: a matrix of them), a carrier offset and noise;
    1-D for one receive antenna"""
    gap = 1200
    ntx = max(b.shape[1] for b in bursts)
    parts = []
    for b in bursts:
        if ntx == 1 and rx == 1:
            taps = [[np.array(echoes)/np.linalg.norm(echoes)]]
        else:
            m = paths(b.shape[1], rx) if h is None else h
            taps = [[m[r, t] for t in range(b.shape[1])] for r in range(rx)]
        long = np.concatenate((np.zeros((gap, b.shape[1])), b, np.zeros((gap//2, b.shape[1]))))
        parts.append(np.stack([sum(np.convolve(long[:, t], taps[r][t])[:len(long)] for t in range(b.shape[1]))
                               for r in range(rx)], axis=1))
    x = np.concatenate(parts + [np.zeros((gap, rx))])
    x = x*np.exp(2j*np.pi*cfo*np.arange(len(x)) + 1j)[:, None]
    level = np.mean(np.abs(bursts[0])**2)*bursts[0].shape[1]
    sd = np.sqrt(level/10**(snr_db/10)/2)
    x = x + sd*(rng.standard_normal(x.shape) + 1j*rng.standard_normal(x.shape))
    return (x[:, 0] if rx == 1 else x).astype(np.complex64)

def receive(x, cuts=None, wide=False, **params):
    run = rp.profile.load("ieee80211n/ht40_mixed" if wide else "ieee80211n/ht_mixed", **params).rx()
    stream, at, got = None, 0, []
    for n in cuts if cuts is not None else [len(x)]:
        d = rp.Data(x[at:at + n], Fs=40e6 if wide else 20e6, flush=at + n >= len(x), stream=stream)
        stream, at = d.stream, at + n
        run(d)
        got += run.take_messages()
        if at >= len(x):
            break
    assert at >= len(x)
    return got

def of_kind(got, kind):
    return [m for m in got if m.kind == kind]

def good(got, kind):
    return [bytes(m.payload) for m in of_kind(got, kind) if m.crc_ok]

def body(frames):
    return [f[:-4] for f in frames]

# ---- definitions

@pytest.mark.parametrize("nbpsc", [1, 2, 4, 6])
@pytest.mark.parametrize("ncol,carriers,nrot", [(13, 52, 11), (18, 108, 29)])
def test_ieee80211n_interleaver(nbpsc, ncol, carriers, nrot, rng):
    """The parser and interleaver of 1 to 4 streams, and the parser alone, as the demapper's order of a carrier"""
    ncbps = carriers*nbpsc
    for nss in (1, 2, 3, 4):
        bits = rng.integers(0, 2, 2*nss*ncbps).astype(np.uint8)
        for name, extra in (("ieee80211n_ht", {"ncol": ncol, "nrot": nrot}), ("ieee80211n_parser", {})):
            streams = parse_streams(bits, nss, nbpsc)
            if name == "ieee80211n_ht":
                streams = [interleave(s, ncbps, nbpsc, ncol, i, nrot) for i, s in enumerate(streams)]
            want = np.stack([s.reshape(-1, nbpsc) for s in streams], axis=1).reshape(-1)
            code = rp.code.load(f"interleave/block/{name}", ncbps=ncbps, nbpsc=nbpsc, nss=nss, **extra).encoder
            assert np.array_equal(code.encode(bits.astype(bool)), want.astype(bool)), (name, nss)

LDPC_CASES = [(52, "1_2", 0), (208, "3_4", 0), (624, "2_3", 0), (1248, "5_6", 0), (104, "1_2", 1)]
LDPC_OCTETS = (1, 14, 40, 70, 90, 100, 130, 150, 200, 230, 260, 300, 500, 1000, 2000)

@pytest.mark.parametrize("ncbps,rate,stbc", [pytest.param(*c, marks=pytest.mark.slow) if c[0] == 208 else c
                                             for c in LDPC_CASES])
def test_ieee80211n_ldpc_ppdu(ncbps, rate, stbc, rng):
    """The segmented definition sends what the text's PPDU encoding process sends, over every range of table 13, and
    decodes it"""
    p, q = map(int, rate.split("_"))
    for octets in LDPC_OCTETS:
        payload = rng.integers(0, 2, 8*octets + 16).astype(np.uint8)
        want, nsym, _ = ldpc_encode(payload, ncbps, p, q, stbc)
        code = rp.code.load("block/segmented/ieee80211n_ht", octets=octets, ncbps=ncbps, rate=rate, stbc=stbc)
        got = code.encoder.encode(payload.astype(bool))
        assert len(got) == nsym*ncbps and np.array_equal(got, want.astype(bool)), octets
        out, status = code.decoder.decode(8.0 - 16.0*want, status=True)
        assert np.array_equal(out, payload.astype(bool)) and status[0] >= 0

def test_ieee80211n_ldpc_ranges():
    """The cases above reach table 13's code lengths and several words, puncturing, repetition and the added symbol"""
    how = [ldpc_encode(np.zeros(8*n + 16, np.uint8), c, *map(int, r.split("_")), s)[2]
           for c, r, s in LDPC_CASES for n in LDPC_OCTETS]
    ncw, L, more, punc, rep = zip(*how)
    assert max(ncw) > 2 and set(L) == {648, 1296, 1944} and any(more) and any(punc) and any(rep)

def test_ieee80211n_map():
    """Table 16's pilots and table 11's training fields: 52 data carriers after the HT training"""
    for ports in (1, 2, 3, 4):
        nltf = [1, 2, 4, 4][ports - 1]
        for port in range(ports):
            m = rp.symbol.load_map("ieee80211n/ht_20mhz", ports=ports, port=port)
            assert [len(m.symbol(l).data) for l in range(nltf + 3)] == [0]*(nltf + 1) + [52, 52]
            for n in range(nltf):
                c = m.symbol(1 + n)
                assert np.allclose(c.values[c.training], [P_LTF[port][n]*HT_LTF[k] for k in m.active])
            for n in (0, 1, 2, 5, 130, 700):
                c = m.symbol(1 + nltf + n)
                assert list(m.active[c.pilots]) == list(PILOTS)
                assert np.allclose(c.values[c.pilots], [POLARITY[(n + 3) % 127]*PSI[ports - 1][port][(n + j) % 4]
                                                        for j in range(4)])

def test_ieee80211n_mcs_table():
    t = rp.profile.table("ieee80211n/mcs")
    assert len(t.rows) == 32
    assert [r["mbps_20"] for r in t.rows.values()][:8] == [6.5, 13, 19.5, 26, 39, 52, 58.5, 65]
    for (mcs,), r in t.rows.items():
        nbpsc, p, q = MCS[mcs % 8]
        assert (r["nss"], r["nbpsc"], r["rate"], r["conv"]) == (mcs//8 + 1, nbpsc, f"{p}_{q}", f"k7_133_171/{p}_{q}")
        assert r["mbps_40"]*4 == 108*nbpsc*r["nss"]*p/q
        assert rp.symbol.load(r["constellation"], r["mapping"]).bits_per_symbol == nbpsc

# ---- the profile

def test_ieee80211n_every_mcs():
    """One stream, every MCS, convolutional code and LDPC, both guard intervals"""
    rng = np.random.default_rng(1)
    for ldpc, short_gi, kind in ((0, 0, "psdu"), (1, 0, "psdu_ldpc"), (0, 1, "psdu"), (1, 1, "psdu_ldpc")):
        sent = [frame(rng, 60 + 37*mcs) for mcs in range(8)]
        x = channel([burst(f, mcs, 1 + 15*mcs, ldpc, short_gi) for mcs, f in enumerate(sent)], rng)
        got = receive(x)
        assert good(got, kind) == body(sent), (ldpc, short_gi)
        sig = of_kind(got, "htsig")
        assert [(m.crc_ok, m.fields["mcs"], m.fields["length"]) for m in sig] == \
               [(True, i, len(f)) for i, f in enumerate(sent)]
        assert not of_kind(got, "legacy_psdu")

def test_ieee80211n_long():
    """PPDUs of many LDPC codewords"""
    rng = np.random.default_rng(11)
    sent = [frame(rng, 1500), frame(rng, 2300)]
    got = receive(channel([burst(sent[0], 7, ldpc=1), burst(sent[1], 4, ldpc=1, short_gi=1)], rng))
    assert good(got, "psdu_ldpc") == body(sent)

@pytest.mark.parametrize("nss", [2, 3, 4])
@pytest.mark.parametrize("ldpc", [0, 1])
def test_ieee80211n_streams(nss, ldpc):
    """MCS 8 to 31 on as many receive antennas as streams, through a matrix of echoes"""
    rng = np.random.default_rng(20 + nss)
    mcses = [8*(nss - 1) + m for m in (0, 3, 5, 7)]
    sent = [frame(rng, 120 + 61*i) for i in range(len(mcses))]
    x = channel([burst(f, m, ldpc=ldpc, short_gi=i & 1) for i, (f, m) in enumerate(zip(sent, mcses))], rng, 45,
                rx=nss + 1)
    got = receive(x, antennas=nss + 1)
    assert good(got, "psdu_ldpc" if ldpc else "psdu") == body(sent)

@pytest.mark.parametrize("rx", [1, 2])
@pytest.mark.parametrize("ldpc", [0, 1])
def test_ieee80211n_stbc(rx, ldpc):
    rng = np.random.default_rng(30)
    sent = [frame(rng, 100 + 90*i) for i in range(3)]
    x = channel([burst(f, m, ldpc=ldpc, stbc=1) for f, m in zip(sent, (0, 4, 7))], rng, 38, rx=rx)
    got = receive(x, antennas=rx)
    assert good(got, "psdu_stbc_ldpc" if ldpc else "psdu_stbc") == body(sent)

def test_ieee80211n_one_stream_two_antennas():
    """One stream combined over two receive antennas"""
    rng = np.random.default_rng(31)
    sent = [frame(rng, 150), frame(rng, 90)]
    x = channel([burst(sent[0], 7), ofdm_a(sent[1])], rng, 30, rx=2)
    got = receive(x, antennas=2)
    assert good(got, "psdu") == body(sent[:1]) and good(got, "legacy_psdu") == body(sent[1:])

def test_ieee80211n_noise():
    """MCS 0 at 8 dB and MCS 4 at 22 dB carrier-to-noise through the echoes (every one of 10 seeds decodes 2 dB lower)"""
    rng = np.random.default_rng(2)
    for mcs, snr in ((0, 8), (4, 22)):
        for ldpc, kind in ((0, "psdu"), (1, "psdu_ldpc")):
            sent = [frame(rng, 200) for _ in range(3)]
            got = receive(channel([burst(f, mcs, ldpc=ldpc) for f in sent], rng, snr))
            assert good(got, kind) == body(sent), (mcs, ldpc)

def test_ieee80211n_aggregate():
    """An A-MPDU's MPDUs, each checked; a damaged delimiter costs its MPDU alone, a damaged MPDU fails its check"""
    rng = np.random.default_rng(3)
    mpdus = [frame(rng, n) for n in (61, 100, 33, 80)]
    whole = bytearray(a_mpdu(mpdus))
    bad = bytearray(whole)
    second = 4 + 64      # the second delimiter: after the first MPDU, padded
    bad[second] ^= 0x10
    bad[second + 4 + 100 + 4 + 7] ^= 1  # inside the third MPDU
    got = receive(channel([burst(bytes(whole), 2, aggregation=1), burst(bytes(bad), 5, ldpc=1, aggregation=1)], rng))
    assert good(got, "psdu") == body(mpdus)
    assert [(m.crc_ok, m.fields["index"], m.fields["length"]) for m in of_kind(got, "psdu_ldpc")] == \
           [(True, 0, 61), (False, 1, 33), (True, 2, 80)]
    assert good(got, "psdu_ldpc") == body([mpdus[0], mpdus[3]])

def test_ieee80211n_legacy_and_unsupported():
    """802.11a bursts are read where HT-SIG fails (the shortest too, with no room for one); a PPDU the profile does
    not read gives its HT-SIG alone"""
    rng = np.random.default_rng(4)
    other, plain, old, tiny = frame(rng, 80), frame(rng, 90), frame(rng, 100), frame(rng, 14)
    x = channel([burst(other, 1, cbw=1), ofdm_a(old), burst(other, 8), burst(plain, 1), ofdm_a(tiny)], rng)
    got = receive(x)
    assert good(got, "legacy_psdu") == body([old, tiny])
    assert good(got, "psdu") == body([plain])
    assert [m.crc_ok for m in of_kind(got, "htsig")] == [True, False, True, True, False]
    assert len(of_kind(got, "psdu")) == 1 and len(of_kind(got, "legacy_psdu")) == 2

def test_ieee80211n_40mhz():
    """40 MHz: every one-stream MCS with both codes and guard intervals, two and four streams, STBC; the convolutional
    code's MCS above 300 Mb/s are not read"""
    rng = np.random.default_rng(40)
    for ldpc, kind in ((0, "psdu"), (1, "psdu_ldpc")):
        sent = [frame(rng, 80 + 83*m) for m in range(8)]
        x = channel([burst(f, m, ldpc=ldpc, short_gi=m & 1, wide=True) for m, f in enumerate(sent)], rng,
                    cfo=120e3/40e6)
        assert good(receive(x, wide=True), kind) == body(sent), ldpc
    for nss, mcses in ((2, (8, 12, 15)), (4, (24, 27))):
        sent = [frame(rng, 200 + 90*i) for i in range(len(mcses))]
        x = channel([burst(f, m, ldpc=1, wide=True) for f, m in zip(sent, mcses)], rng, 45, 120e3/40e6, rx=nss + 1)
        assert good(receive(x, wide=True, antennas=nss + 1), "psdu_ldpc") == body(sent), nss
    sent = [frame(rng, 300)]
    x = channel([burst(sent[0], 5, stbc=1, wide=True), burst(frame(rng, 90), 23, wide=True)], rng, 40, 120e3/40e6, rx=3)
    got = receive(x, wide=True, antennas=3)
    assert good(got, "psdu_stbc") == body(sent) and not of_kind(got, "psdu")
    assert [m.crc_ok for m in of_kind(got, "htsig")] == [True, True]

@pytest.mark.parametrize("rx", [1, 2])
def test_ieee80211n_any_block_cut(rx):
    rng = np.random.default_rng(5)
    sent = [frame(rng, 100), frame(rng, 150), frame(rng, 70)]
    mcs = (3, 15 if rx == 2 else 7)
    x = channel([burst(sent[0], mcs[0], ldpc=1), burst(sent[1], mcs[1], short_gi=1), ofdm_a(sent[2])], rng, 40, rx=rx)
    whole = receive(x, antennas=rx)
    cuts = [0, 1, 79, 0] + [1013]*(len(x)//1013 + 1)
    cut = receive(x, cuts, antennas=rx)
    key = lambda got: [(m.kind, m.crc_ok, bytes(m.payload) if m.payload is not None else None) for m in got]
    assert key(cut) == key(whole)
    assert [good(whole, k) for k in ("psdu_ldpc", "psdu", "legacy_psdu")] == [body([f]) for f in sent]

# ---- the transmitter

def profile_burst(psdu, wide=False, **fields):
    """The profile's own transmitter: one burst of an MPDU (less its FCS, which the link adds), the HT-SIG's fields
    given, the scrambler seeded as burst() seeds it"""
    tx = rp.profile.load("ieee80211n/ht40_mixed" if wide else "ieee80211n/ht_mixed").tx()
    bits = np.unpackbits(np.frombuffer(psdu[:-4], np.uint8)).astype(bool)
    out = [o for o in (tx({"ht": bits}, fields={"htsig": fields, "ht_scr": {"seed": 93}}, rate=40e6 if wide else 20e6),
                       tx.flush()) if o is not None and len(o.data)]
    x = np.concatenate([np.asarray(o.data) for o in out])
    on = np.flatnonzero(x)
    return x[on[0]:on[-1] + 1]

@pytest.mark.parametrize("wide", [False, True])
def test_ieee80211n_transmits_one_stream(wide):
    """tx(): L-STF to the last data symbol as burst() writes them (each field normalized by its own carriers, all by
    the legacy fields' factor of the profile's transmitters) for every one-stream MCS, both guard intervals, an MPDU
    alone or in an A-MPDU, 20 and 40 MHz (the legacy fields and HT-SIG on both halves): L-SIG's LENGTH (the burst's
    TXTIME), HT-SIG's, the service, tail and pad bits made; and received again"""
    rng = np.random.default_rng(11)
    gain = np.sqrt(52)/8 # (the legacy fields' 52 carriers of 64, 104 of 128)
    sent = []
    for mcs in range(8):
        for sgi, agg in ((0, 0), (1, 1), (mcs & 1, 1 - (mcs & 1))):
            f = frame(rng, int(rng.integers(20, 400)))
            x = profile_burst(f, wide, mcs=mcs, short_gi=sgi, aggregation=agg)
            want = burst(a_mpdu([f]) if agg else f, mcs, short_gi=sgi, aggregation=agg, wide=wide)[:, 0]
            assert len(x) == len(want) and np.abs(x/gain - want).max() < 1e-4, (mcs, sgi, agg)
            sent.append((f, x))
    got = receive(channel([x[:, None]/gain for _, x in sent[:6]], rng, cfo=120e3/(40e6 if wide else 20e6)), wide=wide)
    assert good(got, "psdu") == body([f for f, _ in sent[:6]])
    with pytest.raises(ValueError, match="only receives"):
        rp.profile.load("ieee80211n/ht_mixed").tx()({"ht_ldpc": np.zeros(80, bool)}, fields={"htsig": {"mcs": 0, "ldpc": 1}},
                                                    rate=20e6)
