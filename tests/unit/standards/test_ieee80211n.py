"""IEEE 802.11n (D11.0 clause 20): the LDPC matrices, the HT definitions, and ieee80211n/ht_mixed against a transmitter
written here from the standard's formulas (nothing of the profile's definitions in it)"""
import zlib

import numpy as np
import pytest

import rpps as rp

# ---- LDPC

@pytest.mark.parametrize("n", [648, 1296, 1944])
@pytest.mark.parametrize("rate", ["1_2", "2_3", "3_4", "5_6"])
def test_ieee80211n_ldpc(n, rate, rng):
    """Systematic, of table 20-14's sizes, the parity part table R's dual diagonal, and decoding in noise"""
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

# ---- the transmitter, from the standard

def crc8(bits):
    """20.3.9.4.4: x^8+x^2+x+1, all ones to start, sent inverted, c7 first"""
    reg = 0xFF
    for b in bits:
        top = (reg >> 7) ^ int(b)
        reg = ((reg << 1) & 0xFF) ^ (0x07 if top else 0)
    return [((reg ^ 0xFF) >> i) & 1 for i in range(7, -1, -1)]

def test_ieee80211n_htsig_crc():
    """The standard's example, and the definition's check"""
    m = [int(c) for c in "1111000100100110000000001110000000"]
    assert crc8(m) == [1, 0, 1, 0, 1, 0, 0, 0]
    assert list(rp.link.load("header/ieee80211n_htsig").crc.field(np.array(m, bool))) == crc8(m)

def lsb(v, n):
    return [(v >> i) & 1 for i in range(n)]

def scramble(bits, seed):
    """17.3.5.4: x^7 + x^4 + 1"""
    s = lsb(seed, 7)
    out = []
    for b in bits:
        f = s[6] ^ s[3]
        s = [f] + s[:6]
        out.append(int(b) ^ f)
    return np.array(out, np.uint8)

def convolve(bits, rate="1_2"):
    """K = 7, g0 = 133, g1 = 171 (octal), punctured (17.3.5.6; rate 5/6 figure 20-11)"""
    x = np.concatenate((np.zeros(6, np.uint8), np.asarray(bits, np.uint8)))
    taps = lambda g: [int(c) for c in f"{g:07b}"]
    a, b = (sum(t*x[6 - d:len(x) - d] for d, t in enumerate(taps(g))) % 2 for g in (0o133, 0o171))
    keep = {"1_2": ([1], [1]), "2_3": ([1, 1], [1, 0]), "3_4": ([1, 1, 0], [1, 0, 1]),
            "5_6": ([1, 1, 0, 1, 0], [1, 0, 1, 0, 1])}[rate]
    out = []
    for i in range(len(a)):
        for c, k in zip((a, b), keep):
            if k[i % len(k)]:
                out.append(c[i])
    return np.array(out, np.uint8)

def interleave(bits, ncbps, nbpsc, ncol):
    """17.3.5.6 (16 columns) and 20.3.11.7.3 (13 columns), one stream"""
    s, nrow = max(nbpsc//2, 1), ncbps//ncol
    out = np.zeros_like(bits)
    for block in range(len(bits)//ncbps):
        for k in range(ncbps):
            i = nrow*(k % ncol) + k//ncol
            j = s*(i//s) + (i + ncbps - ncol*i//ncbps) % s
            out[block*ncbps + j] = bits[block*ncbps + k]
    return out

def modulate(bits, nbpsc):
    """17.3.5.7: Gray levels on each axis, the first half of the bits on I"""
    if nbpsc == 1:
        return 2.0*bits - 1 + 0j
    h = nbpsc//2
    levels = {1: {(0,): -1, (1,): 1}, 2: {(0, 0): -3, (0, 1): -1, (1, 1): 1, (1, 0): 3},
              3: {(0, 0, 0): -7, (0, 0, 1): -5, (0, 1, 1): -3, (0, 1, 0): -1, (1, 1, 0): 1, (1, 1, 1): 3, (1, 0, 1): 5,
                  (1, 0, 0): 7}}[h]
    norm = {2: 2, 4: 10, 6: 42}[nbpsc]
    b = bits.reshape(-1, nbpsc)
    return np.array([levels[tuple(r[:h])] + 1j*levels[tuple(r[h:])] for r in b.tolist()])/np.sqrt(norm)

# L-LTF, carriers -26 .. 26 (17.3.3)
LTF = [1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 0,
       1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1]
# L-STF: its 12 carriers (17.3.3), each (1 + j) or its negative, times sqrt(13/6)
STF = {-24: 1, -20: -1, -16: 1, -12: -1, -8: -1, -4: 1, 4: -1, 8: -1, 12: 1, 16: 1, 20: 1, 24: 1}
POLARITY = 1 - 2.0*scramble(np.zeros(127, int), 127)
PSI = [1, 1, 1, -1] # Table 20-18, one space-time stream

def ofdm(carriers, tones, length=80, prefix=16):
    grid = np.zeros(64, complex)
    for k, v in carriers.items():
        grid[k % 64] = v
    t = np.fft.ifft(grid)*64/np.sqrt(tones)
    return t[(np.arange(length) - prefix) % 64]

def legacy_symbol(d, p):
    data = [k for k in range(-26, 27) if k and abs(k) not in (7, 21)]
    c = dict(zip(data, d))
    c.update({k: POLARITY[p]*v for k, v in zip((-21, -7, 7, 21), (1, 1, 1, -1))})
    return ofdm(c, 52)

def preamble():
    stf = ofdm({k: v*(1 + 1j)*np.sqrt(13/6) for k, v in STF.items()}, 12, 160, 0)
    ltf = ofdm({k: LTF[k + 26] for k in range(-26, 27)}, 52, 160, 32)
    return np.concatenate((stf, ltf))

def burst(psdu, mcs=0, seed=93, **sig):
    """One HT mixed-format PPDU's samples (PSDU with its FCS); sig: HT-SIG fields to send otherwise"""
    mod, conv, nbpsc = [(1, "1_2", 1), (2, "1_2", 2), (2, "3_4", 2), (4, "1_2", 4), (4, "3_4", 4), (6, "2_3", 6),
                        (6, "3_4", 6), (6, "5_6", 6)][mcs]
    ncbps = 52*nbpsc
    ndbps = ncbps*int(conv[0])//int(conv[2])
    L = len(psdu)
    nsym = -(-(16 + 8*L + 6)//ndbps)
    bits = np.zeros(nsym*ndbps, np.uint8)
    bits[16:16 + 8*L] = np.unpackbits(np.frombuffer(psdu, np.uint8), bitorder="little")
    bits = scramble(bits, seed)
    bits[16 + 8*L:22 + 8*L] = 0
    coded = interleave(convolve(bits, conv), ncbps, nbpsc, 13)
    # L-SIG: 6 Mb/s, a length that covers the PPDU
    length = 3*(3 + nsym + 1) - 3
    lsig = [1, 1, 0, 1, 0] + lsb(length, 12)
    lsig += [sum(lsig) & 1] + [0]*6
    f = {"mcs": mcs, "cbw": 0, "length": L, "smoothing": 1, "not_sounding": 1, "reserved": 1, "aggregation": 0,
         "stbc": 0, "ldpc": 0, "short_gi": 0, "ness": 0, **sig}
    widths = (7, 1, 16, 1, 1, 1, 1, 2, 1, 1, 2)
    htsig = sum((lsb(v, n) for v, n in zip(f.values(), widths)), [])
    htsig += crc8(htsig) + [0]*6
    symbols = [preamble()]
    symbols.append(legacy_symbol(modulate(interleave(convolve(lsig), 48, 1, 16), 1), 0))
    sig_cells = 1j*modulate(interleave(convolve(htsig), 48, 1, 16), 1) # QBPSK
    symbols += [legacy_symbol(sig_cells[48*i:48*(i + 1)], 1 + i) for i in range(2)]
    symbols.append(ofdm({k: v*(1 + 1j)*np.sqrt(1/2) for k, v in STF.items()}, 12)) # HT-STF
    ht_ltf = {-28: 1, -27: 1, 27: -1, 28: -1, **{k: LTF[k + 26] for k in range(-26, 27) if k}} # 20.3.9.4.6
    symbols.append(ofdm(ht_ltf, 56))
    data = [k for k in range(-28, 29) if k and abs(k) not in (7, 21)]
    cells = modulate(coded, nbpsc).reshape(nsym, 52)
    for n in range(nsym):
        c = dict(zip(data, cells[n]))
        c.update({k: POLARITY[(n + 3) % 127]*PSI[(n + j) % 4] for j, k in enumerate((-21, -7, 7, 21))})
        symbols.append(ofdm(c, 56))
    return np.concatenate(symbols).astype(np.complex64)

def frame(rng, octets):
    body = rng.integers(0, 256, octets - 4, np.uint8).tobytes()
    return body + zlib.crc32(body).to_bytes(4, "little")

def channel(bursts, rng, snr_db=35, cfo=120e3/20e6, echoes=(1, 0, 0, 0.35j, 0, -0.15)):
    gap = np.zeros(1200, np.complex64)
    x = np.concatenate([gap, *[np.concatenate((b, gap)) for b in bursts]])
    x = np.convolve(x, np.array(echoes)/np.linalg.norm(echoes))
    x = x*np.exp(2j*np.pi*cfo*np.arange(len(x)) + 1j)
    sd = np.sqrt(np.mean(np.abs(bursts[0])**2)/10**(snr_db/10)/2)
    return (x + sd*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, cuts=None):
    run = rp.profile.load("ieee80211n/ht_mixed").rx()
    stream, at, got = None, 0, []
    for n in cuts if cuts is not None else [len(x)]:
        d = rp.Data(x[at:at + n], Fs=20e6, flush=at + n >= len(x), stream=stream)
        stream, at = d.stream, at + n
        run(d)
        got += run.take_messages()
        if at >= len(x):
            break
    assert at >= len(x)
    return got

def of_kind(got, kind):
    return [m for m in got if m.kind == kind]

# ---- definitions

@pytest.mark.parametrize("nbpsc", [1, 2, 4, 6])
@pytest.mark.parametrize("ncol,carriers", [(13, 52), (18, 108)])
def test_ieee80211n_interleaver(nbpsc, ncol, carriers, rng):
    ncbps = carriers*nbpsc
    bits = rng.integers(0, 2, 2*ncbps).astype(bool)
    code = rp.code.load("interleave/block/wifi_ht", ncbps=ncbps, nbpsc=nbpsc, ncol=ncol).encoder
    assert np.array_equal(code.encode(bits), interleave(bits, ncbps, nbpsc, ncol))

def test_ieee80211n_map():
    """Table 20-4's symbols on 20 MHz: 48 data carriers up to HT-SIG, 52 after the HT training"""
    m = rp.symbol.load_map("ieee80211n/20mhz")
    assert [len(m.symbol(l).data) for l in range(11)] == [0, 0, 0, 48, 48, 48, 0, 0, 52, 52, 52]
    assert len(m.symbol(7).training) == 56 and len(m.symbol(1).training) == 52
    for l in (8, 9, 12, 200):
        c = m.symbol(l)
        assert list(m.active[c.pilots]) == [-21, -7, 7, 21]
        n = l - 8
        assert np.allclose(c.values[c.pilots], [POLARITY[(n + 3) % 127]*PSI[(n + j) % 4] for j in range(4)])

def test_ieee80211n_mcs_table():
    t = rp.profile.table("ieee80211n/mcs")
    assert [r["mbps"] for r in t.rows.values()] == [6.5, 13, 19.5, 26, 39, 52, 58.5, 65]
    for r in t.rows.values():
        p, q = map(int, r["conv"].split("/")[1].split("_"))
        assert r["ncbps"] == 52*r["nbpsc"] and r["mbps"]*4 == r["ncbps"]*p/q
        assert rp.symbol.load(r["constellation"], r["mapping"]).bits_per_symbol == r["nbpsc"]

# ---- the profile

def test_ieee80211n_every_mcs():
    rng = np.random.default_rng(1)
    sent = [frame(rng, 60 + 37*mcs) for mcs in range(8)]
    x = channel([burst(f, mcs, seed=1 + 15*mcs) for mcs, f in enumerate(sent)], rng)
    got = receive(x)
    assert [bytes(m.payload) for m in of_kind(got, "psdu") if m.crc_ok] == [f[:-4] for f in sent]
    sig = of_kind(got, "htsig")
    assert [(m.crc_ok, m.fields["mcs"], m.fields["length"]) for m in sig] == [(True, i, len(f)) for i, f in enumerate(sent)]
    assert not of_kind(got, "ampdu")

def test_ieee80211n_noise():
    """MCS 0 at 8 dB and MCS 4 at 22 dB carrier-to-noise through the echoes (every one of 10 seeds decodes 2 dB lower)"""
    rng = np.random.default_rng(2)
    for mcs, snr in ((0, 8), (4, 22)):
        sent = [frame(rng, 200) for _ in range(3)]
        got = receive(channel([burst(f, mcs) for f in sent], rng, snr))
        assert [bytes(m.payload) for m in of_kind(got, "psdu") if m.crc_ok] == [f[:-4] for f in sent]

def test_ieee80211n_aggregate_and_unsupported():
    """An aggregated PPDU's PSDU comes out as sent; a PPDU the profile does not read gives its HT-SIG alone; an 802.11a
    burst's HT-SIG fails its CRC"""
    rng = np.random.default_rng(3)
    ampdu, other, plain = frame(rng, 120), frame(rng, 80), frame(rng, 90)
    legacy = ofdm_a(frame(rng, 100))
    x = channel([burst(ampdu, 2, aggregation=1), burst(other, 1, short_gi=1), legacy, burst(plain, 1)], rng)
    got = receive(x)
    assert [bytes(m.payload) for m in of_kind(got, "ampdu")] == [ampdu]
    assert [bytes(m.payload) for m in of_kind(got, "psdu") if m.crc_ok] == [plain[:-4]]
    assert [m.crc_ok for m in of_kind(got, "htsig")] == [True, True, False, True]
    assert len(of_kind(got, "psdu")) == 1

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
    cells = modulate(interleave(convolve(np.concatenate((sig, bits))), 48, 1, 16), 1).reshape(-1, 48)
    return np.concatenate([preamble()] + [legacy_symbol(c, i % 127) for i, c in enumerate(cells)]).astype(np.complex64)

def test_ieee80211n_any_block_cut():
    rng = np.random.default_rng(4)
    sent = [frame(rng, 100), frame(rng, 150)]
    x = channel([burst(sent[0], 3), burst(sent[1], 7)], rng)
    whole = receive(x)
    cuts = [0, 1, 79, 0] + [1013]*(len(x)//1013 + 1)
    cut = receive(x, cuts)
    key = lambda got: [(m.kind, m.crc_ok, bytes(m.payload) if m.payload is not None else None) for m in got]
    assert key(cut) == key(whole)
    assert [bytes(m.payload) for m in of_kind(whole, "psdu") if m.crc_ok] == [f[:-4] for f in sent]
