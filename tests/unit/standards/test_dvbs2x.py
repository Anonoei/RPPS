"""DVB-S2X (EN 302 307-2): the LDPC, BCH, interleaver and constellation definitions, the VL-SNR coding side, and its profile"""
import numpy as np
import pytest

import rpps as rp
from support.dvbs2 import KNOWN

TABLE = "dvbs2x/modcod"

def s2x_rows():
    return {k: r for k, r in rp.profile.table(TABLE).rows.items() if k[0] == 1}

def pls(key):
    return 128 + 4*key[1] + 2*key[2]

def parts(row):
    c = rp.symbol.load(row["constellation"], mapping=row["mapping"], **(row["params"] or {}))
    ldpc, bch = (rp.code.load("block/" + row[k]).encoder for k in ("ldpc", "bch"))
    il = rp.code.load("interleave/" + row["interleaver"]).encoder if row["interleaver"] else None
    return c, il, ldpc, bch

def codes():
    return sorted(n for n in rp.code.ls()["block/ldpc"] if n.startswith(("dvbs2x_64800_", "dvbs2x_16200_", "dvbs2x_32400_"))
                  and not n.endswith("_128apsk"))

def definition(name):
    return rp._config.read(rp._config.find("fec", name, "block"))

def test_dvbs2x_table_modcods():
    """Table 17a less VL-SNR; DVB-S2's rows are those of dvbs2/modcod"""
    t = rp.profile.table(TABLE)
    assert sorted(map(pls, s2x_rows())) == [*range(132, 175, 2), 178, 180, 182, 184, 186, 190, 194, 198,
                                           200, 202, *range(204, 249, 2)]
    s2 = rp.profile.table("dvbs2/modcod")
    assert {k[1:]: {c: v for c, v in r.items() if c != "s2x"} for k, r in t.rows.items() if k[0] == 0} == s2.rows
    assert t.row({"s2x": 1, "modcod": 31, "short": 1}) is None

@pytest.mark.parametrize("key", sorted(s2x_rows()), ids=lambda k: str(pls(k)))
def test_dvbs2x_row_fits_together(key):
    row = s2x_rows()[key]
    c, il, ldpc, bch = parts(row)
    n = ldpc.den
    padded = c.order == 128 # 128APSK: 6 zeros after the codeword, 84 ones after the interleaver (5.3.2, 5.3.3)
    assert n == (16200 if pls(key) >= 216 else 64800) + 6*padded
    assert bch.den == ldpc.num and bch.num == row["kbch"]
    assert row["slots"]*90*c.bits_per_symbol == n + 84*padded
    assert il is None if c.order == 4 else (il.num, il.den) == (n, n + 84*padded)
    assert c.order == len(np.unique(c.points)) and np.isclose(np.mean(np.abs(c.points)**2), 1)
    for turned in (-c.points, np.conj(c.points)): # (every one of these constellations has both axes' symmetry)
        assert np.max(np.min(np.abs(turned[:, None] - c.points[None, :]), axis=1)) < 1e-3

def test_dvbs2x_constellations_are_not_blind_candidates():
    """The default candidates of a blind detection are generic sets, loadable without parameters"""
    assert not [n for n in rp.sync.acquire.candidates() if n.startswith("dvbs2")]

def test_dvbs2x_every_ldpc_code_is_listed():
    got = codes()
    got = [n for n in got if "vlsnr" not in n]
    assert [sum(f"_{n}_" in c for c in got) for n in (64800, 32400, 16200)] == [24, 3, 7]

@pytest.mark.parametrize("name", [n for n in codes() if "vlsnr" not in n])
def test_dvbs2x_ldpc_encodes_to_its_parity_checks(name, rng):
    d = definition(name)
    m = d["n"] - d["k"]
    assert len(d["table"]) == d["k"]//360 and m % 360 == 0
    assert all(len(set(r)) == len(r) and 0 <= min(r) and max(r) < m for r in d["table"])
    code = rp.code.load("block/ldpc/" + name).encoder
    assert (code.num, code.den) == (d["k"], d["n"])
    u = rng.integers(0, 2, code.num).astype(bool)
    w = code.encode(u)
    assert np.array_equal(w[:code.num], u)
    starts = np.cumsum([0] + [len(c) for c in code.checks[:-1]])
    assert len(code.checks) == m and not np.bitwise_xor.reduceat(w[np.concatenate(code.checks)], starts).any()

# One of each constellation and frame size; the ideal Es/N0 [dB] of EN 302 307-2 tables 20a, 20c
NOISE = [(132, -2.03), (138, 4.73), (146, 7.49), (148, 5.97), (154, 7.51), (158, 7.41), (164, 8.43), (174, 11.10),
         (178, 11.75), (184, 13.98), (186, 14.81), (190, 15.47), (204, 16.98), (206, 17.24), (212, 18.84),
         (214, 19.57), (200, 17.73), (202, 18.53),
         (216, -2.50), (232, 5.52), (244, 9.81), (246, 11.41)]

@pytest.mark.parametrize("value,esn0", NOISE)
def test_dvbs2x_code_chain_in_noise(value, esn0):
    """BCH, LDPC, interleaver and constellation decode a frame 2 dB above the standard's ideal threshold (measured over
    12 seeds; 1 dB below the threshold none of the MODCODs decodes). The LDPC alone may leave the low rates a few bits
    for the BCH (min-sum)"""
    row = s2x_rows()[(1, (value - 128) >> 2, ((value - 128) >> 1) & 1)]
    c, il, ldpc, bch = parts(row)
    rng = np.random.default_rng(value)
    u = rng.integers(0, 2, bch.num).astype(bool)
    w = ldpc.encode(bch.encode(u))
    y = c.modulate(il.encode(w) if il else w)
    sigma = np.sqrt(10**(-(esn0 + 2.0)/10)/2)
    y = y + sigma*(rng.normal(size=len(y)) + 1j*rng.normal(size=len(y)))
    llr = c.llr(y, noise_var=2*sigma**2)
    if il:
        llr = il.decode(llr, status=True)[0]
    v = ldpc.decode(llr)
    assert np.array_equal(np.asarray(bch.decode(v)).astype(bool), u)

def test_dvbs2x_128apsk_padding(rng):
    """128APSK as clauses 5.3.2, 5.3.3 say, built here from the codeword: 6 zeros, 7 columns of 9258 written by column
    and read by row in the pattern's order, 84 ones; then 103 slots"""
    ldpc = rp.code.load("block/ldpc/dvbs2x_64800_135_180").encoder
    u = rng.integers(0, 2, ldpc.num).astype(bool)
    columns = np.concatenate((ldpc.encode(u), np.zeros(6, bool))).reshape(7, 9258)
    want = np.concatenate((columns[[4, 2, 5, 0, 3, 1, 6]].T.reshape(-1), np.ones(84, bool)))
    sent = rp.code.load("interleave/block/dvbs2x_128apsk_4250316").encoder.encode(
        rp.code.load("block/ldpc/dvbs2x_64800_135_180_128apsk").encoder.encode(u))
    assert np.array_equal(sent, want) and len(sent) == 103*90*7
    c = rp.symbol.load("apsk/dvbs2x_128apsk", rate="135/180")
    # Table 14b: label 0 at R1, 83/1260 pi; label 1 at R6 = 3.819 R1, 11/105 pi; q (the first bit) conjugates, p (the next)
    # mirrors in the imaginary axis
    r1 = abs(c.points[0])
    assert np.allclose(c.points[0], r1*np.exp(1j*np.pi*83/1260)) and np.allclose(c.points[1], 3.819*r1*np.exp(1j*np.pi*11/105))
    assert np.allclose(c.points[64:], np.conj(c.points[:64])) and np.allclose(c.points[32:64], -np.conj(c.points[:32]))
    assert len(np.unique(np.round(np.abs(c.points)/r1, 3))) == 6

# ---- VL-SNR: the coding side (no profile reads these frames)

# Table 19a: Xs, P, Xp of each code, and table 19b-d's mother code
VLSNR = {"qpsk_2_9": ("dvbs2x_64800_2_9", 0, 15, 3240), "medium_1_5": ("dvbs2x_32400_1_5", 640, 25, 980),
         "medium_11_45": ("dvbs2x_32400_11_45", 0, 15, 1620), "medium_1_3": ("dvbs2x_32400_1_3", 0, 13, 1620),
         "short_sf2_1_5": ("dvbs2_16200_1_4", 560, 30, 250), "short_sf2_11_45": ("dvbs2x_16200_11_45", 0, 15, 810),
         "short_1_5": ("dvbs2_16200_1_4", 0, 10, 1224), "short_4_15": ("dvbs2x_16200_4_15", 0, 8, 1224),
         "short_1_3": ("dvbs2_16200_1_3", 0, 8, 1224)}

def vlsnr_rows():
    return sorted(rp.profile.table("dvbs2x/vlsnr").rows.values(), key=lambda r: r["index"])

def punctured(name, u):
    """A VL-SNR FECFRAME of message u as clause 5.5.2.6 builds it from the mother code"""
    parent, xs, p, xp = VLSNR[name]
    mother = rp.code.load("block/ldpc/" + parent).encoder
    w = mother.encode(np.concatenate((np.zeros(xs, bool), u)))
    keep = np.ones(len(w), bool)
    keep[:xs] = False
    keep[mother.num + p*np.arange(xp)] = False
    return w[keep]

@pytest.mark.parametrize("name", sorted(VLSNR))
def test_dvbs2x_vlsnr_ldpc(name, rng):
    code = rp.code.load("block/ldpc/dvbs2x_vlsnr_" + name).encoder
    u = rng.integers(0, 2, code.num).astype(bool)
    assert np.array_equal(code.encode(u), punctured(name, u)) and code.den == len(punctured(name, u))

def test_dvbs2x_vlsnr_table_fits():
    rows = vlsnr_rows()
    assert [r["index"] for r in rows] == [0, 1, 2, 3, 4, 5, 9, 10, 11]
    for r in rows:
        ldpc, bch = (rp.code.load("block/" + r[k]).encoder for k in ("ldpc", "bch"))
        c = rp.symbol.load(r["constellation"])
        factor = rp.code.load("block/" + r["spread"]).encoder.den if r["spread"] else 1
        assert (bch.num, bch.den) == (r["kbch"], ldpc.num)
        assert ldpc.den*factor == r["data"]*c.bits_per_symbol
        layout = rp.symbol.load_layout(r["layout"])
        assert layout.data == r["data"]
        # The PLFRAME is as long as the DVB-S2 frame whose PLS length a legacy receiver takes it for (figures 17, 18)
        assert 90 + 900 + layout.frame(0).total == (33282, 16686)[r["set"] - 1]

def test_dvbs2x_vlsnr_header(rng):
    """The 900-symbol header: 00, the 16 rows of 56 bits each inverted by its sequence, 00, pi/2-BPSK; every row of the
    table decodes through noise at -10 dB Es/N0"""
    h = rp.symbol.load_header("dvbs2x_vlsnr")
    assert h.length == 900
    first = "11111011111100100011111010000011011111111001101111000100"
    for r in vlsnr_rows():
        sent = h.encode_fields(r)
        bits = np.array([int((s*np.exp(-1j*(np.pi/4 + np.pi/2*(i % 2)))).real < 0) for i, s in enumerate(sent)])
        assert not bits[:2].any() and not bits[-2:].any()
        # Table 18b's sequence 0 (all +) keeps the rows; the second row's sign is the sequence's second
        flip = bits[2:58] ^ np.array([int(b) for b in first])
        assert flip.all() == bool(r["inverted"]) and flip.any() == bool(r["inverted"])
        noisy = sent + np.sqrt(10/2)*(rng.normal(size=900) + 1j*rng.normal(size=900))
        fields, errors = h.decode_fields(noisy)
        assert fields == {"inverted": r["inverted"], "walsh": r["walsh"]} and errors <= h.max_errors

def test_dvbs2x_vlsnr_set1_qpsk_frame(rng):
    """A VL-SNR QPSK 2/9 frame, built here as clauses 5.5.2-5.5.4 say (the scrambling sequence reset after the PLHEADER
    and counting, unused, over the 900-symbol header, as GNU Radio's gr-dtv sends it), read by the definitions"""
    row = vlsnr_rows()[0]
    bch, ldpc = (rp.code.load("block/" + row[k]).encoder for k in ("bch", "ldpc"))
    u = rng.integers(0, 2, bch.num).astype(bool)
    w = punctured("qpsk_2_9", bch.encode(u))
    qpsk = rp.symbol.load("psk/qpsk", mapping="dvb-s2")
    data = qpsk.modulate(w)
    pilot = (1 + 1j)/np.sqrt(2)
    parts, i = [data[:540], np.full(36, pilot)], 540
    for size, extra in [(703, 34)]*18 + [(702, 36)]*3:
        for n in (extra, 36):
            parts += [data[i:i + size], np.full(n, pilot)]
            i += size
    parts.append(data[i:])
    frame = np.concatenate(parts)
    assert len(frame) == 32292 and i + 720 == len(data)
    z = rp.sequence.load("dvbs2_pl").bits(900 + len(frame) + 131072).astype(int)
    n = 900 + np.arange(len(frame))
    sent = frame*1j**(2*z[n + 131072] + z[n])
    y = sent + np.sqrt(10**(0.15)/2)*(rng.normal(size=len(frame)) + 1j*rng.normal(size=len(frame))) # Es/N0 -1.5 dB

    pl = rp.symbol.PhaseScramble(rp.sequence.load("dvbs2_pl"), offsets=[131072 + 900, 900], step=90)
    z = rp.Data(y.astype(np.complex64), Fs=1.0, sps=1) / pl
    z = z / rp.symbol.Pilots(row["layout"])
    llr = qpsk.llr(np.asarray(z.data), noise_var=10**(0.15))
    assert np.array_equal(np.asarray(bch.decode(ldpc.decode(llr))).astype(bool), u)

# Es/N0 [dB] by table 18b index, with ideal synchronisation: 0.5 dB above the lowest at which 10 of 10 seeds decoded
# (0.4 to 1.9 dB above the standard's ideal figures, tables 20a-20c)
VLSNR_NOISE = {0: -0.5, 1: -4.5, 2: -4.0, 3: -2.5, 4: -8.0, 5: -7.0, 9: -4.5, 10: -4.0, 11: -2.5}

@pytest.mark.parametrize("index", [r["index"] for r in vlsnr_rows()])
def test_dvbs2x_vlsnr_code_chain_in_noise(index):
    """BCH, shortened and punctured LDPC, spreading and (pi/2-)BPSK or QPSK decode in noise"""
    row = next(r for r in vlsnr_rows() if r["index"] == index)
    bch, ldpc = (rp.code.load("block/" + row[k]).encoder for k in ("bch", "ldpc"))
    c = rp.symbol.load(row["constellation"])
    spread = rp.code.load("block/" + row["spread"]).encoder if row["spread"] else None
    rng = np.random.default_rng(index)
    u = rng.integers(0, 2, bch.num).astype(bool)
    w = ldpc.encode(bch.encode(u))
    y = c.modulate(spread.encode(w) if spread else w)
    var = 10**(-VLSNR_NOISE[index]/10)
    y = y + np.sqrt(var/2)*(rng.normal(size=len(y)) + 1j*rng.normal(size=len(y)))
    llr = c.llr(y, noise_var=var)
    if spread:
        llr = llr.reshape(-1, spread.den).sum(axis=1) # Soft combining (the repeat code adds them before deciding)
    assert np.array_equal(np.asarray(bch.decode(ldpc.decode(llr))).astype(bool), u)

# ---- the profile

def frames_of(values):
    return [{"s2x": 0, "modcod": 4, "short": 0, "pilots": 1} if v == 0 else
            {"s2x": 1, "modcod": (v - 128) >> 2, "short": ((v - 128) >> 1) & 1, "pilots": v & 1} for v in values]

def signal(values, seed):
    p = rp.profile.load("dvbs2x/normal", sync=KNOWN)
    t = rp.profile.table(TABLE)
    frames = frames_of(values)
    dfl = [t.row(f)["kbch"] - 80 for f in frames]
    data = np.random.default_rng(seed).integers(0, 2, sum(dfl)).astype(bool)
    o = p.tx()(rp.Data(data, Fs=1e6, sps=1, flush=True), fields=frames)
    x = np.concatenate((o.data, np.zeros(200, np.complex64)))
    rng = np.random.default_rng(seed + 1)
    x = x*np.exp(0.7j) + 0.003*(rng.normal(size=len(x)) + 1j*rng.normal(size=len(x)))
    return p, x.astype(np.complex64), o, data, frames

@pytest.mark.parametrize("values", [(133, 0, 139, 147), (149, 159, 175, 0), (179, 185, 187, 191),
                                    (205, 207, 213, 0), (217, 233, 245, 249), (132, 216, 214, 248),
                                    (200, 203, 0, 201)])
def test_dvbs2x_loopback(values):
    """VCM across both standards, normal and short frames, with and without pilots (0: a DVB-S2 frame)"""
    p, x, o, data, frames = signal(values, values[0])
    out = p.rx()(rp.Data(x, Fs=o.Fs, sps=4, delay=o.delay, flush=True))
    assert np.array_equal(np.asarray(out.data).astype(bool), data)
    got = [(f["s2x"], f["modcod"], f["short"], f["pilots"]) for _, f, _ in out.stream.control.fields("pls")]
    assert got == [(f["s2x"], f["modcod"], f["short"], f["pilots"]) for f in frames]
    assert out.stream.est["dvbs2_bb"]["crc_failed"] == 0

def test_dvbs2x_any_block_cut():
    p, x, o, data, _ = signal((139, 217, 0, 179), 3)
    rx, st, outs = p.rx(), None, []
    for a in range(0, len(x), 30011):
        d = rp.Data(x[a:a + 30011], Fs=o.Fs, sps=4, delay=o.delay, stream=st, flush=a + 30011 >= len(x))
        st = d.stream
        outs.append(np.asarray(rx(d).data).astype(bool))
    assert np.array_equal(np.concatenate(outs), data)

def test_dvbs2x_parallel_region():
    """The profile's parallel region: the same output as the serial runner"""
    p, x, o, data, _ = signal((139, 217, 0, 179, 205), 5)
    rx = p.rx(parallel=rp.parallel.Parallel("thread", workers=2))
    out = rx(rp.Data(x, Fs=o.Fs, sps=4, delay=o.delay, flush=True))
    rx.close()
    assert np.array_equal(np.asarray(out.data).astype(bool), data)

def test_dvbs2x_blind_timing():
    """The profile's own timing recovery, on frames of the transmit defaults"""
    p = rp.profile.load("dvbs2x/normal")
    n = rp.profile.table(TABLE).row({"s2x": 1, "modcod": 1, "short": 0})["kbch"] - 80
    data = np.random.default_rng(7).integers(0, 2, 3*n).astype(bool)
    o = p.tx()(rp.Data(data, Fs=1e6, sps=1, flush=True))
    x = np.concatenate((np.zeros(1000, np.complex64), o.data, np.zeros(200, np.complex64)))
    rng = np.random.default_rng(8)
    x = x*np.exp(0.7j) + 0.05*(rng.normal(size=len(x)) + 1j*rng.normal(size=len(x)))
    out = p.rx()(rp.Data(x.astype(np.complex64), Fs=o.Fs, sps=4, delay=o.delay, flush=True))
    assert np.array_equal(np.asarray(out.data).astype(bool), data)
    assert all(f["s2x"] == 1 and f["modcod"] == 1 for _, f, _ in out.stream.control.fields("pls"))
