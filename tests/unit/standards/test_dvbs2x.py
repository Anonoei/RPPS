"""DVB-S2X (EN 302 307-2): the LDPC, BCH, interleaver and constellation definitions, and its profile"""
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
    return sorted(n for n in rp.code.ls()["block/ldpc"] if n.startswith(("dvbs2x_64800_", "dvbs2x_16200_")))

def definition(name):
    return rp._config.read(rp._config.find("fec", name, "block"))

def test_dvbs2x_table_modcods():
    """Table 17a less VL-SNR and 128APSK; DVB-S2's rows are those of dvbs2/modcod"""
    t = rp.profile.table(TABLE)
    assert sorted(map(pls, s2x_rows())) == [*range(132, 175, 2), 178, 180, 182, 184, 186, 190, 194, 198,
                                           *range(204, 249, 2)]
    s2 = rp.profile.table("dvbs2/modcod")
    assert {k[1:]: {c: v for c, v in r.items() if c != "s2x"} for k, r in t.rows.items() if k[0] == 0} == s2.rows
    assert t.row({"s2x": 1, "modcod": 31, "short": 1}) is None

@pytest.mark.parametrize("key", sorted(s2x_rows()), ids=lambda k: str(pls(k)))
def test_dvbs2x_row_fits_together(key):
    row = s2x_rows()[key]
    c, il, ldpc, bch = parts(row)
    n = ldpc.den
    assert n == (16200 if pls(key) >= 216 else 64800)
    assert bch.den == ldpc.num and bch.num == row["kbch"]
    assert row["slots"]*90*c.bits_per_symbol == n
    assert il is None if c.order == 4 else il.den == n
    assert c.order == len(np.unique(c.points)) and np.isclose(np.mean(np.abs(c.points)**2), 1)
    for turned in (-c.points, np.conj(c.points)): # (every one of these constellations has both axes' symmetry)
        assert np.max(np.min(np.abs(turned[:, None] - c.points[None, :]), axis=1)) < 1e-3

def test_dvbs2x_constellations_are_not_blind_candidates():
    """The default candidates of a blind detection are generic sets, loadable without parameters"""
    assert not [n for n in rp.sync.acquire.candidates() if n.startswith("dvbs2")]

def test_dvbs2x_every_ldpc_code_is_listed():
    got = codes()
    assert sum("_64800_" in n for n in got) == 24 and sum("_16200_" in n for n in got) == 7

@pytest.mark.parametrize("name", codes())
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
         (214, 19.57), (216, -2.50), (232, 5.52), (244, 9.81), (246, 11.41)]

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
                                    (205, 207, 213, 0), (217, 233, 245, 249), (132, 216, 214, 248)])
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
