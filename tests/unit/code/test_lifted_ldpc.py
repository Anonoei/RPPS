"""A lifted LDPC code with rate matching (rpps.code.types.lifted_ldpc) against 3GPP TS 38.212 5.2.2, 5.3.2, 5.4.2"""
import sys

import numpy as np
import pytest

import rpps as rp

nl = sys.modules["rpps.code.types.lifted_ldpc"] # (the package's name lifted_ldpc is the class)

def definition(bg):
    return rp._config.read(rp._config.find("fec", f"ldpc/nr_bg{bg}", "block"))

SETS = definition(1)["sets"]

def graph(bg):
    return rp._config.read(rp._config.find("fec", f"ldpc/nr_bg{bg}", "block"))["graph"]

@pytest.mark.parametrize("bg,rows,entries,first", [(1, 46, 316, 22), (2, 42, 197, 10)])
def test_base_graphs_are_the_tables(bg, rows, entries, first):
    """Tables 5.3.2-2 / 5.3.2-3: the row count, the entries, the core of four rows, and an identity ending every row past
    it (column `first` + i, V = 0 in every set)"""
    g = graph(bg)
    assert len(g) == rows and sum(map(len, g)) == entries
    for i, row in enumerate(g):
        assert all(a[0] < b[0] for a, b in zip(row, row[1:])) and all(len(e) == 9 for e in row)
        if i >= 4:
            assert row[-1] == [first + i] + [0]*8 and row[-2][0] < first + 4
    assert [len(r) for r in g[:4]] == ([19]*4 if bg == 1 else [8, 10, 8, 10])
    assert g[0][0] == ([0, 250, 307, 73, 223, 211, 294, 0, 135] if bg == 1 else [0, 9, 174, 0, 72, 3, 156, 143, 145])

@pytest.mark.parametrize("bg", [1, 2])
@pytest.mark.parametrize("Z", [s[1] for s in SETS]) # One lifting size from each set
def test_codewords_satisfy_every_check(bg, Z, rng):
    ks = definition(bg)["systematic"]
    code = rp.code.load(f"block/ldpc/nr_bg{bg}", kp=ks*Z, e=3*ks*Z, z=Z).encoder
    assert code.Z == Z
    c = rng.integers(0, 2, (2, code.K)).astype(np.uint8)
    assert not code.syndrome(code.codeword(c).astype(bool)).any()

def blocks(B, bg=1, G=None):
    return rp.code.load("block/segmented/nr_transport", B=B, G=G or 2*B, bg=bg).encoder

def test_segmentation():
    """5.2.2: one block up to 8448 (3840) bits, else ceil(B/(Kcb - 24)) of them with CRC24B each"""
    one, two = blocks(8448), blocks(8449)
    assert len(one.blocks) == 1 and one.check is None
    assert one.blocks[0].encoder.kp == 8448 and one.blocks[0].encoder.Z == 384
    assert len(two.blocks) == 2 and two.check.width == 24
    b = two.blocks[0].encoder
    assert (b.kp, b.K, b.Z) == (4249, 4576, 208) # ceil((8449 + 48)/2) bits each, 22 Z >= 4249
    assert blocks(100, bg=2).blocks[0].encoder.Z == 18 # Kb 6: 6 Z >= 100
    assert len(blocks(3841, bg=2).blocks) == 2

def test_the_blocks_share_the_bits_sent_in_whole_symbols():
    """5.4.2.1: G/qm symbols over C blocks, the last ones taking one more"""
    code = rp.code.load("block/segmented/nr_transport", B=20000, G=30004, qm=4).encoder
    e = [n for _, n in code.sizes]
    assert sum(e) == 30004 and all(v % 4 == 0 for v in e) and e == sorted(e) and e[-1] - e[0] == 4

def test_a_segmented_block_decodes_and_says_which_failed(rng):
    code = rp.code.load("block/segmented/nr_transport", B=12000, G=24000)
    m = rng.integers(0, 2, 12000).astype(bool)
    x = code.encoder.encode(m)
    assert len(x) == 24000
    llr = 2*((1 - 2.0*x) + rng.normal(0, 0.5, len(x)))/0.25
    out, err = code.decoder.decode(llr, status=True)
    assert np.array_equal(out, m) and list(err >= 0) == [True]
    llr[:9000] = rng.normal(0, 1, 9000) # (the first block lost)
    _, err = code.decoder.decode(llr, status=True)
    assert list(err) == [-1]

def test_rate_matching_skips_the_filler_and_starts_at_k0():
    c = rp.code.load("block/ldpc/nr_bg2", kp=150, e=2000).encoder # Kb 6: Z 26, K = 10 Z = 260: 110 filler bits
    assert (c.Z, c.K) == (26, 260)
    sent = set(c.index.tolist())
    assert not sent & set(range(150, 260)) and not sent & set(range(52)) # Filler, and the punctured first 2 Z
    assert c.index[0] == 52
    c1 = rp.code.load("block/ldpc/nr_bg2", kp=150, e=200, rv=1).encoder
    assert c1.index[0] == 52 + 13*1300//(50*26)*26 # k0 = floor(13 Ncb / 50 Z) Z, Ncb = N = 50 Z

def test_bit_interleaver_groups_by_modulation_order():
    a = rp.code.load("block/ldpc/nr_bg2", kp=150, e=400).encoder
    b = rp.code.load("block/ldpc/nr_bg2", kp=150, e=400, qm=4).encoder
    assert np.array_equal(b.index, a.index.reshape(4, 100).T.reshape(-1)) # f[i + 4j] = e[100 i + j]

@pytest.mark.parametrize("bg,kp,e,rv", [(2, 200, 600, 0), (1, 3000, 6000, 0), (2, 1000, 4000, 2), (1, 3000, 9000, 3)])
def test_decodes_through_noise(bg, kp, e, rv, rng):
    c = rp.code.load(f"block/ldpc/nr_bg{bg}", kp=kp, e=e, qm=2, rv=rv)
    m = rng.integers(0, 2, kp).astype(bool)
    x = c.encoder.encode(m)
    llr = 2*((1 - 2.0*x) + rng.normal(0, 0.6, len(x)))/0.36
    out, err = c.decoder.decode(llr, status=True)
    assert np.array_equal(out, m) and err[0] >= 0

# ---- against py3gpp (tests/vectors/nr_py3gpp.json: what it is in its "source")

import json

from support.paths import VECTORS as VECTOR_DIR

VECTORS = json.loads((VECTOR_DIR/"nr_py3gpp.json").read_text())

@pytest.mark.parametrize("v", VECTORS["ldpc"], ids=lambda v: f"bg{v['bg']}_k{v['kp']}_rv{v['rv']}")
def test_ldpc_matches_py3gpp(v):
    """The block's bits through the code and rate matching (redundancy version, filler, the modulation's interleaver)"""
    c = np.unpackbits(np.frombuffer(bytes.fromhex(v["c"]), np.uint8))[:v["kp"]]
    code = rp.code.load(f"block/ldpc/nr_bg{v['bg']}", kp=v["kp"], e=v["E"], rv=v["rv"], qm=v["qm"]).encoder
    assert code.K == v["k"]
    e = np.unpackbits(np.frombuffer(bytes.fromhex(v["e"]), np.uint8))[:v["E"]]
    assert np.array_equal(code.encode(c).astype(np.uint8), e)

def test_limited_buffer_and_harq_combining(rng):
    """5.4.2.1: N_cb = min(N, floor(TBS_LBRM / (C 2/3))); every redundancy version reads the buffer from its own start, and
    versions added together decode what one of them, too weak alone, could not"""
    kp = 3000
    full = rp.code.load("block/ldpc/nr_bg1", kp=kp, e=4000).encoder
    assert full.ncb == full.Nd == 66*full.Z
    lim = rp.code.load("block/ldpc/nr_bg1", kp=kp, e=4000, lbrm=12000, blocks=2).encoder
    assert lim.ncb == 12000*3//4 == 9000 and lim.index.max() < 2*lim.Z + 9000
    assert not np.array_equal(lim.index_of(0), lim.index_of(2))
    m = rng.integers(0, 2, kp).astype(bool)
    parts = []
    for rv in (0, 2, 3, 1):
        code = rp.code.load("block/ldpc/nr_bg1", kp=kp, e=2800, rv=rv).encoder
        tx = code.encode(m)
        parts.append(((1 - 2.0*tx)*1.0 + rng.normal(0, 0.95, len(tx)), rv))
    ref = rp.code.load("block/ldpc/nr_bg1", kp=kp, e=2800).encoder
    one, ok1 = ref.harq(parts[:1])
    allv, ok = ref.harq(parts)
    assert ok and np.array_equal(allv.astype(bool), m)
    assert not (ok1 and np.array_equal(one.astype(bool), m))
