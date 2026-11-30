"""The DVB-T2 frame's definitions against EN 302 755's own arithmetic and examples: cells a symbol (tables 47-49), the
P1 symbol's worked example, the bit and cell interleavers' examples, the pipes' codes"""
import numpy as np
import pytest

import rpps as rp
from rpps import _config

P2 = {"1k": 558, "2k": 1118, "4k": 2236, "8k": 4472, "16k": 8944, "32k": 22432} # table 47
NP2 = {"1k": 16, "2k": 8, "4k": 4, "8k": 2, "16k": 1, "32k": 1}
TONES = {"1k": 10, "2k": 18, "4k": 36, "8k": 72, "16k": 144, "32k": 288}
# fft, extended: pilot pattern: (C_data, table 48; N_FC, table 49)
CELLS = {("1k", 0): {1: (764, 568), 3: (798, 710), 5: (818, 780)}, ("2k", 0): {2: (1532, 1420), 7: (1646, 1632)},
         ("4k", 0): {4: (3234, 3124)}, ("8k", 0): {7: (6698, 6532), 8: (6698, 0)}, ("8k", 1): {1: (6296, 4608), 3: (6584, 5760)},
         ("16k", 0): {6: (13288, 13064)}, ("16k", 1): {8: (13688, 0), 5: (13552, 12760)}, ("32k", 0): {2: (24886, 22720)},
         ("32k", 1): {4: (26572, 25520), 7: (27404, 0)}}
GUARD = {1: "1/4", 2: "1/8", 3: "1/8", 4: "1/16", 5: "1/16", 6: "1/32", 7: "1/32", 8: "1/16"}

@pytest.mark.parametrize("fft,extended", CELLS)
def test_data_cells_of_every_symbol(fft, extended):
    for pp, (data, closing) in CELLS[fft, extended].items():
        guard = GUARD[pp]
        for tones in (0, 1):
            m = rp.symbol.load_map("dvbt2/frame", fft=fft, pilots=pp, extended=extended, tones=tones, guard=guard, symbols=34)
            fc = bool(closing) and not (pp == 7 and fft == "32k")
            want = [P2[fft]]*NP2[fft] + [data - tones*TONES[fft]]*(34 - fc) + ([closing - tones*TONES[fft]] if fc else [])
            assert [len(m.symbol(l).data) for l in range(m.frame)] == want, (pp, tones)

def test_the_frames_time_structure():
    m = rp.symbol.load_map("dvbt2/frame", fft="2k", guard="1/8", pilots=2, symbols=10)
    assert m.frame == 18 and m.cp == 256 and m.gap == 2048 and m.frame_samples == 2048 + 18*(2048 + 256)
    assert len(m.preamble_waveform()) == 2048

def test_the_p1_example_of_the_text():
    """9.8.2.2: S1 000, S2 0000: the differential values and the scrambled ones at the fields' ends"""
    p = rp.sequence.load("preamble/dvbt2_p1")
    c = p.modulate({"s1": 0, "s2": 0})
    scrambling = 1 - 2.0*p.scramble
    ends = [slice(0, 4), slice(60, 64), slice(64, 68), slice(316, 320), slice(320, 324), slice(380, 384)]
    assert [scrambling[s].tolist() for s in ends] == [[-1, 1, -1, 1], [-1, -1, 1, 1], [-1, -1, -1, -1], [1, -1, -1, 1],
                                                      [1, 1, -1, -1], [1, 1, -1, 1]]
    assert (c*scrambling)[:4].tolist() == [1, 1, 1, -1]
    assert [c[s].tolist() for s in ends] == [[-1, 1, -1, -1], [-1, -1, -1, 1], [-1, -1, -1, 1], [1, -1, 1, 1],
                                             [1, 1, -1, 1], [1, 1, 1, 1]]
    assert (p.carriers[[0, 1, 2, 3, -1]] + 426).tolist() == [44, 45, 47, 51, 809] # table 68

def test_the_column_twist_example():
    """6.1.3: 64QAM, 64800 bits: the output's first and last twelve bits"""
    twist = rp.symbol.Interleave("block/dvbt2_twist", modulation="64qam", normal=1)
    out = (rp.Data(np.arange(64800).astype(np.complex64), sps=1) * twist).data.real.astype(int)
    assert out[:12].tolist() == [0, 5400, 16198, 21598, 26997, 32396, 37796, 43195, 48595, 53993, 59392, 64791]
    assert out[-12:].tolist() == [5399, 10799, 16197, 21597, 26996, 32395, 37795, 43194, 48594, 53992, 59391, 64790]

def test_the_cell_interleavers_shifts_example():
    """6.4: Ncells 10800: the blocks of a TI-block are shifted by 0, 8192, 4096, 2048, 10240, 6144, 1024, 9216"""
    perm = rp.symbol.Interleave("block/dvbt2_cell_frame", ncells=10800, blocks=8, ti=1).impl
    x = np.arange(8*10800).astype(np.complex64)
    y = (rp.Data(x, sps=1) * rp.symbol.Interleave("block/dvbt2_cell_frame", ncells=10800, blocks=8, ti=1)).data
    first = [int(np.flatnonzero(y[r*10800:(r + 1)*10800] == r*10800)[0]) for r in range(8)] # L0(0) = 0
    assert first == [0, 8192, 4096, 2048, 10240, 6144, 1024, 9216] and perm.block_bits == 8*10800

def test_smaller_ti_blocks_come_first():
    """6.5.2: 7 blocks in 3 TI-blocks are 2, 2 and 3"""
    op = rp.symbol.Interleave("block/dvbt2_time_frame", ncells=100, blocks=7, ti=3)
    x = np.arange(700).astype(np.complex64)
    y = (rp.Data(x, sps=1) * op).data
    want = np.concatenate([x[a:b].reshape(-1, 20).T.reshape(-1) for a, b in ((0, 200), (200, 400), (400, 700))])
    np.testing.assert_array_equal(y, want)
    np.testing.assert_array_equal((rp.Data(x, sps=1) * rp.symbol.Interleave("block/dvbt2_time_frame", ncells=100, blocks=7, ti=0)).data, x)

def test_every_pipe_code_fits_and_the_ldpc_tables_are_regular():
    """Table 6: each row's codes have its lengths; a parity address table gives every check of a layer as many bits"""
    t = _config.read(_config.find("table", "dvbt2/plp"))
    for row in t["rows"]:
        fec, cod, rate, ldpc, bch, kbch, kldpc, n = row
        inner, outer = rp.code.load(f"block/{ldpc}").encoder, rp.code.load(f"block/{bch}").encoder
        assert (inner.num, inner.den, outer.num, outer.den) == (kldpc, n, kbch, kldpc), row
        table = _config.resolve(_config.read(_config.find("fec", f"block/{ldpc}")))["table"] if "dvbt2" in ldpc else None
        if table:
            q = (n - kldpc)//360
            counts = np.bincount([a % q for r in table for a in r], minlength=q)
            assert len(set(counts.tolist())) == 1, row

@pytest.mark.parametrize("name", ["dvbt2_16200_3_5", "dvbt2_64800_2_3"])
def test_the_own_ldpc_codes_correct(rng, name):
    code = rp.code.load(f"block/ldpc/{name}")
    u = rng.integers(0, 2, code.encoder.num).astype(bool)
    word = np.asarray(code.encoder.encode(u)).astype(bool)
    llr = 4*(1 - 2.0*word) + 2.2*rng.normal(size=len(word))
    got = rp.base.Mod(llr.astype(np.float32), dt=rp.dtype.LLR, rep=rp.Rep.CHANNEL) / code
    assert np.array_equal(got.bits(), u)

def test_the_hem_crc():
    h = rp.link.load("header/dvbt2_bb_hem")
    bits = h.build({"dfl": 100, "syncd": 8})
    assert h.parse(bits)[1] and not rp.link.load("header/dvbs2_bb").parse(bits)[1]
