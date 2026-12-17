"""Permutations by rule (rpps.code.types.permutation) and the block interleaver that shifts from block to block"""
import numpy as np
import pytest

import rpps as rp
from rpps.code.types import permutation


def test_column_twist_is_the_standards_example():
    """EN 302 755 6.1.3: 64-QAM, 64800 bits, the first bits read out of the twisted columns"""
    p = permutation({"kind": "twist", "rows": 5400, "cols": 12, "twist": [0, 0, 2, 2, 3, 4, 4, 5, 5, 7, 8, 9]})
    assert p[:12].tolist() == [0, 5400, 16198, 21598, 26997, 32396, 37796, 43195, 48595, 53993, 59392, 64791]
    assert p[-12:].tolist() == [5399, 10799, 16197, 21597, 26996, 32395, 37795, 43194, 48594, 53992, 59391, 64790]
    assert permutation({"kind": "twist", "rows": 5, "cols": 3, "twist": 1})[:6].tolist() == [0, 9, 13, 1, 5, 14]

def test_bit_reversed_shifts_of_the_standards_example():
    """EN 302 755 6.4: the cell interleaver's shifts for 10800 cells"""
    assert permutation({"kind": "bit_reversed", "n": 10800})[:8].tolist() == [0, 8192, 4096, 2048, 10240, 6144, 1024, 9216]

@pytest.mark.parametrize("ncells", [32400, 16200, 10800, 8100, 4050, 2700, 2025])
def test_every_cell_interleaver_size_is_a_permutation(ncells):
    for blocks in (1, 4):
        code = rp.code.load("interleave/block/dvbt2_cell", ncells=ncells, blocks=blocks)
        assert code.encoder.n == ncells and sorted(code.encoder.perm.tolist()) == list(range(ncells))
        assert len(code.encoder.shift) == blocks

def test_lfsr_addresses_start_as_the_register_does():
    """11 bits: states 0, 0, 1, then shifted down with bit 0 ^ bit 3 entering at the top (bit 9); the top bit toggles"""
    p = rp.code.load("interleave/block/dvbt2_cell", ncells=2025, blocks=1).encoder.perm
    assert p[:5].tolist() == [0, 1024, 1, 1536, 256]

def test_congruential_follows_its_recurrence():
    n, a = 130, 21
    p = permutation({"kind": "congruential", "n": n, "a": a})
    x = 0
    for i in range(1, n): # ES 201 980 7.3.3: s = 256, q = 63
        x = (a*x + 63) % 256
        while x >= n:
            x = (a*x + 63) % 256
        assert p[i] == x

def test_polynomial_and_concat():
    i = np.arange(40)
    assert np.array_equal(permutation({"kind": "polynomial", "n": 40, "coeffs": [0, 3, 10]}), (3*i + 10*i*i) % 40)
    p = permutation({"kind": "concat", "parts": [[1, 0], {"kind": "congruential", "n": 0, "a": 5}, [2, 0, 1]]})
    assert p.tolist() == [1, 0, 4, 2, 3]

@pytest.mark.parametrize("spec", [{"kind": "polynomial", "n": 40, "coeffs": [0, 2]}, {"kind": "nope", "n": 4}, [0, 0, 1],
                                  {"kind": "lfsr", "n": 2025, "taps": {"12": [0, 1]}}, {"kind": "bit_reversed", "n": 40, "bits": 5},
                                  {"kind": "twist", "rows": 3, "cols": 4, "twist": [0, 1]}, {"kind": "congruential", "n": 16}])
def test_what_is_no_permutation_is_refused(spec):
    with pytest.raises(ValueError):
        permutation(spec)

# ---- matrix reads and algebraic constructions: the sources' conventions

def test_rail_fence():
    p = permutation({"kind": "zigzag", "n": 25, "rails": 3})
    assert "".join("WEAREDISCOVEREDFLEEATONCE"[i] for i in p) == "WECRLTEERDSOEEFEAOCAIVDEN"
    assert permutation({"kind": "zigzag", "n": 8, "rails": 3, "offset": 2}).tolist() == [2, 6, 1, 3, 5, 7, 0, 4]

@pytest.mark.parametrize("step, want", [(1, [0, 5, 10, 3, 4, 9, 2, 7, 8, 1, 6, 11]),
                                        (2, [0, 9, 6, 3, 4, 1, 10, 7, 8, 5, 2, 11])])
def test_matrix_read_along_diagonals(step, want):
    """MathWorks helscanintrlv: a 3 x 4 matrix written by rows"""
    assert permutation({"kind": "diagonal", "rows": 3, "cols": 4, "step": step}).tolist() == want

def test_stepped_load_and_fetch():
    """MIL-STD-188-110B 5.3.2.3.4-5, 2400 bit/s long: fetched bit 1 from row 1, column 559, bit 2 from row 2, column 542"""
    p = permutation({"kind": "stepped", "rows": 40, "cols": 576, "load_step": 9, "fetch_step": 17})
    assert p[[0, 1, 2, 40]].tolist() == [0, 559*40 + 9, 542*40 + 18, 40]

def test_composed_in_turn():
    assert permutation({"kind": "compose", "parts": [[1, 2, 0], [2, 1, 0]]}).tolist() == [0, 2, 1]
    x = np.arange(8)
    a, b = permutation({"kind": "concat", "parts": [[1, 0]], "count": 4}), permutation({"kind": "polynomial", "n": 8, "coeffs": [1, 3]})
    assert np.array_equal(x[permutation({"kind": "compose", "parts": [a.tolist(), b.tolist()], "n": 8})], x[a][b])

def test_algebraic_constructions():
    assert permutation({"kind": "arp", "n": 8, "p": 3, "shifts": [0, 4]}).tolist() == [0, 7, 6, 5, 4, 3, 2, 1]
    assert permutation({"kind": "welch_costas", "n": 10, "root": 2}).tolist() == [0, 1, 3, 7, 4, 9, 8, 6, 2, 5]
    assert permutation({"kind": "takeshita_costello", "n": 8, "k": 3, "h": 3}).tolist() == [1, 0, 7, 5, 4, 3, 2, 6]
    assert permutation({"kind": "takeshita_costello", "n": 8, "k": 3}).tolist() == [3, 2, 6, 1, 0, 7, 5, 4]

@pytest.mark.parametrize("spec", [
    {"kind": "zigzag", "n": 8, "rails": 1}, {"kind": "zigzag", "n": 8, "rails": 3, "offset": 4},
    {"kind": "diagonal", "rows": 0, "cols": 4}, {"kind": "diagonal", "rows": 3, "cols": 4, "n": 13},
    {"kind": "stepped", "rows": 40, "cols": 4, "load_step": 8, "fetch_step": 1},
    {"kind": "compose", "parts": []}, {"kind": "compose", "parts": [[1, 0], [2, 1, 0]]},
    {"kind": "arp", "n": 8, "p": 3, "shifts": [0, 1, 2]}, {"kind": "arp", "n": 8, "p": 2, "shifts": [0]},
    {"kind": "welch_costas", "n": 8, "root": 2}, {"kind": "welch_costas", "n": 10, "root": 3},
    {"kind": "takeshita_costello", "n": 12, "k": 3}, {"kind": "takeshita_costello", "n": 8, "k": 2},
    {"kind": "takeshita_costello", "n": 8, "k": 3, "h": 8}])
def test_rules_that_give_no_permutation_are_refused(spec):
    with pytest.raises(ValueError):
        permutation(spec)

def test_a_block_interleaver_by_a_matrix_rule(rng):
    code = rp.code.init("z", {"base": "interleave", "type": "block", "perm": {"kind": "zigzag", "n": 25, "rails": 3}})
    x = rng.integers(0, 2, 75).astype(bool)
    assert np.array_equal(code.decoder.decode(code.encoder.encode(x)), x)

# ---- the shifted block interleaver, on bits and soft values

def shifted(**kw):
    return rp.code.init("shifted", {"base": "interleave", "type": "block", "perm": [2, 0, 3, 1, 4], "shift": [0, 3, 1, 4],
                                    **kw})

def test_each_block_moves_by_its_shift():
    code = shifted(period=3, map="to")
    x = np.arange(25, dtype=np.float32) + 1
    y = code.encoder.encode(x)
    perm = np.array([2, 0, 3, 1, 4])
    for r in range(5):
        want = np.empty(5, dtype=np.float32)
        want[(perm + [0, 3, 1][r % 3]) % 5] = x[5*r:5*r + 5]
        assert np.array_equal(y[5*r:5*r + 5], want)
    assert np.array_equal(code.decoder.decode(y), x)

@pytest.mark.parametrize("soft", [False, True])
@pytest.mark.parametrize("sizes", [[600], [0, 1, 4, 7, 0, 88, 500], [3]*200])
def test_shifted_interleaver_does_not_depend_on_the_cuts(soft, sizes):
    rng = np.random.default_rng(5)
    x = rng.normal(size=600).astype(np.float32) if soft else rng.integers(0, 2, 600).astype(bool)
    code = shifted(symbol=2)
    whole = code.encoder.encode(x)
    from rpps.base import Mod
    def run(x, encode):
        ctx, out, at = {}, [], 0
        for n in sizes:
            d = Mod(x[at:at + n], ctx=ctx) if soft else rp.Data(x[at:at + n], ctx=ctx)
            d = d * code if encode else d / code
            ctx, at = d.ctx, at + n
            out.append(d.data)
        return np.concatenate(out)
    if not soft: # (a code encodes bits; soft values only come back through it)
        assert np.array_equal(run(x, True), whole)
    assert np.array_equal(run(whole, False), x)

def test_a_frame_start_begins_the_block_count_again():
    code = shifted()
    x = rp.Data(np.random.default_rng(1).integers(0, 2, 35).astype(bool))
    first = x * code
    x.ctx = first.ctx
    code.mark_frame()
    again = x * code
    assert np.array_equal(first.data, again.data)
    x.ctx = again.ctx
    assert not np.array_equal((x * code).data, again.data) # 7 blocks of a period of 4: goes on at 3

def test_concat_takes_its_parts_in_turn():
    a, b = [1, 0], [2, 0, 1]
    got = permutation({"kind": "concat", "parts": [a, b], "count": 3, "first": 1})
    assert got.tolist() == [2, 0, 1, 4, 3, 7, 5, 6]
    assert len(permutation({"kind": "concat", "parts": [a], "count": 0})) == 0
    with pytest.raises(ValueError, match="first"):
        permutation({"kind": "concat", "parts": [a], "first": 1})


def test_block_interleaver_pad():
    """"pad": fixed bits after each interleaved block, dropped on the way back, however the stream is cut"""
    code = rp.code.load("interleave/block/dvbs2x_128apsk_4250316")
    bits = np.random.default_rng(0).integers(0, 2, 2*64806).astype(bool)
    sent = np.asarray((rp.Data(bits) * code).bits())
    assert len(sent) == 2*64890 and sent[64806:64890].all()
    ctx, got = {}, []
    for a, b in ((0, 0), (0, 5), (5, 5), (5, 70000), (70000, 129780)):
        d = rp.Data(sent[a:b])
        d.ctx = ctx
        out = d / code
        ctx = out.ctx
        got.append(np.asarray(out.bits()))
    assert np.array_equal(np.concatenate(got), bits)
    assert code.pos_rate(True) == 64806/64890

def test_rotated_shifts_each_copy():
    p = permutation({"kind": "rotated", "of": [2, 0, 1, 3], "shift": [0, 1], "count": 3})
    assert p.tolist() == [2, 0, 1, 3, 7, 5, 6, 4, 10, 8, 9, 11]
    assert permutation({"kind": "rotated", "of": [1, 0], "shift": [1, 0], "count": 2, "period": 1}).tolist() == [0, 1, 2, 3]
    assert len(permutation({"kind": "rotated", "of": [1, 0], "shift": [0], "count": 0})) == 0
    with pytest.raises(ValueError, match="period"):
        permutation({"kind": "rotated", "of": [1, 0], "shift": [0], "count": 2, "period": 2})


def test_cyclic_shifts_every_place():
    assert permutation({"kind": "cyclic", "n": 5, "shift": 2}).tolist() == [2, 3, 4, 0, 1]
    assert permutation({"kind": "cyclic", "n": 5, "shift": -1}).tolist() == [4, 0, 1, 2, 3]
    assert permutation({"kind": "cyclic", "n": 4, "shift": 9}).tolist() == [1, 2, 3, 0]


def test_rowcol_is_the_row_column_interleaver_as_a_rule():
    """LTE's sub-block interleaver (36.212 5.1.4.2.1) as a rule, and composed with a cyclic shift (36.211 6.8.5: what the
    PDCCH's quadruplets go through)"""
    from support.gridref.lte import phy
    col = [1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31, 0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30]
    for n in (40, 75, 100, 250):
        p = permutation({"kind": "rowcol", "length": n, "cols": 32, "col_perm": col})
        assert np.array_equal(p, phy.subblock_perm(n))
        q = permutation({"kind": "compose", "parts": [{"kind": "rowcol", "length": n, "cols": 32, "col_perm": col},
                                                      {"kind": "cyclic", "n": n, "shift": 77}]})
        assert np.array_equal(q, np.asarray(phy.subblock_perm(n))[(np.arange(n) + 77) % n])
