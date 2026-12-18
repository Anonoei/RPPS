"""DRM channel coding as definitions (ES 201 980 clause 7): energy dispersal, the component codes, interleavers, 4-, 16-
and 64-QAM multilevel coding"""
import numpy as np
import pytest

import rpps as rp


def test_energy_dispersal_is_the_tables_sequence():
    """Table 26: the first 16 bits of the PRBS"""
    s = rp.code.scram.load("drm_energy")
    out = rp.Data(np.zeros(16, bool)) * s
    assert "".join(str(int(b)) for b in out.data) == "0000011110111110"

def test_constellations_are_the_figures():
    c = rp.symbol.load("qam/drm_64qam")
    bits = np.array([0, 0, 0, 1, 1, 1,   1, 0, 0, 0, 1, 1], dtype=bool) # i0 i1 i2 q0 q1 q2
    np.testing.assert_allclose((rp.Data(bits) * c).data*np.sqrt(42), [7 - 7j, 5 - 5j], atol=1e-5)
    bits = np.array([1, 1, 0, 0,   0, 1, 1, 0], dtype=bool)
    np.testing.assert_allclose((rp.Data(bits) * rp.symbol.load("qam/drm_16qam")).data*np.sqrt(10), [-3 + 3j, -1 + 1j], atol=1e-5)
    np.testing.assert_allclose((rp.Data(np.array([0, 1], bool)) * rp.symbol.load("qam/drm_4qam")).data*np.sqrt(2), [1 - 1j], atol=1e-5)

def test_fac_block_lengths():
    """7.2.1.2: 72 bits on 65 cells at 3/5 (modes A to D), 116 on 244 at 1/4 (mode E)"""
    assert rp.symbol.load_multilevel("drm/4qam", n_b=65, rates_b=["3/5"], code="block/uep/drm_fac").data_bits == 72
    assert rp.symbol.load_multilevel("drm/4qam", n_b=244, rates_b=["1/4"], code="block/uep/drm_fac").data_bits == 116

SDC = { # Tables 25 and J.6 to J.10: (cells, bits at 16-QAM 0.5 or None, bits at 4-QAM 0.5)
    "A": [(167, 321, 161), (190, 366, 184), (359, 705, 353), (405, 798, 399), (754, 1494, 748), (846, 1680, 840)],
    "B": [(130, 246, 124), (150, 288, 144), (282, 552, 276), (322, 630, 316), (588, 1164, 582), (662, 1311, 656)],
    "C": [(288, 564, 282), (607, 1200, 601)], "D": [(152, 291, 146), (332, 651, 326)], "E": [(936, None, 930)]}

@pytest.mark.parametrize("mode", SDC)
def test_sdc_block_lengths(mode):
    for n, qam16, qam4 in SDC[mode]:
        assert rp.symbol.load_multilevel("drm/4qam", n_b=n, rates_b=["1/2"]).data_bits == qam4
        if qam16:
            assert rp.symbol.load_multilevel("drm/16qam", n_b=n, rates_b=["1/3", "2/3"]).data_bits == qam16
    if mode == "E":
        assert rp.symbol.load_multilevel("drm/4qam", n_b=936, rates_b=["1/4"]).data_bits == 465

R64 = [["1/4", "1/2", "3/4"], ["1/3", "2/3", "4/5"], ["1/2", "3/4", "7/8"], ["2/3", "4/5", "8/9"]] # Table 32
R16 = [["1/3", "2/3"], ["1/2", "3/4"]] # Table 30
MSC = { # Tables 41 to 44 (cells a multiplex frame) and J.1 to J.4 (bits), by protection level, 64- then 16-QAM
    1259: [3757, 4509, 5322, 5898, 2505, 3131], 6118: [18336, 21998, 25976, 28788, 12222, 15280],
    966: [2880, 3456, 4080, 4520, 1920, 2400], 4774: [14304, 17162, 20264, 22456, 9534, 11920],
    1844: [5514, 6615, 7808, 8654, 3675, 4595], 2606: [7800, 9359, 11050, 12242, 5199, 6500]}

@pytest.mark.parametrize("n", MSC)
def test_msc_frame_lengths(n):
    got = ([rp.symbol.load_multilevel("drm/64qam", n_b=n, rates_b=r).data_bits for r in R64]
           + [rp.symbol.load_multilevel("drm/16qam", n_b=n, rates_b=r).data_bits for r in R16])
    assert got == MSC[n]

def test_msc_mode_e_frame_lengths():
    """Tables 29, 31, 45 and J.5"""
    got = [rp.symbol.load_multilevel("drm/16qam", n_b=7460, rates_b=r).data_bits
           for r in (["1/6", "1/2"], ["1/4", "4/7"], ["1/3", "2/3"], ["1/2", "3/4"])]
    got += [rp.symbol.load_multilevel("drm/4qam", n_b=7460, rates_b=[r]).data_bits for r in ("1/4", "1/3", "2/5", "1/2")]
    assert got == [9938, 12243, 14907, 18635, 3727, 4969, 5962, 7454]

def test_component_code_punctures_as_the_tables_say():
    """Rate 3/5 sends b0 b1 b0 b0 b1 of three steps (table 27); a tail of 15 bits is table 28's pattern 3"""
    code = rp.code.load("block/uep/drm", n_b=20, rate_b="3/5")
    m = code.encoder.mask # (steps, 6)
    assert [r.tolist() for r in m[:3].nonzero()] == [[0, 0, 1, 2, 2], [0, 1, 0, 0, 1]]
    k = code.encoder.num
    tail = m[k:]
    assert k == 3*((40 - 12)//5) and len(tail) == 6 and tail.sum() == 40 - 5*(k//3) == 15
    assert tail.T.astype(int).tolist()[:3] == [[1]*6, [1]*6, [1, 1, 0, 1, 0, 0]]

def test_bit_interleaver_keeps_the_two_parts_apart():
    il = rp.code.load("interleave/block/drm_bit", n_a=20, n_b=45, t=13).encoder
    assert np.array_equal(np.sort(il.src[:40]), np.arange(40))
    assert np.array_equal(il.src[40:] - 40, rp.code.load("interleave/block/drm_bit", n_b=45, t=13).encoder.src)

@pytest.mark.parametrize("qam,rates,n_a,sigma", [("4qam", ["1/2"], 0, 0.3), ("16qam", ["1/3", "2/3"], 51, 0.1),
                                                 ("64qam", ["1/4", "1/2", "3/4"], 60, 0.05)])
def test_encoded_frames_come_back_through_noise(qam, rates, n_a, sigma):
    m = rp.symbol.load_multilevel(f"drm/{qam}", n_a=n_a, n_b=200, rates_a=rates, rates_b=rates, iterations=1)
    scr = rp.code.scram.load("drm_energy")
    scr.control(length=m.data_bits)
    cell = rp.symbol.Interleave("block/drm_cell", n=m.cells)
    bits = np.random.default_rng(1).integers(0, 2, 3*m.data_bits).astype(bool)
    tx = rp.Data(bits) * scr * m * cell
    rng = np.random.default_rng(2)
    y = (tx.data + sigma*(rng.normal(size=len(tx)) + 1j*rng.normal(size=len(tx)))).astype(np.complex64)
    back = rp.Data(y, sps=1) / cell / m / scr
    assert np.array_equal(back.bits(), bits)

# ---- gain references (ES 201 980 8.4.4): cell phases by formula in a resource map

Z256_B = [[0, 57, 164, 64, 12], [168, 255, 161, 106, 118], [25, 232, 132, 233, 38]]
W1024_B = [[512, 0, 512, 0, 512], [0, 512, 0, 512, 0], [512, 0, 512, 0, 512]]
EDGES_B = [-103, -101, 101, 103] # table 59, spectrum occupancy 3

def test_gain_references_as_expression_phases():
    """Mode B, 10 kHz: the map's pilots against the procedure of 8.4.4.3.1 worked cell by cell"""
    n, p = "(l % 3)", "((k - 1 - 2*(l % 3))//6)"
    gain = {"role": "pilot", "where": "(k - 1 - 2*(l % 3)) % 6 == 0", "order": 1024,
            "phases": f"4*Z[{n}][l//3] + {p}*W[{n}][l//3] + {p}**2*(1 + l)*Q", "boost": "2**0.5"}
    m = rp.symbol.load_map({
        "n_fft": 256, "cp": 64, "carriers": {"from": -103, "to": 103}, "null": [0], "frame": 15,
        "params": {"Z": {"default": Z256_B}, "W": {"default": W1024_B}, "Q": {"default": 12}, "edge": {"default": EDGES_B}},
        "cells": [gain, {**gain, "where": f"({gain['where']}) & ((k == edge[0]) | (k == edge[1]) | (k == edge[2]) | "
                                          "(k == edge[3]))", "boost": "2"}]})
    seen = 0
    for s in range(15):
        c, ns, ms = m.symbol(s), s % 3, s//3
        want = {}
        for q in range(-40, 40):
            k = 1 + 2*(s % 3) + 6*q # table 58
            if -103 <= k <= 103 and k:
                theta = (4*Z256_B[ns][ms] + q*W1024_B[ns][ms] + q*q*(1 + s)*12) % 1024
                want[k] = (2.0 if k in EDGES_B else np.sqrt(2))*np.exp(2j*np.pi*theta/1024)
        assert m.active[c.pilots].tolist() == sorted(want)
        np.testing.assert_allclose(c.values[c.pilots], [want[k] for k in sorted(want)], atol=1e-12)
        seen += len(want)
    assert seen > 15*30

def test_expression_phases_are_checked():
    group = {"role": "pilot", "carriers": [1, 2], "phases": "k", "order": 8}
    base = {"n_fft": 16, "cp": 4, "carriers": [1, 2, 3], "frame": 1}
    np.testing.assert_allclose(rp.symbol.load_map({**base, "cells": [group]}).symbol(0).values,
                               [np.exp(1j*np.pi/4), 1j, 0], atol=1e-12)
    with pytest.raises(rp.errors.ConfigError, match="order"):
        rp.symbol.load_map({**base, "cells": [{k: v for k, v in group.items() if k != "order"}]})
    with pytest.raises(rp.errors.ConfigError, match="not one for each carrier"):
        rp.symbol.load_map({**base, "cells": [{**group, "phases": "[1, 2]"}]})
