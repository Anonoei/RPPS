"""DVB-T2 pieces as definitions (EN 302 755): constellations and their rotation, cyclic Q delay, cell and time
interleavers"""
import numpy as np
import pytest

import rpps as rp

ANGLES = {"qpsk": 29.0, "16qam": 16.8, "64qam": 8.6, "256qam": np.degrees(np.arctan(1/16))}

@pytest.mark.parametrize("name", ANGLES)
def test_constellations_are_gray_and_turned_by_the_tables_angle(name):
    plain = rp.symbol.load(f"qam/dvbt2_{name}")
    turned = rp.symbol.load(f"qam/dvbt2_{name}", rotated=True)
    np.testing.assert_allclose(turned.points, plain.points*np.exp(1j*np.radians(ANGLES[name])))
    lab, d = plain.labels().astype(int), np.abs(plain.points[:, None] - plain.points[None, :])
    near = np.argwhere(np.isclose(d, plain.min_distance))
    assert all(np.abs(lab[a] - lab[b]).sum() == 1 for a, b in near)

def test_16qam_cells_of_the_mapping_table():
    c = rp.symbol.load("qam/dvbt2_16qam")
    bits = np.array([1, 1, 0, 0,   0, 0, 1, 0], dtype=bool) # y0 y1 y2 y3: Re from y0 y2, Im from y1 y3
    got = (rp.Data(bits) * c).data*np.sqrt(10)
    np.testing.assert_allclose(got, [-3 - 3j, 1 + 3j], atol=1e-5)

def test_the_rotated_chain_survives_erased_cells():
    """A rate close to 1 loses nothing it can't win back: with a tenth of the cells erased, the rotated constellation and
    cyclic Q delay leave fewer bit errors than the plain one"""
    n, blocks = 2025, 3
    errors = {}
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, 4*n*blocks).astype(bool)
    gain = (rng.random(n*blocks) > 0.15).astype(np.float32)
    noise = 0.03*(rng.normal(size=n*blocks) + 1j*rng.normal(size=n*blocks))
    for rotated in (False, True):
        c = rp.symbol.load("qam/dvbt2_16qam", rotated=rotated)
        chain = [rp.symbol.Interleave("block/dvbt2_cell", ncells=n, blocks=blocks),
                 rp.symbol.Interleave("block/dvbt2_time", ncells=n, blocks=blocks)]
        if rotated:
            chain.insert(0, rp.symbol.QDelay(n))
        d = rp.Data(bits) * c
        for op in chain:
            d = d * op
        y = rp.Data((d.data*gain + noise).astype(np.complex64), sps=1)
        y.weights = gain
        for op in reversed(chain):
            y = y / op
        errors[rotated] = int(np.count_nonzero((y / c).bits() != bits))
    assert errors[True] < 0.6*errors[False]

def test_the_cell_interleaver_sends_cell_q_to_its_address():
    """6.4: d[r][L_r(q)] = g[r][q], L_r(q) = (L0(q) + P(r)) mod N"""
    n = 2025
    op = rp.symbol.Interleave("block/dvbt2_cell", ncells=n, blocks=3)
    g = np.arange(4*n).astype(np.complex64)
    d = (rp.Data(g, sps=1) * op).data
    L0, P = op.impl.perm, [0, 1024, 512, 0] # bit reversed 11-bit counter, values under 2025; r = 3 starts again
    for r in range(4):
        assert np.array_equal(d[r*n + (L0 + P[r]) % n], g[r*n:(r + 1)*n])

def test_the_time_interleaver_writes_columns_and_reads_rows():
    n, blocks = 100, 2
    op = rp.symbol.Interleave("block/dvbt2_time", ncells=n, blocks=blocks)
    x = np.arange(n*blocks).astype(np.complex64)
    y = (rp.Data(x, sps=1) * op).data
    assert np.array_equal(y, x.reshape(5*blocks, n//5).T.reshape(-1))
