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

# ---- the frequency interleaver (8.5), against the algorithm as the text gives it

FI = {"1k": (10, (0, 4), [4, 3, 2, 1, 0, 5, 6, 7, 8], [3, 2, 5, 0, 1, 4, 7, 8, 6]),
      "2k": (11, (0, 3), [0, 7, 5, 1, 8, 2, 6, 9, 3, 4], [3, 2, 7, 0, 1, 5, 8, 4, 9, 6]),
      "8k": (13, (0, 1, 4, 6), [5, 11, 3, 0, 10, 8, 6, 9, 2, 4, 1, 7], [8, 10, 7, 6, 0, 5, 2, 1, 3, 9, 4, 11]),
      "32k": (15, (0, 1, 2, 12), [6, 5, 0, 10, 8, 1, 11, 12, 2, 9, 4, 3, 13, 7], None)}

def sequence_h(nr, taps, row, n):
    """H(p) of 8.5; row: table 53's "Ri bit positions", for R'i bits Nr-2 down to 0"""
    out, r = [], 0
    for i in range(1 << nr):
        if i == 2:
            r = 1
        elif i > 2:
            top = 0
            for t in taps:
                top ^= (r >> t) & 1
            r = (r >> 1) | (top << (nr - 2))
        h = (i % 2) << (nr - 1)
        for j in range(nr - 1):
            h += ((r >> (nr - 2 - j)) & 1) << row[j]
        if h < n:
            out.append(h)
    assert sorted(out) == list(range(n))
    return np.array(out)

@pytest.mark.parametrize("fft,n_p2,c_p2,symbols,c_data,c_fc", [
    ("1k", 16, 558, 3, 764, 568), ("2k", 1, 1118, 4, 1522, 0), ("8k", 2, 4472, 3, 6208, 4000),
    ("32k", 1, 22432, 3, 27404, 22720)])
def test_the_frequency_interleaver_of_a_frame(fft, n_p2, c_p2, symbols, c_data, c_fc):
    nr, taps, row0, row1 = FI[fft]
    sizes = [c_p2]*n_p2 + [c_data]*symbols + ([c_fc] if c_fc else [])
    x = np.arange(sum(sizes)).astype(np.complex64)
    want, at = np.empty_like(x), 0
    for l, n in enumerate(sizes):
        v, a = x[at:at + n], np.empty(n, np.complex64)
        if row1 is None: # 32K
            h = sequence_h(nr, taps, row0, n)
            if l % 2 == 0:
                a[h] = v
            else:
                a[:] = v[h]
        else:
            a[:] = v[sequence_h(nr, taps, row1 if l % 2 else row0, n)]
        want[at:at + n] = a
        at += n
    args = dict(n_p2=n_p2, c_p2=c_p2, symbols=symbols, c_data=c_data, c_fc=c_fc)
    name = "block/dvbt2_frequency_32k" if fft == "32k" else "block/dvbt2_frequency"
    op = rp.symbol.Interleave(name, **args, **({} if fft == "32k" else {"fft": fft}))
    y = (rp.Data(x, sps=1) * op).data
    np.testing.assert_array_equal(y, want)
    np.testing.assert_array_equal((rp.Data(y, sps=1) / op).data, x)
