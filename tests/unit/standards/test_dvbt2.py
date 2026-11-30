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

# ---- L1 signalling rate matching (7.3), against the clause's steps worked directly

L1 = {"pre": ([7, 3, 6, 5, 2, 4, 1, 8, 0],
              [27, 13, 29, 32, 5, 0, 11, 21, 33, 20, 25, 28, 18, 35, 8, 3, 9, 31, 22, 24, 7, 14, 17, 4, 2, 26, 16, 34, 19,
               10, 12, 23, 1, 6, 30, 15]),
      "bpsk": ([18, 17, 16, 15, 14, 13, 12, 11, 4, 10, 9, 8, 3, 2, 7, 6, 5, 1, 19, 0],
               [6, 4, 18, 9, 13, 8, 15, 20, 5, 17, 2, 24, 10, 22, 12, 3, 16, 23, 1, 14, 0, 21, 19, 7, 11]),
      "64qam": ([18, 17, 16, 4, 15, 14, 13, 12, 3, 11, 10, 9, 2, 8, 7, 1, 6, 5, 19, 0],
                [6, 15, 13, 10, 3, 17, 21, 8, 5, 19, 2, 23, 16, 24, 7, 18, 1, 12, 20, 0, 4, 14, 9, 11, 22])}

def soft(llr):
    return rp.base.Mod(llr.astype(np.float32), dt=rp.dtype.LLR, rep=rp.Rep.CHANNEL)

def padded(k_sig, k_bch, order):
    """7.3.2.2 steps 1-3: the BCH information positions padded with zeros"""
    groups = [list(range(j, min(j + 360, k_bch))) for j in range(0, k_bch, 360)]
    n_pad = len(groups) - 1 if k_sig <= 360 else (k_bch - k_sig)//360
    out = [j for g in order[:n_pad] for j in groups[g]]
    last = groups[order[n_pad]]
    more = 360 - k_sig if k_sig <= 360 else k_bch - k_sig - 360*n_pad
    return set(out + last[len(last) - more:])

def punctured(n_punc, k_ldpc, order):
    """7.3.2.5: the parity positions (of the codeword) not sent"""
    q = len(order)
    out = []
    for g in order[:n_punc//360]:
        out += range(g, 360*q, q)
    if n_punc % 360:
        out += list(range(order[n_punc//360], 360*q, q))[:n_punc % 360]
    return {k_ldpc + p for p in out}

def l1_frame(u, k_sig, rate, k_bch, k_ldpc, s_order, p_order, n_punc):
    """One L1 block as sent: padding, BCH, LDPC, puncturing, the padding removed"""
    pad = padded(k_sig, k_bch, s_order)
    assert len(pad) == k_bch - k_sig
    msg = np.zeros(k_bch, bool)
    msg[[j for j in range(k_bch) if j not in pad]] = u
    word = np.asarray(rp.code.load(f"block/bch/dvbs2_short_{rate}").encoder.encode(msg))
    word = np.asarray(rp.code.load(f"block/ldpc/dvbs2_16200_{rate}").encoder.encode(word))
    assert len(word) == 16200
    gone = pad | punctured(n_punc, k_ldpc, p_order)
    return word[[j for j in range(16200) if j not in gone]]

def test_the_example_of_shortening():
    """7.3.2.2: K_sig = 1172 pads groups 7, 3, 6, 5, 2 and 100 bits of group 4; the bits go to groups 0, 1, the first
    260 of group 4 and group 8"""
    carried = [*range(0, 720), *range(4*360, 4*360 + 260), *range(8*360, 3072)]
    assert sorted(set(range(3072)) - padded(1172, 3072, L1["pre"][0])) == carried
    obj = rp._config.read(rp._config.find("fec", "block/segmented/dvbt2_l1_pre_bch"))
    order = rp._config.resolve(obj, {}, "dvbt2_l1_pre_bch")["shorten"]
    code = rp.code.init("x", {"base": "block", "type": "segmented", "code": "block/bch/dvbs2_short_1_4", "words": 1,
                              "length": 1172, "shorten": order})
    word = code.encoder.words[0]
    assert word.message.tolist() == carried

def test_l1_pre_signalling(rng):
    bch, ldpc = (rp.code.load(f"block/segmented/dvbt2_l1_pre_{k}") for k in ("bch", "ldpc"))
    assert (bch.encoder.num, bch.encoder.den, ldpc.encoder.den) == (200, 368, 1840) # 7.3.1.1
    u = rng.integers(0, 2, 200).astype(bool)
    sent = (rp.Data(u) * bch * ldpc).bits()
    np.testing.assert_array_equal(sent, l1_frame(u, 200, "1_4", 3072, 3240, *L1["pre"], 11488))
    llr = (1 - 2.0*sent) + 0.7*rng.normal(size=len(sent)) # BPSK at an effective rate of 1/5
    got = soft(llr) / ldpc / bch
    assert np.array_equal(got.bits(), u) and got.failed is None

@pytest.mark.parametrize("modulation,eta,n_p2,k_sig,blocks", [
    ("bpsk", 1, 8, 350, 1), ("bpsk", 1, 1, 200, 2), ("64qam", 6, 2, 3000, 3), ("64qam", 6, 16, 7032, 1)])
def test_l1_post_signalling(rng, modulation, eta, n_p2, k_sig, blocks):
    bch = rp.code.load("block/segmented/dvbt2_l1_post_bch", k_sig=k_sig, blocks=blocks, modulation=modulation)
    ldpc = rp.code.load("block/segmented/dvbt2_l1_post_ldpc", k_sig=k_sig, blocks=blocks, modulation=modulation,
                        n_p2=n_p2)
    # 7.3.1.2 steps 1-4
    temp = max((2*eta if n_p2 == 1 else n_p2*eta) - 1, int(np.floor(6/5*(7032 - k_sig))))
    post_temp = k_sig + 168 + 9000 - temp
    m = 2*eta if n_p2 == 1 else eta*n_p2
    n_post = int(np.ceil(post_temp/m))*m
    n_punc = temp - (n_post - post_temp)
    assert ldpc.encoder.den == blocks*n_post
    u = rng.integers(0, 2, blocks*k_sig).astype(bool)
    sent = (rp.Data(u) * bch * ldpc).bits()
    s_order, p_order = L1[modulation]
    want = [l1_frame(b, k_sig, "1_2", 7032, 7200, s_order, p_order, n_punc) for b in u.reshape(blocks, k_sig)]
    np.testing.assert_array_equal(sent, np.concatenate(want))
    llr = 4.0*(1 - 2.0*sent) + rng.normal(size=len(sent))
    got = soft(llr) / ldpc / bch
    assert np.array_equal(got.bits(), u) and got.failed is None
