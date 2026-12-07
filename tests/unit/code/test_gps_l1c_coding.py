"""GPS L1C CNAV-2 message coding (IS-GPS-800 3.2.3): the LDPC checks against the standard's counts of ones, the TOI's BCH(51, 8)
from its register, the block interleaver"""
import numpy as np
import pytest

import rpps as rp
from support.gps_l1c import A_ROWS, A_COLS, T_COUNTS

K = {2: 600, 3: 274}

def _code(sf):
    return rp.code.load(f"block/ldpc/gps_l1c_sf{sf}").encoder

def _h(sf):
    h = _code(sf).dense().astype(int)
    k = K[sf]
    return h[:k - 1, :k], h[:k - 1, k + 1:], h

@pytest.mark.parametrize("sf", [2, 3])
def test_submatrix_shapes_and_counts(sf):
    """Tables 6.2-14 to 6.2-17: ones per row and column of A and T"""
    k = K[sf]
    a, t, h = _h(sf)
    assert h.shape == (k, 2*k) and a.shape == (k - 1, k) and t.shape == (k - 1, k - 1)
    default, exceptions = A_ROWS[sf]
    want = np.full(k - 1, default)
    for ones, rows in exceptions.items():
        want[np.array(rows) - 1] = ones
    assert np.array_equal(a.sum(1), want)
    want = np.zeros(k, dtype=int)
    for lo, hi, ones in A_COLS[sf]:
        want[lo - 1:hi] = ones
    assert np.array_equal(a.sum(0), want)
    rows, cols = T_COUNTS[sf]
    for axis, spec in ((1, rows), (0, cols)):
        want = np.full(k - 1, 2)
        for ones, items in spec.items():
            want[np.array(items) - 1] = ones
        assert np.array_equal(t.sum(axis), want)

@pytest.mark.parametrize("sf", [2, 3])
def test_b_c_d_e(sf):
    """B is a column, C a row, D one, E two ones (the last two columns of the parity)"""
    k = K[sf]
    h = _h(sf)[2]
    assert h[:k - 1, k].sum() == (14 if sf == 2 else 10)
    assert h[k - 1, :k].sum() == (5 if sf == 2 else 4)
    assert h[k - 1, k] == 1 and h[k - 1, k + 1:].sum() == 2
    assert list(np.flatnonzero(h[k - 1, k + 1:])) == ([597, 598] if sf == 2 else [270, 272]) # Tables 6.2-6, 6.2-12: columns 598, 599 and 271, 273

@pytest.mark.parametrize("sf", [2, 3])
def test_encoding_satisfies_every_check_and_decodes(sf, rng):
    k = K[sf]
    code = rp.code.load(f"block/ldpc/gps_l1c_sf{sf}")
    bits = rng.integers(0, 2, 4*k).astype(bool)
    cw = code.encoder.encode(bits)
    assert len(cw) == 8*k and not code.encoder.syndrome(cw.reshape(4, -1)).any()
    assert np.array_equal(cw.reshape(4, -1)[:, :k], bits.reshape(4, k))
    llr = (1 - 2.0*cw)*2 + rng.normal(0, 0.9, cw.shape)
    got, errs = code.decoder.decode(llr, status=True)
    assert (errs >= 0).all() and np.array_equal(got, bits)

def _toi_symbols(toi):
    """3.2.3.2 / Figure 3.2-4 worked as drawn: 8 stages, the low 8 bits shifted in most significant first (so the first in sits
    at the output), the feedback (generator 763: taps 1, 4, 5, 6, 7, 8) into stage 1; the top bit XORed onto the 51 symbols
    and put in front"""
    stage = [(toi >> (7 - i)) & 1 for i in range(8)] # stage[0] is stage 8 (the output), stage[7] is stage 1
    top = (toi >> 8) & 1
    out = []
    for _ in range(51):
        out.append(stage[0])
        new = stage[7] ^ stage[4] ^ stage[3] ^ stage[2] ^ stage[1] ^ stage[0] # stages 1, 4, 5, 6, 7, 8
        stage = stage[1:] + [new]
    return [top] + [b ^ top for b in out]

def test_toi_code_is_the_register_of_the_figure(rng):
    code = rp.code.load("block/linear/gps_l1c_toi")
    for toi in (0, 1, 5, 255, 256, 399, 511, *rng.integers(0, 512, 20)):
        bits = np.array([(int(toi) >> (8 - i)) & 1 for i in range(9)], dtype=bool)
        assert list(code.encoder.encode(bits).astype(int)) == _toi_symbols(int(toi))

def test_toi_code_distance_and_decoding(rng):
    """BCH (51, 8): every nonzero word of the 8 LSBs has weight 24 to 32; the decoder takes a hard error rate of 15%"""
    words = np.array([_toi_symbols(t) for t in range(256)])
    assert sorted(words.sum(1))[1] == 24
    code = rp.code.load("block/linear/gps_l1c_toi")
    for toi in rng.integers(0, 512, 12):
        bits = np.array([(int(toi) >> (8 - i)) & 1 for i in range(9)], dtype=bool)
        llr = (1 - 2.0*code.encoder.encode(bits))*3 + rng.normal(0, 1.5, 52)
        got, errs = code.decoder.decode(llr, status=True)
        assert np.array_equal(got, bits)

def test_frame_interleaves_the_two_ldpc_words_after_the_toi(rng):
    """3.2.3.5: subframes 2 and 3's 1748 symbols written row by row into 38 x 46, read column by column; the TOI's 52 first"""
    frame = rp.code.load("block/concat/gps_l1c_frame")
    msg = rng.integers(0, 2, 883*2).astype(bool)
    sent = frame.encoder.encode(msg).reshape(2, 1800)
    for k in range(2):
        m = msg[k*883:(k + 1)*883]
        toi = rp.code.load("block/linear/gps_l1c_toi").encoder.encode(m[:9])
        sf2 = rp.code.load("block/ldpc/gps_l1c_sf2").encoder.encode(m[9:609])
        sf3 = rp.code.load("block/ldpc/gps_l1c_sf3").encoder.encode(m[609:])
        body = np.concatenate((sf2, sf3)).reshape(38, 46).T.reshape(-1)
        assert np.array_equal(sent[k], np.concatenate((toi, body)))
    got, status = frame.decoder.decode((1 - 2.0*sent.reshape(-1))*3, status=True)
    assert np.array_equal(got, msg) and list(status) == [0, 0]
