"""The bit kernels (rpps.math.bits: distance, unstuff) give the Python reference's output (rpps._native off and on),
and what stands on them (HDLC deframing, FrameSync's word search) gives the same frames"""
import numpy as np
import pytest

import rpps as rp
from rpps.math import bits
from support.native import both


@pytest.mark.parametrize("L", [1, 7, 8, 32, 63, 64, 65, 128, 129, 328])
def test_distance_at_every_position(L):
    rng = np.random.default_rng(L)
    b = rng.integers(0, 2, 5000).astype(np.uint8)
    w = rng.integers(0, 2, L).astype(np.uint8)
    b[100:100 + L] = w
    b[900:900 + L] = 1 - w
    ref, got = both(lambda: bits.distance(b, w))
    assert np.array_equal(ref, got) and len(got) == len(b) - L + 1
    assert got[100] == 0 and got[900] == L
    assert 100 in bits.find(b, w) and 900 in bits.find(b, 1 - w)

@pytest.mark.parametrize("L", [16, 64, 65, 200])
def test_marks_are_the_word_and_its_inverse_within_errors(L):
    rng = np.random.default_rng(L)
    b = rng.integers(0, 2, 3000).astype(np.uint8)
    w = rng.integers(0, 2, L).astype(np.uint8)
    b[100:100 + L], b[900:900 + L] = w, 1 - w
    b[105] ^= 1
    d = bits.distance(b, w)
    for up, down in both(lambda: bits.marks(b, w, 2)):
        assert np.array_equal(up, np.flatnonzero(d <= 2)) and np.array_equal(down, np.flatnonzero(d >= L - 2))
        assert 100 in up and 900 in down

def test_distance_of_a_word_longer_than_the_bits_or_of_none():
    assert len(bits.distance(np.ones(5, np.uint8), np.ones(8, np.uint8))) == 0
    assert len(bits.distance(np.ones(5, np.uint8), np.ones(0, np.uint8))) == 0

def test_unstuff_spans_good_aborted_and_ragged():
    rng = np.random.default_rng(0)
    h = rp.link.load("frame/hdlc").encoder
    frames = [bytes(rng.integers(0, 256, n, dtype=np.uint8)) for n in (4, 31, 200)] + [b"\xff"*40]
    b = h.encode(frames).astype(np.uint8)
    starts = np.nonzero(bits.distance(b, h.flag_bits) == 0)[0]
    a, e = starts[:-1] + 8, starts[1:]
    real = np.nonzero(e - a > 16)[0] # (the frames; the rest are idle flags side by side)
    b2 = b.copy()
    b2[a[real[1]] + 20:a[real[1]] + 28] = 1 # (eight ones inside the second frame: an abort)
    a = np.append(a, a[real[0]]) # (the first frame cut 3 bits short: ragged)
    e = np.append(e, e[real[0]] - 3)
    for x in (b, b2):
        (s0, r0), (s1, r1) = both(lambda: bits.unstuff(x, a, e, 5))
        assert np.array_equal(s0, s1) and r0 == r1
        assert s1[-1] == 2 and (x is b or s1[real[1]] == 1)
    assert sum(len(r) > 0 for r in r1) == len(real) - 1 # (every frame but the aborted one gives its bytes)

@pytest.mark.parametrize("name", ["hdlc", "ax25"])
def test_hdlc_frames_the_same_either_way(name):
    rng = np.random.default_rng(1)
    h = rp.link.load(f"frame/{name}").encoder
    frames = [bytes(rng.integers(0, 256, int(rng.integers(4, 80)), dtype=np.uint8)) for _ in range(30)]
    b = h.encode(frames).astype(np.uint8)
    b[rng.integers(0, len(b), 6)] ^= 1 # (a few errors: bad FCSs, aborts)
    noise = rng.integers(0, 2, 20000).astype(np.uint8)
    x = np.concatenate((noise, b, noise))
    (f0, a0), (f1, a1) = both(lambda: h.frames_at(x))
    assert f0 == f1 and a0 == a1
    assert sum(ok for _, _, ok, _ in f1) >= 20

@pytest.mark.parametrize("n", [0, 5, 8, 9, 31, 4099])
def test_fir_byte_counts(n):
    rng = np.random.default_rng(n)
    b = rng.integers(0, 2, n).astype(np.uint8)
    taps = np.array([[0, 0], [1, 0], [7, 6], [23, 18], [40, 3]]) # (a tap past the bits too)
    if n < 8: # (no byte to count: the Python loop either way)
        counts, ones = bits.fir_byte_counts(b, taps)
        assert not counts.any() and ones[0] == b.sum()
        return
    (ref, ref_ones), (got, got_ones) = both(lambda: bits.fir_byte_counts(b, taps))
    assert np.array_equal(ref, got) and np.array_equal(ref_ones, got_ones)
    assert got.shape == (len(taps), 8, 256) and got[0].sum() == n - 7 and got_ones[0] == b.sum()

def test_every_rotation_of_a_flag_is_counted():
    """HDLC idle: flags back to back from any bit, 0x7E at one alignment of the eight and its rotations at the rest"""
    flags = np.tile(np.unpackbits(np.array([0x7E], np.uint8)), 100)[3:]
    counts, _ = bits.fir_byte_counts(flags, np.zeros((1, 0), np.int64))
    assert counts[0, :, 0x7E].sum() == len(bits.find(flags, np.unpackbits(np.array([0x7E], np.uint8)))) == 99
    rotations = {(0x7E << k | 0x7E >> (8 - k)) & 0xFF for k in range(8)}
    assert {int(np.argmax(row)) for row in counts[0]} == rotations
