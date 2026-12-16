"""Overhead bits found by their values, and an additive scrambler found from bits known before it"""
import numpy as np
import pytest

from rpps.analysis.framing.bits import patterned
from rpps.analysis.sequence.scrambler import known_search


def test_a_pattern_is_found_where_it_is():
    rng = np.random.default_rng(1)
    frames = rng.integers(0, 2, (400, 268)).astype(np.uint8)
    word = np.array([0, 1, 0, 0, 0, 1, 1, 1], np.uint8)
    frames[:, 41] = word[(np.arange(400) - 3) % 8]
    assert patterned(frames.ravel(), 268, "01000111") == [(41, 3, 1.0)]


def test_any_frames_are_not_asked():
    rng = np.random.default_rng(2)
    frames = rng.integers(0, 2, (400, 100)).astype(np.uint8)
    frames[0::2, 7] = 1
    assert patterned(frames.ravel(), 100, "1x") == [(7, 0, 1.0)]


def test_bit_errors_are_allowed_when_asked():
    rng = np.random.default_rng(3)
    frames = rng.integers(0, 2, (400, 64)).astype(np.uint8)
    frames[:, 9] = 1
    frames[::97, 9] = 0
    assert patterned(frames.ravel(), 64, "1") == []
    assert [r[0] for r in patterned(frames.ravel(), 64, "1", errors=0.05)] == [9]


def m_sequence(taps, seed, n):
    s = list(seed)
    while len(s) < n:
        s.append(int(np.bitwise_xor.reduce([s[-t] for t in taps])))
    return np.array(s[:n], np.uint8)


@pytest.mark.parametrize("first", [0, 23])
def test_a_scrambler_that_restarts(first):
    rng = np.random.default_rng(4)
    period, R, F = 512, 64, 320
    ks = m_sequence((15, 14), rng.integers(0, 2, 15) | np.eye(15, dtype=int)[0], period*R)
    clear = rng.integers(0, 2, (F, period)).astype(np.uint8)
    clear[:, 128:136] = 1
    stream = np.tile(ks, F//R + 2).reshape(-1, period)[R - first:R - first + F]
    found = known_search((clear ^ stream).ravel(), period, range(128, 136))
    assert found["taps"] == (15, 14) and found["restart"] == R and found["first"] == first
    assert np.array_equal(found["keystream"], ks)


def test_random_bits_have_none():
    b = np.random.default_rng(5).integers(0, 2, 512*200).astype(np.uint8)
    assert known_search(b, 512, range(128, 136)) is None
