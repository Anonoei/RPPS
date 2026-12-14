"""Frames in a bit stream: their length and the word they start with"""
import numpy as np

from rpps.analysis.framing import bits, messages, payload

WORD = 0x934B7E1C

def _stream(rng, frames=300, period=192):
    """Frames of an unknown 32-bit word, a constant byte, random bytes, another constant byte, and random bytes"""
    out = rng.integers(0, 2, (frames, period), np.uint8)
    out[:, :32] = (WORD >> np.arange(31, -1, -1)) & 1
    out[:, 32:40] = 1
    out[:, 56:64] = 0
    return np.concatenate((rng.integers(0, 2, 137, np.uint8), out.reshape(-1)))

def test_many_frames_of_a_word_and_constant_fields(rng):
    x = _stream(rng)
    assert 192 in [n for n, _ in bits.frame_length(x)] # (not dropped as a multiple of a weak short lag)
    f = payload.fixed_word(x, max_period=192)
    assert f is not None and f.period == 192 and f.offset == 137 and f.bits >= 40
    period, word, k = messages.cut(x)
    assert period == 192 and int(word, 16) >> (k - 32) == WORD

def test_no_frames_in_random_bits(rng):
    assert messages.cut(rng.integers(0, 2, 40000, np.uint8)) is None

def test_the_word_bursts_line_up_on(rng):
    head = np.concatenate((np.tile([1, 0], 16), (0x2DD4 >> np.arange(15, -1, -1)) & 1)).astype(np.uint8)
    rows = [np.concatenate((rng.integers(0, 2, int(rng.integers(0, 12)), np.uint8), head,
                            rng.integers(0, 2, 120, np.uint8))) for _ in range(40)]
    rows[0][20] ^= 1 # (one damaged burst says nothing about the rest)
    word = "".join(map(str, messages.common_word(rows)))
    assert "".join(map(str, head)) in word and len(word) < len(head) + 8
    assert messages.common_word([rng.integers(0, 2, 200, np.uint8) for _ in range(40)]) is None
