"""framing.replica: the filter over GF(2) that turns one burst's bits into another's"""
import numpy as np
import pytest

from rpps.analysis.framing import replica


def conv(bits, g, start):
    """Bits from `start` through the FIR with taps g (bit k: the bit k back), started fresh there"""
    out = bits.copy()
    x = bits[start:]
    y = np.zeros_like(x)
    for k in range(g.bit_length()):
        if (g >> k) & 1:
            y[k:] ^= x[:len(x) - k]
    out[start:] = y
    return out

def burst(rng, n=130):
    return rng.integers(0, 2, n).astype(np.uint8)

@pytest.mark.parametrize("g", [0b1, 0b11, 0b111, 0b101, 0b1011, 0b100001])
@pytest.mark.parametrize("start", [0, 12, 33])
def test_finds_the_filter_and_where_it_starts(g, start):
    rng = np.random.default_rng(g*100 + start)
    a = burst(rng)
    b = conv(a, g, start)
    b[:start] = rng.integers(0, 2, start) # what comes before differs: a frame type
    fit = replica.search(a, b)
    assert fit is not None and fit.generator == g and fit.feedback == 0
    assert 0 <= start - fit.offset <= 6 # the first bits after a start are the filter without its history: a start a few early fits by chance
    assert fit.log10_chance < -20
    assert np.array_equal(fit.apply(a)[fit.offset + fit.degree:], b[fit.offset + fit.degree:])

def test_a_copy_of_a_copy_is_a_ratio():
    rng = np.random.default_rng(3)
    a = burst(rng)
    b1, b2 = conv(a, 0b111, 20), conv(a, 0b101, 20)
    fit = replica.search(b1, b2)
    assert fit is not None and fit.generator == 0b101 and fit.feedback | 1 == 0b111 and fit.direction == 1

def test_the_other_direction():
    rng = np.random.default_rng(4)
    a = burst(rng)
    b = conv(a, 0b1101, 10)
    fit = replica.search(b, a)
    assert fit is not None and fit.direction == -1 and fit.generator == 0b1101

@pytest.mark.parametrize("seed", range(40))
def test_unrelated_bursts_give_nothing(seed):
    rng = np.random.default_rng(seed)
    assert replica.search(burst(rng), burst(rng)) is None

def test_a_bit_error_breaks_the_relation_rather_than_misleading():
    rng = np.random.default_rng(5)
    a = burst(rng)
    b = conv(a, 0b111, 16)
    b[70] ^= 1
    fit = replica.search(a, b)
    assert fit is None or fit.offset > 68 # a relation that holds over what follows the error

def test_bursts_of_two_lengths_are_refused():
    with pytest.raises(ValueError):
        replica.search(np.zeros(10, bool), np.zeros(12, bool))

def test_silence_is_not_a_relation():
    assert replica.search(np.zeros(100, bool), np.zeros(100, bool)) is None
