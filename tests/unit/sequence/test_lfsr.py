"""The shift registers behind the feedthrough scramblers (rpps.sequence.lfsr)"""
import numpy as np
import pytest

import rpps as rp
from rpps.sequence.lfsr import fibonacci, galois_left, galois_right

REGISTERS = [fibonacci, galois_left, galois_right]

def register(cls):
    return cls(np.array([1, 0, 0, 0], bool), np.array([4, 3])) # x^4 + x^3 + 1: primitive

def output(reg, n):
    return [int(reg.get_bit()) for _ in range(n)]

@pytest.mark.parametrize("cls", REGISTERS)
def test_a_primitive_polynomial_gives_a_maximal_length_sequence(cls):
    s = output(register(cls), 45)
    assert s[:15] == s[15:30] == s[30:] and sum(s[:15]) == 8
    assert all(s[:15] != s[p:p + 15] for p in (1, 3, 5)) # no shorter period

@pytest.mark.parametrize("cls", REGISTERS)
def test_reset_returns_to_the_seed_and_copies_are_independent(cls):
    reg = register(cls)
    first = output(reg, 20)
    copy, fresh = reg.clone(), reg.fresh()
    assert output(fresh, 20) == first
    assert output(copy, 10) == output(reg, 10) # the clone goes on from where it was taken
    output(copy, 3)
    assert copy.lfsr.tolist() != reg.lfsr.tolist()
    reg.reset()
    assert output(reg, 20) == first

def feedthrough(register, poly=(7, 4)):
    return rp._config.load_obj("scramble", "t", {"base": "scramble", "type": "feedthrough", "register": register,
                                                 "poly": list(poly), "seed": [1, 0, 1, 1, 0, 0, 1]})

@pytest.mark.parametrize("register", ["fibonacci", "galois_left", "galois_right"])
def test_every_register_form_scrambles_with_the_polynomials_delays(register, rng):
    s = feedthrough(register)
    data = rng.integers(0, 2, 400).astype(bool)
    y = np.asarray(s.encode(data)).astype(bool)
    assert s.delays() == [4, 7]
    assert np.mean(y[7:] != data[7:]) > 0.3
    assert np.array_equal(np.asarray(feedthrough(register).decode(y)).astype(bool), data)

def test_the_two_galois_forms_mirror_each_other():
    seed, taps = np.array([1, 0, 1, 1, 0, 0, 0], bool), np.array([7, 4])
    left, right = galois_left(seed, taps), galois_right(seed[::-1], taps)
    assert output(left, 200) == output(right, 200)

FORMS = [(fibonacci, [4, 7]), (fibonacci, [1, 16]), (galois_left, [7, 4]), (galois_right, [7, 4])]

def stepped(reg, bits, descramble):
    """(the bits out, the register after) a bit at a time: what the block forms must give"""
    c = reg.clone()
    return [bool(c.advance(b, descramble)) for b in bits], c.lfsr.tolist()

@pytest.mark.parametrize("cls,poly", FORMS)
@pytest.mark.parametrize("descramble", [False, True])
def test_a_block_is_the_register_stepped(cls, poly, descramble, rng):
    L = max(poly)
    reg = cls(rng.integers(0, 2, L).astype(bool), np.array(poly))
    for n in (0, 1, L - 1, L, L + 1, 3*L, 1000): # (from where the last left it)
        bits = rng.integers(0, 2, n).astype(np.uint8)
        want, after = stepped(reg, bits, descramble)
        got = reg.descramble(bits) if descramble else reg.scramble(bits)
        assert got.tolist() == want and reg.lfsr.tolist() == after

@pytest.mark.parametrize("cls,poly", FORMS)
def test_get_bits_is_get_bit_repeated(cls, poly, rng):
    L = max(poly)
    a = cls(rng.integers(0, 2, L).astype(bool), np.array(poly))
    b = a.clone()
    for n in (1, L - 1, L, 500):
        assert a.get_bits(n).astype(int).tolist() == output(b, n)
        assert a.lfsr.tolist() == b.lfsr.tolist()

@pytest.mark.parametrize("cls,poly", FORMS)
def test_registers_run_together_a_row_each(cls, poly, rng):
    L = max(poly)
    seeds = rng.integers(0, 2, (5, L)).astype(bool)
    many = cls(seeds, np.array(poly))
    ones = [cls(seed, np.array(poly)) for seed in seeds]
    bits = rng.integers(0, 2, (5, 300)).astype(np.uint8)
    for got, want in ((many.scramble(bits), [r.scramble(b) for r, b in zip(ones, bits)]),
                      (many.descramble(bits[:, :3]), [r.descramble(b[:3]) for r, b in zip(ones, bits)]),
                      (many.get_bits(40), [r.get_bits(40) for r in ones])):
        assert np.array_equal(got, np.stack(want))
    assert np.array_equal(many.lfsr, np.stack([r.lfsr for r in ones]))
