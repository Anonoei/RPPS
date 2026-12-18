"""Product codes of more than two axes, and shortened ones"""
import numpy as np
import pytest

from rpps.code import serial


def ham(n, k, poly, shorten=0):
    return {"type": "cyclic", "n": n, "k": k, "poly": poly, "extend": True, "shorten": shorten, "t": 1}

PARITY = {"type": "linear", "n": 4, "k": 3, "p": [[1], [1], [1]], "t": 0}
CODES = {
    "two axes": ({"axes": [ham(15, 11, "0x13"), ham(15, 11, "0x13", 2)]}, 99, 224),
    "shortened": ({"axes": [ham(15, 11, "0x13"), ham(15, 11, "0x13")], "shorten": 7}, 114, 249),
    "a row and more": ({"axes": [ham(15, 11, "0x13"), ham(15, 11, "0x13")], "shorten": 19}, 107, 237),
    "three axes": ({"axes": [ham(15, 11, "0x13"), ham(7, 4, "0xb"), PARITY]}, 132, 512),
}

def load(d, **more):
    return serial.init("test", {"base": "block", "type": "product", **d, **more}, None)

@pytest.mark.parametrize("name", CODES)
def test_size_and_hard_decode(name):
    d, k, n = CODES[name]
    c = load(d)
    assert (c.encoder.num, c.encoder.den) == (k, n)
    rng = np.random.default_rng(1)
    m = rng.integers(0, 2, 5*k).astype(bool)
    w = c.encoder.encode(m)
    assert len(w) == 5*n
    for i in range(5):
        w[i*n + int(rng.integers(n))] ^= True
    assert np.array_equal(c.decoder.decode(w), m)

@pytest.mark.parametrize("name", CODES)
def test_soft_decode(name):
    d, k, n = CODES[name]
    c = load(d, chase=4, iters=6)
    rng = np.random.default_rng(2)
    m = rng.integers(0, 2, 8*k).astype(bool)
    w = c.encoder.encode(m)
    y = 1 - 2.0*w + 0.42*rng.normal(size=len(w))
    assert ((y < 0) != w).sum() > 10
    assert np.array_equal(c.decoder.decode(y), m)

def test_axes_are_rows_and_columns():
    r, c = ham(15, 11, "0x13"), ham(7, 4, "0xb")
    m = np.random.default_rng(3).integers(0, 2, 44).astype(bool)
    assert np.array_equal(load({"axes": [r, c]}).encoder.encode(m), load({"rows": r, "cols": c}).encoder.encode(m))

def test_the_contiguous_axis_is_first_and_every_line_is_a_word():
    c = load(CODES["three axes"][0])
    m = np.random.default_rng(4).integers(0, 2, 132).astype(bool)
    a = c.encoder.encode(m).astype(int).reshape(4, 8, 16)
    assert np.array_equal(a[:3, :4, :11].reshape(-1), m)
    assert not (a.sum(axis=0) % 2).any() and not (a.sum(axis=1) % 2).any() and not (a.sum(axis=2) % 2).any()

def test_the_whole_array_cannot_be_left_out():
    with pytest.raises(Exception, match="can't shorten"):
        load({"axes": [ham(15, 11, "0x13"), ham(15, 11, "0x13")], "shorten": 256})
