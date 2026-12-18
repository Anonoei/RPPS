"""Symbols turned by a repeating phase (rpps.symbol.Turn): pi/4-QPSK sent with absolute labels"""
import numpy as np

import rpps as rp
from rpps.symbol import Turn


def test_round_trip_and_the_two_sets():
    rng = np.random.default_rng(0)
    c = rp.symbol.load("psk/qpsk_axes")
    bits = rng.integers(0, 2, 2*200).astype(bool)
    t = Turn([45, 0])
    sym = np.asarray((rp.Data(bits)*c*t).data)
    base = np.asarray((rp.Data(bits)*c).data)
    ang = np.rad2deg(np.angle(sym*np.conj(base)))
    assert np.allclose(ang[::2], 45, atol=1e-4) and np.allclose(ang[1::2], 0, atol=1e-4)
    assert np.array_equal(np.asarray((rp.Data(bits)*c*t / Turn([45, 0]) / c).data) < 0, bits)

def test_count_goes_on_across_blocks_and_offset():
    t = Turn([0, 90])
    x = np.ones(7, np.complex64)
    whole = np.asarray(t.encode(rp.Data(b"\x00").derive(x, rp.Category.SYMBOL, rp.dtype.SYMBOLS, rp.base.Mod, {})).data)
    d = rp.Data(b"\x00")
    a = t.encode(d.derive(x[:3], rp.Category.SYMBOL, rp.dtype.SYMBOLS, rp.base.Mod, {}))
    b = t.encode(a.derive(x[3:], rp.Category.SYMBOL, rp.dtype.SYMBOLS, rp.base.Mod, a.ctx))
    assert np.allclose(np.concatenate((np.asarray(a.data), np.asarray(b.data))), whole)
    assert np.allclose(whole[:2], [1, 1j])
    off = Turn([0, 90], offset=1)
    assert np.allclose(np.asarray(off.encode(rp.Data(b"\x00").derive(x[:2], rp.Category.SYMBOL, rp.dtype.SYMBOLS, rp.base.Mod, {})).data), [1j, 1])
