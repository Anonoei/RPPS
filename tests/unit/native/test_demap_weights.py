"""The C++ demapper with per-symbol reliability weights against the array one"""
import numpy as np
import pytest

import rpps as rp
from rpps.math import demap
from support.native import both
from support.signals import named, noisy_symbols

def llr(c, y, **kw):
    lab = c.labels().astype(bool)
    return demap.llr_rows(np, y, c.points, lab, demap.mask_matrix(lab), **kw)

def weights(shape, seed=3):
    """Faded, with erased symbols and erased dimensions"""
    rng = np.random.default_rng(seed)
    w = rng.exponential(1.0, shape)
    w[rng.random(shape) < 0.1] = 0
    return w

@pytest.mark.parametrize("name", ["QPSK", "16QAM", "qam/dvbt2_64qam", "32APSK"])
@pytest.mark.parametrize("kw", [{}, {"maxlog": True}, {"noise_var": 0.05}])
@pytest.mark.parametrize("dims", [(), (2,)])
def test_weighted_demap_equals_numpy(name, kw, dims):
    c = named(name)
    y = noisy_symbols(c, 700, 3, 0.08, 11).astype(np.complex128)
    w = weights(y.shape + dims)
    w[2] = 0 # A row wholly erased
    a, b = both(lambda: llr(c, y, weights=w, **kw))
    assert a.shape == b.shape and a.dtype == b.dtype == np.float32
    np.testing.assert_allclose(b, a, rtol=1e-5, atol=1e-3)
    assert not b[2].any()

def test_weighted_demap_of_long_rows_equals_numpy():
    c = named("16QAM")
    y = noisy_symbols(c, 10007, 2, 0.08, 12).astype(np.complex128)
    a, b = both(lambda: llr(c, y, weights=weights(y.shape + (2,))))
    np.testing.assert_allclose(b, a, rtol=1e-5, atol=1e-3)

def test_unit_weights_are_no_weights():
    c = named("16QAM")
    y = noisy_symbols(c, 5000, 2, 0.08, 13).astype(np.complex128)
    for kw in ({}, {"maxlog": True}):
        np.testing.assert_allclose(llr(c, y, weights=np.ones(y.shape), **kw), llr(c, y, **kw), rtol=1e-6, atol=1e-5)

@pytest.mark.parametrize("bad", [-1.0, np.inf, np.nan])
def test_bad_weights_are_refused(bad):
    c = named("QPSK")
    y = noisy_symbols(c, 100, 1, 0.1, 14).astype(np.complex128)
    w = np.ones(y.shape)
    w[0, 5] = bad
    for on in (True, False):
        from support.native import kernels
        with kernels(on), pytest.raises(ValueError):
            llr(c, y, weights=w)


@pytest.mark.parametrize("scale", [1e-9, 1e-3, 1e4])
def test_weights_say_only_how_reliable_symbols_are_relative_to_each_other(scale):
    """A channel's |H|^2 is no unit: weights a factor smaller or larger (a signal 60 dB weaker) give the LLRs they gave,
    the noise floor being of unit weights"""
    c = named("16QAM")
    y = noisy_symbols(c, 3000, 2, 0.08, 15).astype(np.complex128)
    w = weights(y.shape + (2,), seed=5)
    for kw in ({}, {"maxlog": True}):
        a, b = both(lambda: llr(c, y, weights=w, **kw))
        s, t = both(lambda: llr(c, y, weights=w*scale, **kw))
        np.testing.assert_allclose(s, a, rtol=1e-4, atol=1e-2)
        np.testing.assert_allclose(t, b, rtol=1e-4, atol=1e-2)
