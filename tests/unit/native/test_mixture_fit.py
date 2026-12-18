"""The mixture fit's C++ kernel (rpps._native.mixture_fit) against the numpy reference (rpps.math.prob.mixture_fit)"""
import numpy as np
import pytest

from rpps.math.prob import mixture_fit
from support.native import both


def _points(M):
    if M == 4:
        return np.exp(1j*(np.pi/4 + np.pi/2*np.arange(4)))
    g = np.arange(int(np.sqrt(M))) * 2 - (int(np.sqrt(M)) - 1)
    p = (g[:, None] + 1j*g[None, :]).ravel()
    return p/np.sqrt(np.mean(np.abs(p)**2))

@pytest.mark.parametrize("M, snr_db", [(4, 3.0), (4, 15.0), (16, 12.0), (64, 20.0), (256, 24.0), (256, 5.0)])
def test_fit_matches_reference(M, snr_db):
    rng = np.random.default_rng(M)
    pts = _points(M)
    var = 0.5/10**(snr_db/10)
    y = rng.choice(pts, 5000) + np.sqrt(var)*(rng.normal(size=5000) + 1j*rng.normal(size=5000))
    y = y/np.sqrt(np.mean(np.abs(y)**2))
    ref, got = both(lambda: mixture_fit(y, pts))
    np.testing.assert_allclose(got, ref, rtol=1e-9)

def test_given_variance_skips_the_fit():
    rng = np.random.default_rng(3)
    pts = _points(16)
    y = rng.choice(pts, 2000) + 0.1*(rng.normal(size=2000) + 1j*rng.normal(size=2000))
    ref, got = both(lambda: mixture_fit(y, pts, var=0.02))
    assert got[1] == 0.02
    np.testing.assert_allclose(got, ref, rtol=1e-9)


def test_rectangular_grid_matches_reference():
    rng = np.random.default_rng(7)
    pts = (np.arange(-3, 4, 2)[:, None] + 1j*np.array([-1, 1])[None, :]).ravel()/np.sqrt(6)
    y = rng.choice(pts, 3000) + 0.15*(rng.normal(size=3000) + 1j*rng.normal(size=3000))
    ref, got = both(lambda: mixture_fit(y, pts))
    np.testing.assert_allclose(got, ref, rtol=1e-9)
