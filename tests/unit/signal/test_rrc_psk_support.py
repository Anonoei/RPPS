"""tests/support/signals.rrc_psk (PSK through an RRC at a fractional sps) as one banded sum, the symbol-by-symbol one it replaced"""
import numpy as np
import pytest

import rpps as rp
from support.signals import rrc_psk


def rrc_psk_loop(n, sps, M=4, beta=0.35, tau=0.0, cfo=0.0, esn0_db=20.0, seed=0, sent=False):
    rng = np.random.default_rng(seed)
    k = np.arange(-20, int(n/sps) + 20)
    sym = np.exp(2j*np.pi*rng.integers(0, M, len(k))/M + 1j*np.pi/M*(M == 4))
    t = np.arange(n)
    x = np.zeros(n, complex)
    L = int(np.ceil(10*sps))
    for kk, s in zip(k, sym):
        c = tau + kk*sps
        j0, j1 = int(max(0, np.floor(c - L))), int(min(n, np.ceil(c + L)))
        if j1 > j0:
            x[j0:j1] += s*rp.signal.filters.rrc_pulse((t[j0:j1] - c)/sps, beta)
    x *= np.exp(2j*np.pi*cfo*t)
    n0 = np.mean(np.abs(x)**2)*sps/10**(esn0_db/10)
    x = x + np.sqrt(n0/2)*(rng.standard_normal(n) + 1j*rng.standard_normal(n))
    return (x, (tau + k*sps, sym)) if sent else x


@pytest.mark.parametrize("n,sps,M,beta,tau,cfo", [(3000, 4.0, 4, 0.35, 0.0, 0.0), (5000, 3.37, 2, 0.2, 1.3, 1e-4),
                                                 (2000, 8.0, 8, 0.5, -2.5, 0.0), (64, 2.0, 4, 0.35, 0.7, 0.0)])
def test_matches_the_symbol_loop(n, sps, M, beta, tau, cfo):
    got, (at, sym) = rrc_psk(n, sps, M, beta, tau, cfo, seed=3, sent=True)
    want, (at2, sym2) = rrc_psk_loop(n, sps, M, beta, tau, cfo, seed=3, sent=True)
    assert np.array_equal(sym, sym2) and np.allclose(at, at2)
    assert np.allclose(got, want, rtol=0, atol=1e-9)
