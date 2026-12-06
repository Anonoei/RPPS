"""rpps.sync.SpreadSync's correlation kernel against its numpy loop"""
import numpy as np
import pytest

import rpps as rp
from rpps import _accel

pytestmark = pytest.mark.kernels


@pytest.mark.parametrize("code, pair", [("barker11", False), ("ieee802154_2450", True)]) # (real rows, complex rows)
@pytest.mark.parametrize("symbols", [1, 3, 64])
def test_energies(monkeypatch, code, pair, symbols):
    op = rp.sync.SpreadSync(code, pair=pair)
    rng = np.random.default_rng(symbols)
    n = 3*symbols*op.length + op.length - 1
    x = (rng.standard_normal(n + 5) + 1j*rng.standard_normal(n + 5)).astype(np.complex64)
    got = op._energies(x, 3, symbols)
    monkeypatch.setattr(_accel, "native", None)
    np.testing.assert_allclose(got, op._energies(x, 3, symbols), rtol=1e-5)
