"""The carrier acquisition kernel (mth_power_peaks) gives what MPower's numpy form gives"""
from types import SimpleNamespace

import numpy as np
import pytest

import rpps as rp
from rpps import _accel


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("order,limit", [(2, None), (4, None), (8, 0.02)])
def test_the_kernel_finds_the_numpy_peaks(monkeypatch, order, limit, dtype):
    if _accel.native is None:
        pytest.skip("no kernels")
    rng = np.random.default_rng(order)
    k = np.arange(5000)
    x = np.exp(1j*(2*np.pi*rng.integers(0, order, len(k))/order + 2*np.pi*0.01*k))
    x = (x + 0.2*(rng.standard_normal(len(k)) + 1j*rng.standard_normal(len(k)))).astype(dtype)
    op = rp.sync.phase.MPower(order=order, max_frequency=limit)
    st = SimpleNamespace(buf=x, base=100)
    spans = [(100, 1124), (1500, 2524), (3000, 4024)]
    got = op._found(st, spans)
    monkeypatch.setattr(_accel, "native", None)
    np.testing.assert_allclose(np.array(got), np.array(op._found(st, spans)), rtol=1e-6)
