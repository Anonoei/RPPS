"""`correlate_bank`: each template as `correlate` gives it alone"""
import numpy as np
import pytest

from rpps.signal.filters import correlate, correlate_bank


@pytest.mark.parametrize("nx, nh", [(100, 8), (5000, 64), (20001, 256), (300, 256)])
def test_each_as_alone(nx, nh):
    rng = np.random.default_rng(0)
    noise = lambda *shape: rng.standard_normal(shape) + 1j*rng.standard_normal(shape)
    x, t = noise(nx), noise(3, nh)
    got = list(correlate_bank(x, t))
    assert len(got) == 3
    for row, c in zip(t, got):
        assert c.dtype == np.complex64
        np.testing.assert_allclose(c, correlate(x, row), rtol=0, atol=1e-4*np.sqrt(2*nh))

@pytest.mark.parametrize("lengths, offsets", [((30, 17, 30, 5, 29), (0, 31, 400, 7, 1000)),
                                              ((85,)*12, tuple(round(k*85.33) for k in range(12))),
                                              ((40,), (0,))])
@pytest.mark.parametrize("count", [1, 900, 5000])
def test_bank_as_each_alone(lengths, offsets, count):
    """CorrelationBank: template j at offset j, every output as `correlate` gives it, in chunks that cover 0 .. count - 1"""
    from rpps.signal.filters import CorrelationBank
    rng = np.random.default_rng(1)
    x = rng.standard_normal(4000) + 1j*rng.standard_normal(4000)
    temps = [rng.standard_normal(k) + 1j*rng.standard_normal(k) for k in lengths]
    got = np.zeros((len(temps), count), np.complex64)
    nxt = 0
    for at, C in CorrelationBank(temps, offsets).correlate(x, count):
        assert at == nxt and C.dtype == np.complex64
        got[:, at:at + C.shape[1]] = C
        nxt = at + C.shape[1]
    assert nxt == count
    xz = np.concatenate((x, np.zeros(count + 2000))) # (past its end x reads as zeros)
    for g, t, o in zip(got, temps, offsets):
        ref = correlate(xz[o:o + count + len(t) - 1], t)
        np.testing.assert_allclose(g, ref, rtol=0, atol=1e-4*np.sqrt(2*len(t)))
