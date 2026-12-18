"""FrameSync's segments and alternatives: the CorrelationBank's sums give the peaks the segment-by-segment ones do"""
import numpy as np
import pytest

from rpps.sync.frame import FrameSync


@pytest.mark.parametrize("L, segments, search, alts, polarity", [
    (4096, 48, 0.006, 1, True),
    (256, 8, None, 4, True),
    (256, 8, None, 4, False),
    (64, 4, None, 2, True)])
def test_bank_as_direct(L, segments, search, alts, polarity):
    rng = np.random.default_rng(3)
    pres = {f"a{k}": np.exp(1j*np.pi/2*rng.integers(0, 4, L)) for k in range(alts)}
    fs = FrameSync(pres if alts > 1 else pres["a0"], segments=segments, search=search, polarity=polarity)
    N = 60000
    y = (rng.standard_normal(N) + 1j*rng.standard_normal(N))*(2.0 if search else 0.5)
    for at, k in ((N//3, 0), (2*N//3, alts - 1)):
        y[at:at + L] += list(pres.values())[k]*np.exp(1j*(2*np.pi*(search or 0)*0.4*np.arange(L) + (0 if not polarity else 1.0)))
    npos = N - 3*L
    mags = [np.zeros((alts, npos)) for _ in range(2)]
    tots = [np.zeros((alts, npos), np.complex128) for _ in range(2)]
    seg = y[:npos + L - 1]
    fs._bank_sums(seg, npos, mags[0], tots[0])
    fs._direct_sums(seg, npos, mags[1], tots[1])
    scale = np.max(mags[1])
    np.testing.assert_allclose(mags[0], mags[1], rtol=0, atol=1e-5*scale)
    if search is None:
        np.testing.assert_allclose(tots[0], tots[1], rtol=0, atol=1e-5*scale)
    peaks = fs._peaks_alt(y, L, N - 2*L)
    assert [p[0] for p in peaks] == [N//3, 2*N//3]
    if search is None:
        assert [p[3] for p in peaks] == [0, alts - 1]
