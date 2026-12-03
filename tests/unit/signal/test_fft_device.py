"""The GPU's channel transforms (`gpu.fft_channels`) against numpy, over sizes and buffer limits"""
import numpy as np
import pytest

from support.gpu import GPU, needs_gpu


def _cplx(rng, shape):
    return (rng.normal(size=shape) + 1j*rng.normal(size=shape)).astype(np.complex64)


@needs_gpu
@pytest.mark.parametrize("limit", [None, 8*2048*3]) # (the second: a few rows a submission)
@pytest.mark.parametrize("n", [512, 1024]) # an odd and an even power of two
def test_channels_are_numpys(n, limit, monkeypatch):
    """Channels of odd and even powers, two of one size (transformed together) and one keeping more than the others"""
    if limit:
        monkeypatch.setattr(GPU, "max_binding", limit)
    rng = np.random.default_rng(0)
    rows = 7
    segs = _cplx(rng, (rows, n))
    channels = []
    for m, first, keep in ((64, 8, 48), (128, 0, 128), (64, 16, 32), (2, 0, 2), (256, 32, 192)):
        channels.append((np.sort(rng.choice(n, m, replace=False)), rng.random(m).astype(np.float32), first, keep,
                         np.exp(2j*np.pi*rng.random(keep)), np.exp(2j*np.pi*rng.random(rows))))
    X = np.fft.fft(segs, axis=1)
    for got, (bins, mask, first, keep, ramp, turn) in zip(GPU.fft_channels(segs, channels), channels):
        want = np.fft.ifft(X[:, bins]*mask, axis=1)[:, first:first + keep]*ramp[None, :]*turn[:, None]
        assert got.shape == want.shape
        assert np.max(np.abs(got - want)) < 2e-5*np.max(np.abs(want))*np.log2(n)
