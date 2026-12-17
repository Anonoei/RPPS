"""Block timing and carrier estimation: the same output however the input is cut, and on a GPU as on the host"""
import numpy as np
import pytest

import rpps as rp
from support.gpu import needs_gpu


def _signal(esn0=15.0, sps=4, n=60000, seed=1):
    rng = np.random.default_rng(seed)
    s = np.exp(1j*(np.pi/2*rng.integers(0, 4, n) + np.pi/4))
    up = np.zeros(n*sps, np.complex128)
    up[::sps] = s
    k = np.arange(-8*sps, 8*sps + 1)/sps
    x = np.convolve(up, np.sinc(k)*np.cos(np.pi*0.35*k)/(1 - (0.7*k)**2 + 1e-12), "same")
    x *= np.exp(1j*(2e-4*np.arange(len(x))/sps*2 + 0.3))
    noise = np.sqrt(sps*10**(-esn0/10)/2)
    return (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def _run(stage, x, Fs, sps, cuts):
    out, ctx, stream = [], None, None
    for a, b in zip((0, *cuts), (*cuts, len(x))):
        d = rp.Data(x[a:b], Fs=Fs, sps=sps, ctx=ctx, stream=stream, flush=b == len(x))
        y = d + stage
        ctx, stream = y.ctx, y.stream
        out.append(np.asarray(y))
    return np.concatenate(out)

def _stages(gpu):
    return (rp.sync.time.OerderMeyr(4, gpu=gpu), 4e6, 4), (rp.sync.phase.MPower(4, np.pi), 1e6, 1)

@pytest.mark.parametrize("which", (0, 1))
@pytest.mark.parametrize("esn0", (15.0, 3.0))
def test_block_cuts(which, esn0):
    stage, Fs, sps = _stages(False)[which]
    x = _signal(esn0, sps=sps)
    whole = _run(stage, x, Fs, sps, ())
    cut = _run(_stages(False)[which][0], x, Fs, sps, (0, 7, 5000, 5000, 30011, 50000))
    assert len(whole) == len(cut)
    np.testing.assert_allclose(cut, whole, atol=1e-5)

@needs_gpu
@pytest.mark.parametrize("esn0", (15.0, 3.0))
def test_gpu_matches_host(esn0, monkeypatch): # (timing: the carrier has no device form)
    monkeypatch.setattr(rp.sync.settings.om, "GPU_MIN", 0)
    host, Fs, sps = _stages(False)[0]
    x = _signal(esn0, sps=sps)
    a = _run(host, x, Fs, sps, (30011,))
    b = _run(_stages(True)[0][0], x, Fs, sps, (30011,))
    assert len(a) == len(b)
    np.testing.assert_allclose(b, a, atol=3e-3)
