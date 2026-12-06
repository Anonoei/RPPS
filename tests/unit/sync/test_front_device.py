"""The front's `"gpu": true`: frame sync (the matched filter's tests are in test_matrack). Without a GPU it is the host"""
import numpy as np
import pytest

import rpps as rp
from rpps.sync import FrameSync
from rpps.sync import settings
from support.gpu import GPU, needs_gpu

def test_without_a_gpu_frame_sync_is_the_hosts(monkeypatch):
    monkeypatch.setenv("RPPS_GPU", "none")
    monkeypatch.setattr(settings.frame, "GPU_MIN", 0)
    monkeypatch.setattr(settings.frame, "NATIVE_CORRELATION", 0) # (the host through the FFT: the GPU may take it)
    pre, y = _capture()
    assert FrameSync(pre, gpu=True)._peaks(y, 0, len(y) - 90)[0] == FrameSync(pre)._peaks(y, 0, len(y) - 90)[0]

def _capture(n=50_000, seed=0):
    rng = np.random.default_rng(seed)
    pre = np.exp(2j*np.pi*rng.random(90))
    y = 0.2*(rng.normal(size=n) + 1j*rng.normal(size=n))
    for at in (a for a in (1000, 20_000, 40_000) if a + 90 <= n):
        y[at:at + 90] += pre
    return pre, y.astype(np.complex64)

@needs_gpu
def test_a_short_search_stays_on_the_host(monkeypatch):
    monkeypatch.setattr(GPU, "preamble_metric", lambda *a: (_ for _ in ()).throw(AssertionError("sent to the GPU")))
    monkeypatch.setattr(settings.frame, "NATIVE_CORRELATION", 0)
    pre, y = _capture(settings.frame.GPU_MIN//2)
    FrameSync(pre, gpu=True)._peaks(y, 0, len(y) - 90)

@needs_gpu
@pytest.mark.kernels
def test_a_preamble_the_host_correlates_directly_stays_there(monkeypatch):
    monkeypatch.setattr(GPU, "preamble_metric", lambda *a: (_ for _ in ()).throw(AssertionError("sent to the GPU")))
    pre, y = _capture(4*settings.frame.GPU_MIN)
    FrameSync(pre, gpu=True)._peaks(y, 0, len(y) - 90)
