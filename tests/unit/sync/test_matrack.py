"""MatTrack (`timing: mat`): the matched filter and timing in one, on numpy and on a GPU"""
from types import SimpleNamespace

import numpy as np
import pytest

import rpps as rp
from support.gpu import GPU, needs_gpu
from rpps.sync import settings
from rpps.sync.time import MatTrack
from support.dvbs2 import PILOT_FRAMES as FRAMES, pilot_capture, receive

MAT = {"timing": {"method": "mat"}}
MAT_DEV = {"timing": {"method": "mat", "gpu": True}}

@pytest.fixture(scope="module")
def s2():
    """DVB-S2 frames after a quiet start, received with a clock 20 ppm fast, a phase offset and noise"""
    return pilot_capture()

def test_the_profile_fuses_its_matched_filter():
    p = rp.profile.load("dvbs2/normal", sync=MAT)
    steps = p._build()
    shape = next(s for s in steps if s.category == "wave" and s.kind == "shape")
    timing = next(s for s in steps if s.category == "sync" and s.kind == "timing")
    assert shape.rx == [] and str(timing.rx[0][1]) == "MatTrack(matched)"

def test_dvbs2_decodes_with_a_clock_off(s2):
    x, o, data = s2
    got, st = receive(x, o, MAT)
    assert np.array_equal(got, data)
    est = st.est["timing"]
    assert abs(est["ppm"] - 20) < 1 and est["missed"] == 0

def test_any_block_cut_gives_the_same(s2):
    x, o, data = s2
    whole, _ = receive(x, o, MAT)
    cut, _ = receive(x, o, MAT, cut=30011)
    assert np.array_equal(cut, whole)

def _held(n=200_000, seed=0, cplx=False):
    rng = np.random.default_rng(seed)
    h = np.hanning(33)
    h = (h + 1j*np.roll(h, 3)*0.3) if cplx else h
    return SimpleNamespace(buf=(rng.normal(size=n) + 1j*rng.normal(size=n)).astype(np.complex64), base=1000, taps=h/np.sum(np.abs(h)),
                           y=None, dy=None)

@needs_gpu
@pytest.mark.parametrize("cplx", [False, True])
def test_the_device_reads_what_the_reference_does(cplx):
    """Filtered on the device and read at fixed-point instants: the numpy reference's values to float32 rounding"""
    m = MatTrack(sps=4)
    tr = SimpleNamespace(value=1.3, rate=-2e-5, at=5000.0)
    sets = [m._window(tr, a, a + 8192, 4.0, off) for a in range(2000, 150_000, 8192) for off in (-1.0, 0.0, 1.0)]
    ref, dev = _held(cplx=cplx), _held(cplx=cplx)
    ref.gpu, dev.gpu = None, GPU
    a, b = m._values(ref, sets, 4.0), m._values(dev, sets, 4.0)
    assert a.shape == b.shape and np.max(np.abs(a - b)) < 1e-4*np.sqrt(np.mean(np.abs(a)**2))
    np.testing.assert_allclose(m._energy(dev, sets, 4.0), m._energy(ref, sets, 4.0), rtol=1e-5)

@needs_gpu
def test_on_the_device_too(s2, monkeypatch):
    monkeypatch.setattr(settings.matrack, "GPU_MIN", 0)
    x, o, data = s2
    got, st = receive(x, o, MAT_DEV)
    assert np.array_equal(got, data)
    cut, _ = receive(x, o, MAT_DEV, cut=30011)
    assert np.array_equal(cut, got)

@needs_gpu
def test_front_and_region_on_the_device(s2, monkeypatch):
    monkeypatch.setattr(settings.matrack, "GPU_MIN", 0)
    x, o, data = s2
    got, _ = receive(x, o, MAT_DEV, parallel=rp.parallel.Parallel("thread", workers=2, gpu=True))
    assert np.array_equal(got, data)

@needs_gpu
def test_frame_sync_on_the_device_finds_the_frames_the_host_does(s2, monkeypatch):
    """The preamble and word metric on the device (single precision): the same frame starts and phases, so the same output"""
    from rpps.sync import FrameSync
    x, o, data = s2
    found = {}
    monkeypatch.setattr(settings.frame, "GPU_MIN", 0)
    monkeypatch.setattr(settings.frame, "NATIVE_CORRELATION", 0) # (the host through the FFT: the GPU may take it)
    orig = FrameSync._peaks
    def spy(self, y, lo, hi):
        r = orig(self, y, lo, hi)
        found.setdefault(self.use_gpu, []).extend(r[0])
        return r
    FrameSync._peaks = spy
    try:
        host, _ = receive(x, o, MAT)
        dev, _ = receive(x, o, {**MAT, "frame": {"gpu": True}})
    finally:
        FrameSync._peaks = orig
    assert np.array_equal(host, data) and np.array_equal(dev, data)
    a, b = found[False], found[True]
    assert [p[0] for p in a] == [p[0] for p in b] and len(a) == len(FRAMES)
    assert max(abs(p[1] - q[1]) for p, q in zip(a, b)) < 1e-4 and max(abs(p[2] - q[2]) for p, q in zip(a, b)) < 1e-4
