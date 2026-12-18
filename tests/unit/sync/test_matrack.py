"""MatTrack (`timing: mat`): the matched filter and timing in one, on numpy and on a GPU"""
from types import SimpleNamespace

import numpy as np
import pytest

import rpps as rp
from rpps.sync import settings
from rpps.sync.time import MatTrack
from support.dvbs2 import PILOT_FRAMES as FRAMES
from support.dvbs2 import pilot_capture, receive
from support.gpu import GPU, needs_gpu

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
                           y=None, dy=None, rows=None, padded=None)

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
        dev, _ = receive(x, o, {**MAT, "find_word": {"gpu": True}})
    finally:
        FrameSync._peaks = orig
    assert np.array_equal(host, data) and np.array_equal(dev, data)
    a, b = found[False], found[True]
    assert [p[0] for p in a] == [p[0] for p in b] and len(a) == len(FRAMES)
    assert max(abs(p[1] - q[1]) for p, q in zip(a, b)) < 1e-4 and max(abs(p[2] - q[2]) for p, q in zip(a, b)) < 1e-4

def test_the_rows_read_what_filtering_every_sample_would():
    """The matched filter as a matrix of rows, a row a fraction of a sample, read at the symbols only: the filtered
    stream's values (a band-limited input, which the reference's cubic reading of it follows closely)"""
    rng = np.random.default_rng(3)
    taps = np.asarray(rp.signal.filters.load("pulse/rrc/0p35").new_state(rp.Data(np.zeros(0, np.complex64), sps=4).meta).taps, dtype=np.float64)
    syms = np.zeros(40_000, np.complex128)
    syms[::4] = rng.choice([-1, 1], 10_000) + 1j*rng.choice([-1, 1], 10_000)
    x = np.convolve(syms, taps)[:40_000].astype(np.complex64)
    m = MatTrack(sps=4)
    tr = SimpleNamespace(value=1.3, rate=-2e-5, at=5000.0)
    sets = [m._window(tr, a, a + 4096, 4.0, 0.0) for a in range(2000, 30_000, 4096)]
    held = lambda rows: SimpleNamespace(buf=x, base=1000, taps=taps, y=None, dy=None, rows=rows, padded=None, gpu=None)
    ref, got = m._values(held(None), sets, 4.0), m._values(held(m._rows_of(taps)), sets, 4.0)
    assert ref.shape == got.shape and np.sqrt(np.mean(np.abs(ref - got)**2)) < 0.01*np.sqrt(np.mean(np.abs(ref)**2))

def _bursty(ppm, seed, n=60_000):
    """QPSK at 4 samples a symbol before its matched filter, the clock off by `ppm`, a little noise"""
    from rpps.signal.sample.fractional import fractional_resample
    rng = np.random.default_rng(seed)
    pulse = np.asarray(rp.signal.filters.load("pulse/rrc/0p35").new_state(rp.Data(np.zeros(0, np.complex64), sps=4).meta).taps)
    syms = np.zeros(4*n, np.complex128)
    syms[::4] = (rng.choice([-1, 1], n) + 1j*rng.choice([-1, 1], n))/np.sqrt(2)
    x = fractional_resample(np.convolve(syms, pulse).astype(np.complex64), 1 + ppm*1e-6)
    x = x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return x.astype(np.complex64)

def _rows_run(stage, x, block):
    got = [[] for _ in x]
    for a in range(0, x.shape[1] + block, block):
        out = stage.push(x[:, a:a + block] if a < x.shape[1] else None)
        for r, y in enumerate(out.numpy()):
            got[r].append(y)
    return [np.concatenate(g) for g in got]

@needs_gpu
def test_the_form_over_rows_gives_the_hosts_symbols():
    """MatTrack's own form (rp.parallel.Channels): each row's symbols as the host's stage reads them, with the clock off
    (the rate it starts from), the same however the stream is cut, and a row restarted as the others go on"""
    ppm = (0.0, 150.0, -60.0)
    signals = [_bursty(p, k) for k, p in enumerate(ppm)]
    n = min(map(len, signals))
    x = np.stack([s[:n] for s in signals])
    meta = rp.Data(x[0, :1], Fs=4e6, sps=4).meta
    matched = rp.wave.Matched(rp.signal.filters.load("pulse/rrc/0p35"))
    host = MatTrack(sps=4)
    host.fuse(matched)
    taps = np.asarray(matched.new_state(meta).taps)
    W = max(int(round(host.window*4e6)), host.min_symbols*4)
    make = lambda: GPU.mat_rows(len(x), taps, 4, W, 1.0, block=65536)
    got = _rows_run(make(), x, 65536)
    for r, y in enumerate(got):
        want = np.asarray(rp.Data(x[r], Fs=4e6, sps=4, flush=True) + host)
        assert abs(len(y) - len(want)) <= 2
        m = min(len(y), len(want))
        error = np.abs(y[:m] - want[:m])
        assert np.sqrt(np.mean(error**2)) < 0.05 and np.mean(error > 0.3) < 1e-3, (ppm[r], len(y), len(want))
    for r, y in enumerate(_rows_run(make(), x, 10_007)):
        assert len(y) == len(got[r]) and np.max(np.abs(y - got[r])) < 0.02, ppm[r]
    stage = make()
    stage.push(x[:, :65536]).numpy()
    stage.restart(1)
    after = stage.push(x[:, 65536:131072]).numpy()
    assert len(after[1]) > 8000 and np.mean(np.abs(np.abs(after[1][-4000:]) - 1) < 0.2) > 0.99

def _late(seed, ppm=20.0, quiet=600_000):
    """`_bursty` after `quiet` samples of noise: what the loop takes first is nothing"""
    rng = np.random.default_rng(seed + 100)
    noise = 0.05*(rng.standard_normal(quiet) + 1j*rng.standard_normal(quiet))
    return np.concatenate((noise.astype(np.complex64), _bursty(ppm, seed, n=150_000)))

def _matched(x):
    matched = rp.wave.Matched(rp.signal.filters.load("pulse/rrc/0p35"))
    host = MatTrack(sps=4)
    host.fuse(matched)
    return host, np.asarray(matched.new_state(rp.Data(x[:1], Fs=4e6, sps=4).meta).taps)

def _locked(y):
    """The share of symbols on QPSK's circle"""
    return np.mean(np.abs(np.abs(y) - 1) < 0.2)

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_loop_started_on_noise_starts_again_on_the_signal(seed):
    """The noise before a signal passes the gate and gives a rate of its own, which the loop could not leave: it is
    started again where the timing is far clearer, however the stream is cut"""
    x = _late(seed)
    host, _ = _matched(x)
    d = rp.Data(x, Fs=4e6, sps=4, flush=True) + host
    y = np.asarray(d)
    assert _locked(y[-100_000:]) > 0.99 and abs(d.stream.est["timing"]["ppm"] + 20) < 2
    host, _ = _matched(x)
    st, cut = None, []
    for a in range(0, len(x), 30_011):
        d = rp.Data(x[a:a + 30_011], Fs=4e6, sps=4, stream=st, flush=a + 30_011 >= len(x))
        st = d.stream
        cut.append(np.asarray(d + host))
    cut = np.concatenate(cut)
    assert len(cut) == len(y) and np.allclose(cut, y, atol=1e-4)

@needs_gpu
def test_the_form_over_rows_starts_again_as_the_host_does():
    x = np.stack([_late(seed) for seed in (0, 1, 2)])
    host, taps = _matched(x[0])
    W = max(int(round(host.window*4e6)), host.min_symbols*4)
    for r, y in enumerate(_rows_run(GPU.mat_rows(len(x), taps, 4, W, 1.0, block=65536), x, 65536)):
        want = np.asarray(rp.Data(x[r], Fs=4e6, sps=4, flush=True) + _matched(x[r])[0])
        tail = np.abs(y[-100_000:] - want[-100_000:]) # (the noise before: each follows nothing its own way)
        assert _locked(y[-100_000:]) > 0.99 and np.sqrt(np.mean(tail**2)) < 0.05, r
