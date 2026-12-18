"""viterbi_batch on 8 sequences side by side (portable loops, AVX2, AVX-512) gives the scalar kernel's bits"""
import numpy as np
import pytest

from rpps import _accel
from rpps import code as coding
from rpps.code.types.viterbi import viterbi
from rpps.logger import Logger

pytestmark = pytest.mark.kernels


def batch(x, metric, c, end, threads=1):
    """viterbi_batch on a convolutional code's tables, as the decoder calls it"""
    d = c.decoder
    return _accel.native.viterbi_batch(np.ascontiguousarray(x, dtype=np.float64), d.patterns, metric, d._pred, d._pat,
                                       np.zeros(len(d._pred)), np.asarray(end, dtype=np.int64), threads)


@pytest.mark.parametrize("name", ["conv/k7_133_171/1_2", "conv/k3_5_7/1_2"])
@pytest.mark.parametrize("W", [1, 2, 3, 4, 5, 7, 8, 9, 12, 17, 64])
def test_every_vector_width_gives_the_scalar_kernel_bits(monkeypatch, rng, name, W):
    c = coding.load(name)
    d = c.decoder
    T = 60
    x = rng.standard_normal((W, T, d.patterns.shape[1])) * 3
    end = np.where(rng.random(W) < 0.5, -1, 0)
    monkeypatch.setenv("RPPS_NO_LANES", "1")
    want = batch(x, 1, c, end)
    monkeypatch.delenv("RPPS_NO_LANES")
    for isa in ("generic", "avx2", "avx512", ""):
        monkeypatch.setenv("RPPS_SIMD", isa)
        got = batch(x, 1, c, end)
        assert all(np.array_equal(a, b) for a, b in zip(want, got)), isa


def test_threads_and_empty_sequences(monkeypatch, rng):
    c = coding.load("conv/k7_133_171/1_2")
    m = c.decoder.patterns.shape[1]
    x = rng.standard_normal((40, 33, m))
    end = -np.ones(40, dtype=np.int64)
    one, many = batch(x, 1, c, end, 1), batch(x, 1, c, end, 4)
    assert all(np.array_equal(a, b) for a, b in zip(one, many))
    nothing = batch(x[:, :0], 1, c, end)
    assert nothing[0].shape == (40, 0)


@pytest.mark.parametrize("S,W", [(4, 5), (16, 9), (64, 16)])
def test_a_random_trellis_with_the_distance_metric(monkeypatch, rng, S, W):
    pred = rng.integers(0, S, (S, 2)).astype(np.int32)
    pat = rng.integers(0, 4, (S, 2)).astype(np.int32)
    tab = rng.standard_normal((4, 3))
    x = rng.standard_normal((W, 41, 3))
    pm0 = np.where(rng.random(S) < 0.3, np.inf, 0.0)
    pm0[0] = 0.0
    end = -np.ones(W, dtype=np.int64)
    run = lambda: _accel.native.viterbi_batch(x, tab, 0, pred, pat, pm0, end, 1)
    monkeypatch.setenv("RPPS_NO_LANES", "1")
    want = run()
    monkeypatch.delenv("RPPS_NO_LANES")
    for isa in ("generic", "avx2", "avx512"):
        monkeypatch.setenv("RPPS_SIMD", isa)
        assert all(np.array_equal(a, b) for a, b in zip(want, run())), isa


@pytest.mark.parametrize("K,n", [(3, 2), (4, 2), (7, 2), (9, 2), (7, 3), (7, 4), (5, 1)])
@pytest.mark.parametrize("metric", [0, 1])
def test_one_sequence_of_a_butterfly_trellis(monkeypatch, rng, K, n, metric):
    """viterbi_forward's vector step against its plain loop: ties (whole values) and unreached states (inf) included"""
    d = viterbi(Logger(), 1, n, K, rng.integers(0, 2, (n, K)))
    x = rng.integers(-2, 3, (97, n)).astype(np.float64)
    pm0 = np.full(d.n_states, np.inf)
    pm0[0] = 0.0
    run = lambda: _accel.native.viterbi_forward(x, d.patterns, metric, d._pred, d._pat, pm0)
    monkeypatch.setenv("RPPS_SIMD", "generic")
    dec, pm = run()
    back = _accel.native.viterbi_traceback(dec, d._pred, int(np.argmin(pm)))[0]
    monkeypatch.delenv("RPPS_SIMD")
    got = run()
    assert np.array_equal(got[0], dec) and np.array_equal(got[1], pm)
    s, want = int(np.argmin(pm)), []
    for t in range(len(dec) - 1, -1, -1):
        want.append(s)
        s = d.prev[s, dec[t, s]]
    assert np.array_equal(back, want[::-1])
    if metric == 1:
        monkeypatch.setattr(_accel, "native", None)
        py = d._forward(x, pm0)
        assert np.array_equal(py[0], dec) and np.array_equal(py[1], pm)
