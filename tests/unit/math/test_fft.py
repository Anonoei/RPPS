"""rpps.math.fft against numpy"""
import numpy as np
import pytest

from rpps import _accel
from rpps.math import fft


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("n", [1, 8, 24, 64, 96, 120, 128, 256, 512, 960, 4096, 8192, 8640, 15000, 32768])
@pytest.mark.parametrize("rows", [1, 3, 19])
@pytest.mark.parametrize("name", ["fft", "ifft"])
def test_as_numpy(n, rows, name, dtype):
    rng = np.random.default_rng(n + rows)
    x = (rng.standard_normal((rows, n)) + 1j*rng.standard_normal((rows, n))).astype(dtype)
    run, ref = getattr(fft, name), getattr(np.fft, name)
    got, want = run(x), ref(x)
    assert got.dtype == want.dtype == dtype
    np.testing.assert_allclose(got, want, atol=(1e-5 if dtype is np.complex64 else 1e-13)*np.abs(want).max())
    np.testing.assert_array_equal(run(x[-1]), got[-1]) # (alone, or among others)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128, np.int16, np.bool_])
@pytest.mark.parametrize("n,axis", [(None, 0), (None, 1), (256, -1), (64, 0), (100, 1), (512, -2)])
@pytest.mark.parametrize("norm", [None, "ortho", "forward"])
def test_numpys_arguments(rng, dtype, n, axis, norm):
    x = (100*rng.standard_normal((128, 300, 2))).astype(dtype)[..., 0]
    if np.iscomplexobj(x):
        x = x + 1j*x[::-1]
    for name in ("fft", "ifft"):
        got, want = getattr(fft, name)(x, n, axis, norm), getattr(np.fft, name)(x, n, axis, norm)
        assert got.dtype == want.dtype and got.shape == want.shape
        np.testing.assert_allclose(got, want, atol=(1e-5 if want.dtype == np.complex64 else 1e-12)*np.abs(want).max())


def test_what_numpy_refuses_is_refused():
    for bad in (lambda f: f.fft(np.zeros(0)), lambda f: f.fft(np.zeros(64), 0), lambda f: f.ifft(np.zeros(64), norm="no")):
        with pytest.raises(ValueError):
            bad(fft)


@pytest.mark.parametrize("n,hop,rows", [(64, 48, 1), (512, 384, 7), (96, 80, 3), (256, 192, 0)])
def test_fft_hops_is_fft_of_the_hops(rng, n, hop, rows):
    x = (rng.normal(size=1000*4) + 1j*rng.normal(size=1000*4)).astype(np.complex64)
    want = np.stack([x[r*hop:r*hop + n] for r in range(rows)]) if rows else np.zeros((0, n), np.complex64)
    np.testing.assert_allclose(fft.fft_hops(x, n, hop, rows), fft.fft(want) if rows else want, atol=1e-3)


@pytest.mark.parametrize("m", [32, 64, 512])
def test_ifft_bins_against_numpy(rng, m):
    n, rows, first, keep = 1024, 5, m//8, m//2
    cplx = lambda *shape: (rng.normal(size=shape) + 1j*rng.normal(size=shape)).astype(np.complex64)
    X, ramp, turn = cplx(rows, n), cplx(keep), cplx(rows)
    bins, mask = rng.integers(0, n, m), rng.random(m).astype(np.float32)
    want = np.fft.ifft(X[:, bins]*mask, axis=-1)[:, first:first + keep]*ramp[None, :]*turn[:, None]
    got = fft.ifft_bins(X, bins, mask, first, ramp, turn)
    assert got.dtype == np.complex64
    np.testing.assert_allclose(got, want, atol=1e-4*np.max(np.abs(want)))

@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape,axis", [((3, 256), -1), ((256, 3), 0), ((2, 100), -1), ((512,), -1)])
@pytest.mark.parametrize("norm", [None, "ortho"])
def test_out_takes_the_result(dtype, shape, axis, norm):
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(shape) + 1j*rng.standard_normal(shape)).astype(dtype)
    for f in (fft.fft, fft.ifft):
        want = f(x, axis=axis, norm=norm)
        out = np.empty(want.shape, want.dtype)
        assert f(x, axis=axis, norm=norm, out=out) is out
        np.testing.assert_array_equal(out, want)
        over = x.copy() # (onto the input itself)
        f(over, axis=axis, norm=norm, out=over)
        np.testing.assert_array_equal(over, want)
        strided = np.empty(want.shape[:-1] + (2*want.shape[-1],), want.dtype)[..., ::2]
        with pytest.raises(ValueError): # (a held array is written in place: C order, or refused)
            f(x, axis=axis, norm=norm, out=strided)

def test_out_of_another_shape_or_dtype_is_refused():
    x = np.ones(256, np.complex64)
    for out in (np.empty(128, np.complex64), np.empty(256, np.complex128)):
        with pytest.raises(ValueError):
            fft.fft(x, out=out)

@pytest.mark.parametrize("n", [32, 256]) # (numpy, kernel)
def test_hops_and_bins_into_a_held_array(n):
    rng = np.random.default_rng(0)
    c64 = lambda *s: (rng.standard_normal(s) + 1j*rng.standard_normal(s)).astype(np.complex64)
    x = c64(4*n)
    X = fft.fft_hops(x, n, n//2, 5)
    out = np.empty_like(X)
    assert fft.fft_hops(x, n, n//2, 5, out=out) is not None
    np.testing.assert_array_equal(out, X)
    args = X, np.arange(n//2, dtype=np.int64)*2, np.ones(n//2, np.float32), 3, c64(n//4), c64(5)
    if fft.kernel_takes(n//2) or n == 32:
        want = fft.ifft_bins(*args)
        got = np.empty_like(want)
        fft.ifft_bins(*args, out=got)
        np.testing.assert_array_equal(got, want)


def test_fast_length_is_the_longest_2_3_5_smooth_up_to_n():
    from rpps.math.fft import fast_length
    def smooth(n):
        for p in (2, 3, 5):
            while n % p == 0:
                n //= p
        return n == 1
    for n in (1, 2, 7, 97, 1000, 65530, 65531, 43686):
        m = fast_length(n)
        assert m <= n and smooth(m) and not any(smooth(k) for k in range(m + 1, n + 1)), n
    assert fast_length(0) == 0


def test_padded_length_is_the_next_the_kernel_takes():
    def takes(m):
        return m % 8 == 0 and fft.fast_length(m//8) == m//8
    for n in (1, 8, 9, 100, 2*104857, 2*65531):
        m = fft.padded_length(n)
        assert m >= n and takes(m) and not any(takes(k) for k in range(n, m)), n
    assert fft.padded_length(8*27) == 8*27


@pytest.mark.parametrize("n,native", [(7, False), (8, True), (56, False), (96, True), (100, False), (120, True), (8640, True), (8*7*7, False)])
def test_the_kernel_takes_8_times_2_3_5_smooth_lengths(n, native):
    if _accel.native is None:
        pytest.skip("the C++ kernels are off")
    assert fft.kernel_takes(n) == native


@pytest.mark.parametrize("n,hop", [(96, 72), (120, 90), (960, 700)])
def test_fft_hops_and_ifft_bins_take_lengths_of_3_and_5(rng, n, hop):
    cplx = lambda *shape: (rng.normal(size=shape) + 1j*rng.normal(size=shape)).astype(np.complex64)
    x, m = cplx(n*6), 96
    want = np.stack([x[r*hop:r*hop + n] for r in range(4)])
    np.testing.assert_allclose(fft.fft_hops(x, n, hop, 4), np.fft.fft(want), atol=1e-3)
    X, ramp, turn = cplx(4, n), cplx(m//2), cplx(4)
    bins, mask = rng.integers(0, n, m), rng.random(m).astype(np.float32)
    ref = np.fft.ifft(X[:, bins]*mask, axis=-1)[:, 5:5 + m//2]*ramp[None, :]*turn[:, None]
    np.testing.assert_allclose(fft.ifft_bins(X, bins, mask, 5, ramp, turn), ref, atol=1e-4*np.max(np.abs(ref)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16, np.bool_])
@pytest.mark.parametrize("n", [16, 32, 48, 192, 1024, 8192, 17280])
@pytest.mark.parametrize("norm", [None, "ortho", "forward"])
def test_rfft_as_numpy(rng, dtype, n, norm):
    x = (100*rng.standard_normal((5, n))).astype(dtype)
    got, want = fft.rfft(x, norm=norm), np.fft.rfft(x, norm=norm)
    assert got.dtype == want.dtype and got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=(1e-5 if want.dtype == np.complex64 else 1e-12)*np.abs(want).max())
    np.testing.assert_array_equal(fft.rfft(x[-1], norm=norm), got[-1]) # (alone, or among others)


@pytest.mark.parametrize("n,axis", [(None, 0), (None, 1), (256, -1), (64, 0), (100, 1), (512, -2), (48, 1)])
def test_rfft_numpys_arguments_and_out(rng, n, axis):
    x = (100*rng.standard_normal((128, 300))).astype(np.float32)
    got, want = fft.rfft(x, n, axis), np.fft.rfft(x, n, axis)
    assert got.dtype == want.dtype and got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=1e-5*np.abs(want).max())
    held = np.empty_like(want)
    assert fft.rfft(x, n, axis, out=held) is held
    np.testing.assert_array_equal(held, got)


def test_rfft_leaves_complex_input_and_other_lengths_to_numpy(rng):
    z = rng.standard_normal(64) + 1j*rng.standard_normal(64) # (a length the kernel has)
    for dtype in (np.complex64, np.complex128):
        with pytest.raises(TypeError): # (not cast to real: numpy refuses it)
            fft.rfft(z.astype(dtype))
    for n in (7, 24, 100, 56):
        x = rng.standard_normal(n)
        np.testing.assert_array_equal(fft.rfft(x), np.fft.rfft(x))
    with pytest.raises(ValueError):
        fft.rfft(np.zeros(32), 0)
