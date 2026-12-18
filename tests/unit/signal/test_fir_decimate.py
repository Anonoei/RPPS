"""FIRDecimate: a filter and then Decimate, working out only the samples kept"""
import numpy as np
import pytest
from tests.support.blocks import run

import rpps as rp
from rpps.signal.filters import FIRDecimate, ShiftDecimate, ShiftFreq, low_pass
from rpps.signal.sample.down import Decimate


@pytest.mark.parametrize("ntaps,ratio", [(11, 2), (101, 10), (401, 7), (401, 1)])
@pytest.mark.parametrize("complex_", [True, False])
def test_what_a_filter_then_decimate_give_however_it_is_cut(ntaps, ratio, complex_):
    rng = np.random.default_rng(1)
    x = (rng.standard_normal(20000) + 1j*rng.standard_normal(20000)).astype(np.complex64)
    x = x if complex_ else x.real
    filt = low_pass(ntaps, 4e4, 1e6)
    want = rp.Data(x, Fs=1e6) + filt + Decimate(ratio)
    got = rp.Data(x, Fs=1e6) + FIRDecimate(filt, ratio)
    np.testing.assert_allclose(got.data, want.data, atol=1e-5)
    assert got.meta.delay == want.meta.delay and got.meta.op.Fs == want.meta.op.Fs
    blocks = [0, 1, 3, ratio, 0, 4990, 7001]
    blocks.append(len(x) - sum(blocks))
    cut = run(lambda: FIRDecimate(filt, ratio), x, blocks, Fs=1e6)
    np.testing.assert_allclose(cut, want.data, atol=1e-5)
    assert cut.dtype == got.data.dtype

@pytest.mark.parametrize("ntaps,ratio", [(11, 2), (49, 12), (401, 7), (15, 9000)])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_a_shift_a_filter_and_decimate_however_it_is_cut(ntaps, ratio, dtype):
    rng = np.random.default_rng(2)
    x = (rng.standard_normal(60000) + 1j*rng.standard_normal(60000)).astype(dtype)
    filt = low_pass(ntaps, 4e4, 1e6)
    want = rp.Data(x, Fs=1e6, cf=1e9) + ShiftFreq(-123456.7) + FIRDecimate(filt, ratio)
    got = rp.Data(x, Fs=1e6, cf=1e9) + ShiftDecimate(-123456.7, filt, ratio)
    np.testing.assert_allclose(got.data, want.data, atol=2e-5)
    assert got.meta.delay == want.meta.delay and got.meta.op.Fs == want.meta.op.Fs and got.meta.op.cf == want.meta.op.cf
    blocks = [0, 1, 3, 0, 4990, 31001]
    blocks.append(len(x) - sum(blocks))
    cut = run(lambda: ShiftDecimate(-123456.7, filt, ratio), x, blocks, Fs=1e6)
    np.testing.assert_allclose(cut, want.data, atol=2e-5)
    assert cut.dtype == got.data.dtype
