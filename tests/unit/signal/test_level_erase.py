"""signal level and signal erase: the same output however the input is cut, and as a profile's steps"""
import numpy as np
import pytest

import rpps as rp
from rpps.profile import Profile
from tests.support.blocks import run

X = (np.arange(300, dtype=np.float32) % 17) + 1.0
CUTS = ([300], [100]*3, [77]*3 + [69], [1]*50 + [250], [0, 150, 0, 150])

@pytest.mark.parametrize("blocks", CUTS)
def test_level_is_a_shift_and_a_gain(blocks):
    y = run(lambda: rp.signal.Level(5, 2), X, blocks, Fs=1e3, sps=1)
    assert np.allclose(y, 2*(X - 5))

def test_level_on_complex_keeps_the_type():
    x = (X + 1j*X).astype(np.complex64)
    y = run(lambda: rp.signal.Level(3), x, [len(x)], Fs=1e3, sps=1)
    assert y.dtype == np.complex64 and np.allclose(y, x - 3)

@pytest.mark.parametrize("blocks", CUTS)
@pytest.mark.parametrize("delete", [False, True])
def test_erase_does_not_depend_on_the_cut(blocks, delete):
    spans = [(10, 20), (100, 101), (250, None)]
    y = run(lambda: rp.signal.Erase(spans, delete), X, blocks, Fs=1e3, sps=1)
    gone = np.zeros(len(X), bool)
    gone[10:20] = gone[100:101] = gone[250:] = True
    assert np.array_equal(y, X[~gone] if delete else np.where(gone, 0, X))

def test_erase_refuses_a_span_backwards():
    with pytest.raises(ValueError):
        rp.signal.Erase([(5, 2)])

def test_the_steps_build_from_a_profile():
    p = Profile("t", {"steps": [{"signal": "erase", "spans": [[0, 4]], "delete": True}, {"signal": "level", "level": 1}]})
    y = p.rx()(rp.Data(X[:10], Fs=1e3, sps=1, flush=True)).data
    assert np.allclose(y, X[4:10] - 1)

@pytest.mark.parametrize("sps", [4, 4.25, 8.5])
@pytest.mark.parametrize("blocks", CUTS)
def test_fixed_timing_reads_between_samples_for_a_rate_that_is_not_whole(sps, blocks):
    """`sync timing fixed`: from `offset` every sps-th sample (between two, linearly, for a rate that is not whole), however
    the input is cut"""
    x = np.sin(np.arange(300)/9.0).astype(np.float32)
    run = Profile("t", {"steps": [{"sync": "timing", "method": "fixed", "sps": sps, "offset_samples": 2}]}, params={"sps": sps}).rx()
    out, stream, i = [], None, 0
    for b in blocks:
        d = rp.Data(x[i:i + b], Fs=1e3, sps=sps, stream=stream, flush=i + b >= len(x))
        stream = d.stream
        out.append(np.asarray(run(d).data))
        i += b
    y = np.concatenate(out)
    where = 2 + sps*np.arange(len(y))
    assert np.allclose(y, np.interp(where, np.arange(len(x)), x), atol=1e-5)
    assert abs(len(y) - (len(x) - 2)/sps) <= 2
