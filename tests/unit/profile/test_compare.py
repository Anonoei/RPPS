"""rpps.profile.compare: a transmission against a reference"""
import numpy as np
import pytest
import rpps as rp

def lte(frames=4):
    tx = rp.profile.load("lte/downlink", n_rb=6, pci=77).tx()
    outs = [tx(frames=10*frames, rate=14e3*128), tx.flush()]
    return np.concatenate([np.asarray(o.data) for o in outs if o is not None])

def test_a_scaled_shifted_copy_matches():
    ref = lte()
    x = np.concatenate((np.zeros(37), 0.5j*ref))
    r = rp.profile.compare(x, ref, profile="lte/downlink", n_rb=6)
    assert r.ok and r.lag == 37 and abs(r.gain - 0.5j) < 1e-4

def test_a_wrong_cell_is_named():
    ref = lte()
    x = ref.copy()
    at = 12*1920 + sum(128 + cp for cp in (10, 9, 9)) # subframe 12, symbol 3, past nothing of its prefix
    body = np.fft.fft(x[at + 9:at + 137])
    body[-5] += 6.0
    y = np.fft.ifft(body)
    x[at:at + 137] = np.concatenate((y[-9:], y))
    r = rp.profile.compare(x, ref, profile="lte/downlink", n_rb=6)
    assert not r.ok and r.differ == [12]
    assert [(l, k) for l, k, _ in r.symbols(12)] == [(3, [-5])]
    assert "symbol 3" in r.text() and "-5" in r.text()

def test_a_wrong_frame_does_not_move_the_gain():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=4000) + 1j*rng.normal(size=4000)
    x = ref.copy()
    x[1000:1100] *= 3
    r = rp.profile.compare(x, ref, frame=100)
    assert r.differ == [10] and abs(r.gain - 1) < 1e-9

def test_lengths_that_differ():
    ref = np.exp(1j*np.arange(1000)**2/300)
    r = rp.profile.compare(ref[:900], ref, frame=100)
    assert not r.ok and not r.differ and r.rest == (0, 100)

def test_parameters_without_a_profile():
    with pytest.raises(ValueError, match="no profile"):
        rp.profile.compare(np.ones(10), np.ones(10), n_rb=6)
