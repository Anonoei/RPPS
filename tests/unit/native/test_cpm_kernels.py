"""The CPM receiver's kernels (rpps._native.cpm_*) against the numpy reference (rpps.wave.cpm)"""
import numpy as np
import pytest

import rpps as rp
from rpps.wave.cpm import load
from support.native import both


@pytest.mark.parametrize("name,reduce", [("fsk/msk", 1), ("soqpsk/irig106", 2), ("multih/artm", 3), ("fsk/pcmfm", 1)])
def test_correlate_metrics_reference(name, reduce):
    rng = np.random.default_rng(0)
    rx = load(name).receiver(8, reduce)
    T = 200
    x = rng.standard_normal((T, 8)) + 1j*rng.standard_normal((T, 8))
    derot = np.exp(1j*rng.uniform(0, 6.28, T))
    a, b = both(lambda: rx.correlate(x, derot))
    assert np.allclose(a, b, rtol=1e-12, atol=1e-12)
    m0, m1 = both(lambda: rx.metrics(a, 0.7))
    assert np.allclose(m0, m1, rtol=1e-12, atol=1e-12)
    logp = rng.uniform(-60, 0, (T, rx.trellis.C))
    logp[:, 0] = 0
    logp[3, 1:] = -np.inf
    z0, z1 = both(lambda: rx.reference(a, logp))
    assert np.allclose(z0, z1, rtol=1e-9, atol=1e-12)

@pytest.mark.parametrize("name", ["soqpsk/irig106", "multih/artm"])
def test_receiver(name):
    """The whole demodulator: the same decisions and, to rounding, LLRs"""
    mod = load(name)
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, 300*mod.bits_per_symbol).astype(bool)
    x = mod.modulate(bits, 8)*np.exp(1j*(0.9 + 2*np.pi*2e-4*np.arange(len(mod.modulate(bits, 8)))/8))
    x = (x + 0.3*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    def run():
        d = rp.Data(x, Fs=8e6, sps=8, flush=True) + rp.sync.CPMSync(mod, window=256) + rp.wave.CPMDemod(mod, window=2e-4, offset=0, fmax=3e-4)
        return d.data
    a, b = both(run)
    assert len(a) == len(b) and np.mean((a < 0) != (b < 0)) < 1e-3
    assert np.allclose(a, b, rtol=1e-3, atol=1e-2)
