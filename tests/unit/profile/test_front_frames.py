"""The front end's whole-frames methods give what its stages give over the same stream"""
import numpy as np
import pytest

import rpps as rp
from rpps.base import control
from rpps.base.data import Data
from support.gridref import lte

NFFT = {6: 128, 25: 512, 50: 1024}

def _ops(n_rb):
    rx = rp.profile.load("lte/downlink", n_rb=n_rb).rx()
    return [next(s.op for s in rx.trunk.slots if s.step.id == name) for name in ("ofdm", "est")]

@pytest.mark.parametrize("n_rb", [6, 25, 50])
def test_lte_subframes(n_rb):
    ofdm, est = _ops(n_rb)
    n, F = NFFT[n_rb], 23
    samples = sum(ofdm.cp_of(l) + n for l in range(14))
    rng = np.random.default_rng(n_rb)
    x = (rng.standard_normal(F*samples) + 1j*rng.standard_normal(F*samples)).astype(np.complex64)

    grid = ofdm.frames(x.reshape(F, samples), 14)
    one = Data(x, Fs=15e3*n, flush=True) + ofdm
    np.testing.assert_allclose(grid.reshape(-1), one.data, rtol=1e-5, atol=1e-5)

    seen = one + est
    H = est.estimate(grid[..., None], 14*np.arange(F))
    want = seen.csi.reshape(F, 14, n, 1, -1)[:, :, np.asarray(est.map.bins)]
    np.testing.assert_allclose(np.broadcast_to(H[:, None], want.shape), want, rtol=1e-5, atol=1e-5)

@pytest.mark.parametrize("block", [4096, 65536, 1 << 20])
def test_lte_tracking(block):
    """Beacon.frames gives step's samples, and the fields and positions it publishes"""
    sib = np.random.default_rng(1).integers(0, 2, 224).astype(np.uint8)
    y = lte.tx.channel(lte.tx.downlink(pci=77, ports=2, n_rb=6, frames=12, sib=sib), fs=1.92e6)
    y = np.asarray(y, np.complex64)[1234:] # (a stream that does not start at a frame)
    cell = next(s.op for s in rp.profile.load("lte/downlink", n_rb=6).rx().trunk.slots if s.step.id == "cell")

    whole = Data(y, Fs=1.92e6, flush=True)
    out = whole + cell
    published = [(p[0], p[1]) for p in control.of(out.meta.stream).published]

    source = rp.source.Memory(y, Fs=1.92e6)
    samples, fields, at, state = [], [], [], None
    for blk in source(block):
        state = blk.meta.state_of(cell)
        s, f, a, missed = cell.frames(np.asarray(blk.data), state, blk.meta)
        samples.append(s)
        fields.append(f)
        at.append(a)
        assert not missed.any()
    samples, at = np.concatenate(samples), np.concatenate(at)
    got = {k: np.concatenate([f[k] for f in fields]) for k in fields[0]}

    assert len(samples) >= 100
    np.testing.assert_allclose(samples.reshape(-1), out.data[:samples.size], rtol=1e-5, atol=1e-5)
    assert len(out) - samples.size < 5*samples.shape[1]*2
    assert len(published) >= len(samples)
    for i, (_, said) in enumerate(published[:len(samples)]):
        assert {k: int(v[i]) for k, v in got.items()} == {k: int(said[k]) for k in got}
