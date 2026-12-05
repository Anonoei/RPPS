"""rpps.sync.SpreadSync: chips aligned to a spreading code's symbols"""
import numpy as np
import pytest

import rpps as rp


def chips(rng, lead, symbols=1000, esn0_db=None):
    """Barker-11 chips carrying random quarter turns, `lead` chips of nothing before"""
    code = rp.sequence.load("barker11")
    s = np.exp(0.5j*np.pi*rng.integers(0, 4, symbols))
    x = np.concatenate((np.zeros(lead), (s[:, None]*code.waveforms[0]).ravel())).astype(np.complex64)
    if esn0_db is not None:
        var = 10**(-esn0_db/10)
        x = x + np.sqrt(var/2)*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return x.astype(np.complex64), s


def run(x, block, **kw):
    op, stream, out = rp.sync.SpreadSync("barker11", **kw), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=11e6, sps=1, stream=stream, flush=i + block >= len(x))
        stream = d.stream
        out.append(np.asarray((d + op).data))
    return np.concatenate(out), stream.est["spread_sync"]


@pytest.mark.parametrize("lead", [0, 1, 5, 10, 27])
def test_the_output_starts_a_symbol_every_code_period(rng, lead):
    x, s = chips(rng, lead, esn0_db=5.0)
    y, est = run(x, len(x))
    assert est["offset"] == lead % 11
    got = y[:len(y)//11*11].reshape(-1, 11) @ rp.sequence.load("barker11").waveforms[0]/11
    k = (lead + 5)//11 # (whole symbols of nothing first: the chips are moved the short way round)
    n = min(len(got) - k, len(s))
    assert len(y) == len(x) and n >= len(s) - 1 and np.mean(np.abs(got[k:k + n] - s[:n]) < 0.7) > 0.99


@pytest.mark.parametrize("block", [1, 703, 4096])
def test_it_does_not_matter_how_the_stream_is_cut(rng, block):
    x, _ = chips(rng, 7, symbols=300, esn0_db=5.0)
    whole, _ = run(x, len(x))
    np.testing.assert_array_equal(run(x, block)[0], whole)


def test_another_offset_is_picked_up_and_noise_moves_nothing(rng):
    a, _ = chips(rng, 3, symbols=640)
    b, _ = chips(rng, 8, symbols=640)
    quiet = (0.1*(rng.standard_normal(11*640) + 1j*rng.standard_normal(11*640))).astype(np.complex64)
    y, est = run(np.concatenate((a[:3 + 11*640], quiet)), 4096)
    assert est["offset"] == 3 and est["moves"] == 0
    y, est = run(np.concatenate((a[:3 + 11*640], b)), 4096)
    assert est["moves"] == 1
