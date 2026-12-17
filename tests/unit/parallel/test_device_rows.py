"""rpps.base.rows.Chain on a GPU: the rows stay there from one operator to the next, and give what the host's give"""
import numpy as np
import pytest

import rpps as rp
from rpps import _accel
from rpps.base.device import SYMBOLS, DeviceIn
from rpps.base.rows import Chain, Rows


def _signals(rows, n):
    rng = np.random.default_rng(0)
    s = np.exp(1j*(np.pi/2*rng.integers(0, 4, (rows, n//4)) + np.pi/4)).repeat(4, 1)
    return (s + 0.05*(rng.standard_normal(s.shape) + 1j*rng.standard_normal(s.shape))).astype(np.complex64)

def _ops():
    return [rp.signal.filters.low_pass(31, 0.7e6, fs=4e6), rp.sync.time.OerderMeyr(4), rp.sync.phase.MPower(4, np.pi)]

@pytest.mark.parametrize("cuts", [[0, 1 << 17], [0, 30000, 90000, 1 << 17]])
def test_a_chain_on_the_device_gives_the_hosts_symbols(cuts):
    gpu = _accel.gpu()
    if gpu is None:
        pytest.skip("no GPU")
    x = _signals(4, 1 << 17)
    out = {}
    for where, device in (("host", None), ("gpu", gpu)):
        chain = Chain(_ops(), Fs=4e6, sps=4, rows=4, cap=1 << 15, gpu=device)
        parts = [chain(Rows(x[:, a:b]), flush=b == x.shape[1]) for a, b in zip(cuts, cuts[1:])]
        out[where] = [np.concatenate([p.row(r) for p in parts]) for r in range(4)]
    assert chain.device and not chain.forms
    for h, g in zip(out["host"], out["gpu"]):
        n = min(len(h), len(g))
        assert n > 30000 and abs(len(h) - len(g)) <= 4
        # (the same decisions once the loops have settled)
        same = (np.sign(h[2000:n].real) == np.sign(g[2000:n].real)) & (np.sign(h[2000:n].imag) == np.sign(g[2000:n].imag))
        assert same.mean() > 0.999

@pytest.mark.parametrize("taps", [None, 31], ids=["fm", "fm_filtered"])
def test_an_fm_discriminator_on_the_device_gives_the_hosts_levels(taps):
    gpu = _accel.gpu()
    if gpu is None:
        pytest.skip("no GPU")
    ops = [rp.wave.FMDemod(deviation=1e5)]
    if taps:
        ops.append(rp.signal.filters.low_pass(taps, 0.7e6, fs=4e6))
    x = _signals(3, 20000)
    cuts = [0, 3, 4, 9000, 20000] # (blocks shorter than the filter among them)
    out = {}
    for where, device in (("host", None), ("gpu", gpu)):
        chain = Chain(ops, Fs=4e6, sps=4, rows=3, gpu=device)
        parts = [chain(Rows(x[:, a:b]), flush=b == x.shape[1]).x for a, b in zip(cuts, cuts[1:])]
        out[where] = np.concatenate(parts, axis=1)
    assert len(chain.device) == len(ops) and not chain.forms
    assert not np.iscomplexobj(out["gpu"]) and not np.iscomplexobj(out["host"])
    np.testing.assert_allclose(out["gpu"], out["host"], atol=2e-3)

@pytest.mark.parametrize("lag", [1, 5])
def test_differential_on_the_device_gives_the_hosts_symbols(lag):
    gpu = _accel.gpu()
    if gpu is None:
        pytest.skip("no GPU")
    op, i = rp.symbol.Differential(lag=lag), DeviceIn(SYMBOLS, 10000, 1e6, 1)
    x = _signals(3, 20000)
    host, device = op.rows_form(i, 3), op.rows_form(i, 3, gpu)
    for a, b in zip([0, 3, 4, 9000], [3, 4, 9000, 19000]): # (blocks shorter than the lag among them)
        want = host.push(Rows(x[:, a:b]), False).x
        np.testing.assert_allclose(device.push(x[:, a:b], False).numpy(), want, atol=1e-5)
    device.stage.restart(1)
    host.stage.restart(1)
    np.testing.assert_allclose(device.push(x[:, :100], False).numpy(), host.push(Rows(x[:, :100]), False).x, atol=1e-5)

@pytest.mark.parametrize("where", ["host", "gpu"])
def test_a_reset_chain_is_a_new_one(where):
    gpu = _accel.gpu() if where == "gpu" else None
    if where == "gpu" and gpu is None:
        pytest.skip("no GPU")
    x, other = _signals(3, 30000), np.roll(_signals(3, 30000), 7, axis=1)
    ops = _ops() + [rp.symbol.load("qpsk")]
    new = Chain(ops, Fs=4e6, sps=4, rows=3, gpu=gpu)(Rows(x), flush=True).x
    chain = Chain(ops, Fs=4e6, sps=4, rows=3, gpu=gpu)
    chain(Rows(other), flush=True)
    chain.reset()
    again = chain(Rows(x), flush=True).x
    assert again.shape == new.shape
    np.testing.assert_allclose(again, new, atol=1e-4)

def _with_bursts(rows, seed=4):
    """Streams of noise with QPSK bursts of 4 samples a symbol behind a word, of different lengths"""
    rng = np.random.default_rng(seed)
    word = np.exp(1j*np.pi/2*rng.integers(0, 4, 32)).repeat(4)
    x = 0.01*(rng.standard_normal((rows, 60000)) + 1j*rng.standard_normal((rows, 60000)))
    for r in range(rows):
        at = 3000 + 700*r
        while at < 50000:
            body = np.exp(1j*(np.pi/2*rng.integers(0, 4, int(rng.integers(200, 900))) + np.pi/4)).repeat(4)
            burst = np.concatenate((word, body))
            x[r, at:at + len(burst)] += burst
            at += len(burst) + 4000
    return x.astype(np.complex64), word

@pytest.mark.parametrize("where", ["host", "gpu"])
def test_bursts_of_all_streams_are_the_rows_of_what_follows(where):
    gpu = _accel.gpu() if where == "gpu" else None
    if where == "gpu" and gpu is None:
        pytest.skip("no GPU")
    x, word = _with_bursts(3)
    ops = [rp.sync.Burst(win=64, tail=64, lead=64), rp.sync.Preamble(word, correct=True),
           rp.signal.filters.low_pass(31, 0.7e6, fs=4e6), rp.sync.time.OerderMeyr(4, window=1e-4)]
    reference = Chain(ops, Fs=4e6, sps=4, rows=3, batched=False, batch=1)(Rows(x), flush=True)
    chain = Chain(ops, Fs=4e6, sps=4, rows=3, gpu=gpu, batch=4)
    parts = [chain(Rows(x[:, a:b]), flush=b == x.shape[1]) for a, b in ((0, 17000), (17000, 60000))]
    got = {(s, t): y for p in parts for s, t, y in zip(p.source, p.start, (p.row(k) for k in range(len(p))))}
    want = {(s, t): reference.row(k) for k, (s, t) in enumerate(zip(reference.source, reference.start))}
    assert len(want) > 8 and got.keys() == want.keys()
    if gpu is not None:
        assert len(chain.body.device) == 2 and len(chain.body.before) == 1
    for key, w in want.items():
        g = got[key]
        if gpu is None:
            np.testing.assert_allclose(g, w, atol=1e-4)
            continue
        assert abs(len(g) - len(w)) <= 2
        n = min(len(g), len(w)) - 8 # (the burst's end: zeros follow it on the device)
        assert np.mean(np.abs(g[:n] - w[:n]) < 0.05) > 0.98

@pytest.mark.parametrize("op", [rp.wave.AMDemod(alpha=None), rp.wave.Stagger(rail="i"), rp.wave.Stagger()],
                         ids=["envelope", "stagger_i", "stagger_q"])
def test_envelope_and_stagger_on_the_device(op):
    gpu = _accel.gpu()
    if gpu is None:
        pytest.skip("no GPU")
    x = _signals(3, 20000)
    out = {}
    for where, device in (("host", None), ("gpu", gpu)):
        chain = Chain([op], Fs=4e6, sps=4, rows=3, gpu=device)
        cuts = [0, 1, 2, 9000, 20000]
        out[where] = np.concatenate([chain(Rows(x[:, a:b])).x for a, b in zip(cuts, cuts[1:])], axis=1)
    assert len(chain.device) == 1
    assert out["gpu"].dtype == out["host"].dtype
    np.testing.assert_allclose(out["gpu"], out["host"], atol=1e-5)
