"""Operators over rows (rpps.base.rows) give each stream what it gets alone, however the streams are cut into blocks"""
import importlib
import pkgutil

import numpy as np
import pytest

import rpps as rp
from rpps.base.rows import Chain, Rows

def _streams(rows, n, seed=0):
    rng = np.random.default_rng(seed)
    s = np.exp(1j*(np.pi/2*rng.integers(0, 4, (rows, n)) + np.pi/4))*np.exp(1j*0.002*np.arange(n))
    return (s + 0.1*(rng.standard_normal((rows, n)) + 1j*rng.standard_normal((rows, n)))).astype(np.complex64)

def _run(x, cuts, ops, batched):
    chain = Chain(ops, Fs=1e6, sps=1, rows=len(x), batched=batched)
    got = [[] for _ in x]
    for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
        out = chain(Rows(x[:, a:b]), flush=b == x.shape[1])
        for r in range(len(x)):
            got[r].append(out.row(r).copy())
    return [np.concatenate(g) for g in got]

@pytest.mark.parametrize("taps", [31, 501])
@pytest.mark.parametrize("cuts", [[0, 40000], [0, 1, 700, 700, 9000, 40000]])
def test_rows_are_the_streams_one_at_a_time(taps, cuts):
    x = _streams(5, 40000)
    fir = rp.signal.filters.low_pass(taps, 2e5, fs=1e6)
    # The carrier step takes each sample's phase alone, so the filter's start (values of the size of its rounding) may
    # turn its first window's measurement: a looser bound behind it
    for ops, atol in (([fir], 2e-5), ([fir, rp.sync.phase.MPower(order=4, offset=np.pi)], 2e-3)):
        want = _run(x, [0, x.shape[1]], ops, batched=False)
        got = _run(x, cuts, ops, batched=True)
        for a, b in zip(want, got):
            assert len(a) == len(b)
            np.testing.assert_allclose(b, a, atol=atol)

def test_a_restarted_row_starts_again_and_the_others_go_on():
    x = _streams(3, 8192)
    chain = Chain([rp.signal.filters.low_pass(31, 2e5, fs=1e6)], Fs=1e6, rows=3)
    first = chain(Rows(x)).x.copy()
    chain.restart(1)
    second = chain(Rows(x)).x
    np.testing.assert_allclose(second[1], first[1], atol=1e-6)
    assert np.abs(second[0][:30] - first[0][:30]).max() > 1e-3

def _stages(cls=rp.Stage):
    for sub in cls.__subclasses__():
        yield sub
        yield from _stages(sub)

def test_every_form_of_its_own_has_a_case_here():
    """Every stage takes rows through the default. One with its own form over them needs an equivalence case above, or one
    of its own, and its name here: nothing else may change what rows give"""
    for m in pkgutil.walk_packages(rp.__path__, "rpps."):
        if not (m.name.startswith("rpps.ui") or m.name.endswith("__main__") or "_native" in m.name):
            importlib.import_module(m.name)
    own = {c.__name__ for c in _stages() if "rows_form" in vars(c) and c.__module__.startswith("rpps.")}
    assert own == {"FIR"}

def test_an_array_of_a_block_is_its_array():
    d = rp.Data(np.arange(8, dtype=np.complex64), Fs=1.0, sps=1)
    assert np.shares_memory(np.asarray(d), d.data) and not np.shares_memory(np.array(d), d.data)
    assert np.asarray(d, np.complex128).dtype == np.complex128

@pytest.mark.parametrize("name", ["qpsk", "16QAM"])
@pytest.mark.parametrize("lengths", [[500, 500, 500], [500, 0, 137]])
def test_rows_of_symbols_demap_as_each_alone(name, lengths):
    c = rp.symbol.load(name) if name == "qpsk" else rp.symbol.generate(name)
    rng = np.random.default_rng(3)
    items = [c.points[rng.integers(0, len(c.points), n)].astype(np.complex64)
             + (0.05*(k + 1)*(rng.standard_normal(n) + 1j*rng.standard_normal(n))).astype(np.complex64) for k, n in enumerate(lengths)]
    out = Chain([c], Fs=1e6, sps=1, rows=len(items))(Rows.of(items))
    for r, y in enumerate(items):
        want = (rp.Data(y, sps=1) / c).data if len(y) else []
        np.testing.assert_allclose(out.row(r), want, rtol=1e-5, atol=1e-5)
