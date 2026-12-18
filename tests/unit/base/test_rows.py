"""Operators over rows (rpps.base.rows) give each stream what it gets alone, however the streams are cut into blocks"""
import importlib
import pkgutil

import numpy as np
import pytest

import rpps as rp
from rpps import _accel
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

@pytest.mark.parametrize("gpu", [False, True], ids=["host", "gpu"])
@pytest.mark.parametrize("cuts", [[0, 20000], [0, 1, 7000, 19997, 20000]])
def test_matched_rows_give_their_delay_at_the_end_as_each_alone(gpu, cuts):
    if gpu and _accel.gpu() is None:
        pytest.skip("no GPU")
    x = _streams(3, 20000)
    mf = next(s.op for s in rp.profile.load("dvbs2/normal").rx().slots if isinstance(s.op, rp.wave.Matched))
    chain = Chain([mf], Fs=4e6, sps=4, rows=3, gpu=_accel.gpu() if gpu else None)
    got = [chain(Rows(x[:, a:b]), flush=b == cuts[-1]) for a, b in zip(cuts, cuts[1:])]
    for r in range(3):
        d = rp.Data(x[r], Fs=4e6, sps=4, flush=True)
        want = np.asarray(d + mf)
        have = np.concatenate([o.row(r) for o in got])
        assert len(have) == len(want) > len(x[r])
        np.testing.assert_allclose(have, want, atol=2e-5)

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
    own = {c.__name__ for c in _stages() if "rows_form" in vars(c) and c.__module__.startswith("rpps.")
           and not getattr(vars(c)["rows_form"], "gpu_only", False)}
    assert own == {"FIR", "FMDemod", "Preamble", "AMDemod", "Stagger", "Matched"}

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

def _ragged(x, lengths, dtype=np.complex64):
    """Blocks of rows whose lengths differ: row r of block k is lengths[k][r] of x[r], on from what it had"""
    at = [0]*len(x)
    for n in lengths:
        items = [x[r, at[r]:at[r] + m].astype(dtype) for r, m in enumerate(n)]
        at = [a + m for a, m in zip(at, n)]
        yield items

@pytest.mark.parametrize("op", [rp.wave.FMDemod(0.7), rp.wave.FMDemod(deviation=5e4), rp.symbol.Differential(),
                                rp.symbol.Differential(lag=3)], ids=["fm", "fm_hz", "diff", "diff3"])
def test_rows_that_carry_samples_between_blocks(op):
    x = _streams(3, 4000)
    lengths = [[100, 0, 1], [1, 2, 0], [0, 0, 0], [900, 900, 900], [1500, 7, 2000]]
    fm = isinstance(op, rp.wave.FMDemod)
    chain = Chain([op], Fs=1e6, sps=1, rows=3)
    alone = Chain([op], Fs=1e6, sps=1, rows=3, batched=False) if fm else None
    got, want, held = [[] for _ in x], [[] for _ in x], [None]*3
    for items in _ragged(x, lengths):
        out = chain(Rows.of(items))
        for r in range(3):
            got[r].append(out.row(r))
        if fm:
            ref = alone(Rows.of(items))
            for r in range(3):
                want[r].append(ref.row(r))
    for r in range(3):
        if not fm: # (a pipe: the stream decoded whole)
            want[r] = [(rp.Data(np.concatenate([x[r, :sum(n[r] for n in lengths)]]), sps=1) / op).data]
        np.testing.assert_allclose(np.concatenate(got[r]), np.concatenate(want[r]), atol=1e-6)

def test_real_rows_through_a_real_filter_stay_real():
    x = _streams(3, 5000).real
    out = Chain([rp.signal.filters.low_pass(31, 2e5, fs=1e6)], Fs=1e6, rows=3)(Rows(x))
    assert out.x.dtype == np.float32

def _bursts(template, rows, real, seed=5):
    """Rows of noise with the template somewhere in each (row 1 has none), and a turn over the row"""
    rng = np.random.default_rng(seed)
    out = []
    for r in range(rows):
        n = 3000 + 500*r
        x = 0.05*(rng.standard_normal(n) + 1j*rng.standard_normal(n))
        if r != 1:
            at = 100 + 211*r
            x[at:at + len(template)] += template
        x = x.real + 0.3 if real else x*np.exp(1j*(2e-3*np.arange(n) + r)) # (a discriminator's offset, or a carrier's turn)
        out.append(x.astype(np.float32 if real else np.complex64))
    return out

@pytest.mark.parametrize("search", [None, 1500])
@pytest.mark.parametrize("kind", ["long", "short", "real", "repeat"])
def test_preambles_searched_together_are_found_as_alone(kind, search):
    rng = np.random.default_rng(9)
    t = np.exp(2j*np.pi*rng.random(32 if kind == "short" else 256))
    if kind == "repeat":
        t = np.tile(t[:32], 8)
        op = rp.sync.Preamble(repeat=32, window=96, search=search, gate=0.8, correct=True)
    elif kind == "real":
        t = rng.choice([-1.0, 1.0], 256)
        op = rp.sync.Preamble(t, search=search, gate=0.6, correct=True)
    else:
        op = rp.sync.Preamble(t, search=search, correct=True, offset=-20, gate=0.7)
    rows = _bursts(t, 5, kind == "real")
    chain = Chain([op], Fs=1e6, sps=1, rows=len(rows))
    cuts = [0, 700, 701, 2500, 6000]
    got = [[] for _ in rows]
    for a, b in zip(cuts, cuts[1:]):
        out = chain(Rows.of([x[a:b] for x in rows], rows[0].dtype), flush=b == cuts[-1])
        for r in range(len(rows)):
            got[r].append(out.row(r))
    found = 0
    for r, x in enumerate(rows):
        d = rp.Data(x, Fs=1e6, sps=1, flush=True) + op
        g = np.concatenate(got[r])
        assert len(g) == len(d), r
        np.testing.assert_allclose(g, np.asarray(d), atol=1e-4)
        est = chain.forms[0].stage.est(r)
        assert est["found"] == d.stream.est["preamble"]["found"]
        if est["found"]:
            found += 1
            assert est["start"] == d.stream.est["preamble"]["start"]
    assert found == 4

@pytest.mark.parametrize("op", [rp.symbol.Differential(lag=3), rp.symbol.load("qpsk")], ids=["differential", "qpsk"])
def test_the_default_form_of_a_pipe_decodes_each_stream(op):
    x = _streams(3, 3000)
    a = _run(x, [0, 3000], [op], batched=False)
    b = _run(x, [0, 1000, 3000], [op], batched=False)
    for r in range(3):
        want = (rp.Data(x[r], Fs=1e6, sps=1) / op).data
        np.testing.assert_allclose(a[r], want, rtol=1e-4, atol=1e-5)
        assert len(b[r]) == len(want)
        if not hasattr(op, "points"): # (a demapper measures each block's noise by itself)
            np.testing.assert_allclose(b[r], want, atol=1e-6)

@pytest.mark.parametrize("op", [rp.wave.AMDemod(alpha=None), rp.wave.Stagger(rail="i"), rp.wave.Stagger()],
                         ids=["envelope", "stagger_i", "stagger_q"])
def test_envelope_and_stagger_over_rows(op):
    x = _streams(3, 4000)
    lengths = [[100, 0, 1], [1, 2, 0], [900, 900, 900], [1500, 7, 2000]]
    chain = Chain([op], Fs=4e6, sps=4, rows=3)
    alone = Chain([op], Fs=4e6, sps=4, rows=3, batched=False)
    for items in _ragged(x, lengths):
        out, ref = chain(Rows.of(items)), alone(Rows.of(items))
        for r in range(3):
            np.testing.assert_allclose(out.row(r), ref.row(r), atol=1e-6)
