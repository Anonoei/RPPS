"""runner.reset(): the same output and messages as a new runner, from the operators already built"""
import numpy as np
import pytest

import rpps as rp

SYNC = {"timing": {"method": "known"}, "carrier": {"method": "mpower"}}


@pytest.fixture(scope="module")
def signal():
    p = rp.profile.load("dvbs2/normal", sync=SYNC)
    t = rp.profile.table("dvbs2/modcod")
    fields = [{"modcod": m, "pilots": 1} for m in (4, 12, 4, 12)] # (the header changes the operators)
    n = sum(t.row({**f, "short": 0})["kbch"] - 80 for f in fields)
    o = p.tx()(rp.Data(np.random.default_rng(1).integers(0, 2, n).astype(bool), Fs=1e6, sps=1, flush=True), fields=fields)
    x = np.concatenate((o.data, np.zeros(200, np.complex64))).astype(np.complex64)
    return p, lambda: rp.Data(x, Fs=o.Fs, sps=4, delay=o.delay, flush=True), n


@pytest.mark.parametrize("executor", [None, "inline", "thread"])
def test_a_reset_runner_gives_what_a_new_one_does(signal, executor):
    p, data, n = signal
    rx = p.rx(parallel=None if executor is None else rp.parallel.Parallel(executor))
    runs = []
    for _ in range(3):
        out = rx(data())
        runs.append((np.asarray(out.data), [(m.kind, m.sample, m.fields, m.crc_ok) for m in rx.take_messages()]))
        assert rx.reset() is rx
    if executor is not None:
        rx.close()
    assert len(runs[0][0]) == n and runs[0][1]
    for bits, messages in runs[1:]:
        assert np.array_equal(bits, runs[0][0]) and messages == runs[0][1]


def test_reset_puts_back_what_a_header_changed(signal):
    p, data, _ = signal
    rx = p.rx()
    built = [s.op for s in rx.slots]
    rx(data())
    assert rx._built # (the header did change operators)
    rx.reset()
    assert [s.op for s in rx.slots] == built and not any(s.params for s in rx.slots) and not rx.take_messages()
