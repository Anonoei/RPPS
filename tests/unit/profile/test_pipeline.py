"""A branching receiver over several processes (rpps.profile.pipeline): what it decodes is what one process does"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError
from support.gridref import lte, nr


def lte_signal(frames=6):
    sib = np.random.default_rng(1).integers(0, 2, 224).astype(np.uint8)
    y = lte.tx.downlink(pci=77, ports=2, n_rb=6, frames=frames, sib=sib)
    return lte.tx.channel(y, cfo=3.1e3, fs=1.92e6, delay=1234, snr_db=15.0, seed=1)

def nr_signal():
    sib = np.random.default_rng(2).integers(0, 2, nr.tx.sib_size(24, 1, 2, 2)).astype(np.uint8)
    y = nr.tx.downlink(pci=17, nfft=512, frames=8, sib=sib, ssb=(0,), mcs=2, k_ssb=2)
    rng = np.random.default_rng(0)
    s = np.sqrt(np.mean(np.abs(y)**2)/10**1.5/2)
    return y + s*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))

def run(rx, x, Fs, block=20000):
    """(messages, {branch: its output}) of every block, and of what was still on its way"""
    msgs, outs = [], {}
    def keep(out):
        for name, d in out.items():
            outs.setdefault(name, []).append(np.asarray(d.data))
    for d in rp.source.Memory(x, Fs=Fs)(block):
        keep(rx(d))
        msgs += rx.take_messages()
    if hasattr(rx, "drain"):
        keep(rx.drain())
    msgs += rx.take_messages()
    said = sorted((m.sample, m.kind, str(m.crc_ok), repr(sorted(m.fields.items()))) for m in msgs)
    return said, {k: np.concatenate(v) for k, v in outs.items()}

def same(a, b):
    assert a[0] == b[0] and len(a[0]) > 10
    for name in a[1]:
        assert np.array_equal(a[1][name], b[1].get(name, a[1][name][:0])), name

@pytest.mark.parametrize("name,params,signal,Fs,workers", [
    ("lte/downlink", {"n_rb": 6}, lte_signal, 1.92e6, [["pbch", "pcfich"], ["pdcch", "pdcch_0", "pdcch_2"], ["pdsch"]]),
    ("nr/downlink", {}, nr_signal, 7.68e6, 3)])
def test_the_processes_decode_what_one_does(name, params, signal, Fs, workers):
    """Controls, `select` and `take` across the processes; then again after a reset"""
    x, p = signal(), rp.profile.load(name, **params)
    want = run(p.rx(), x, Fs)
    with p.rx(workers=workers) as rx:
        same(want, run(rx, x, Fs))
        rx.reset()
        same(want, run(rx, x, Fs))
    with pytest.raises(RuntimeError, match="closed"):
        rx(next(iter(rp.source.Memory(x, Fs=Fs)(20000))))

@pytest.mark.parametrize("flush", [True, False])
def test_close_ends_every_process(flush):
    """Each is told to stop (none is killed), whether or not what they were given is done"""
    x, Fs = lte_signal(), 1.92e6
    rx = rp.profile.load("lte/downlink", n_rb=6).rx(workers=3)
    run(rx, x, Fs)
    if not flush:
        rx(rp.Data(x[:60000], Fs=Fs))
    processes = rx._processes
    rx.close()
    assert [p.exitcode for p in processes] == [0, 0, 0]

def test_workers_that_cannot_be():
    p = rp.profile.load("lte/downlink", n_rb=6)
    with pytest.raises(ConfigError, match="in order"):
        p.rx(workers=[["pdsch"], ["pbch"]])
    with pytest.raises(ConfigError, match="1 process"):
        p.rx(workers=0)
    with pytest.raises(ConfigError, match="progress"):
        p.rx(workers=2, progress=print)

def test_the_processes_start_over_at_a_gap():
    """Samples a radio dropped (the positions move on): the same frames as one process, before and after"""
    x, p, fs = lte_signal(20), rp.profile.load("lte/downlink", n_rb=6), 1.92e6
    a, cut = 60000, 7111
    rest = np.concatenate((x[:a], x[a + cut:]))

    def over(rx):
        stream, msgs = rp.Data(rest[:0], Fs=fs).stream, []
        for i in range(0, len(rest), 20000):
            stream.pos = i + (cut if i >= a else 0)
            rx(rp.Data(rest[i:i + 20000], Fs=fs, stream=stream))
            msgs += rx.take_messages()
        if hasattr(rx, "drain"):
            rx.drain()
        msgs += rx.take_messages()
        return sorted((m.sample, m.kind, str(m.crc_ok)) for m in msgs)

    want = over(p.rx())
    assert [m for m in want if m[0] > a + cut and m[1] == "pdsch"]
    with p.rx(workers=2) as rx:
        assert over(rx) == want
