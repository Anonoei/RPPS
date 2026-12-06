"""`rx(batch=)` says what the plain receiver says"""
import numpy as np
import pytest

import rpps as rp
from support.gridref import lte, nr
import support.gridref.nr.phy
import support.gridref.nr.tx

FS = {6: 1.92e6, 25: 7.68e6}

def _signal(n_rb=25, ports=2, frames=12, snr_db=None, delay=0, **more):
    sib = np.random.default_rng(1).integers(0, 2, 224).astype(np.uint8)
    y = lte.tx.downlink(pci=77, ports=ports, n_rb=n_rb, frames=frames, sib=sib, **more)
    return np.asarray(lte.tx.channel(y, fs=FS[n_rb], snr_db=snr_db, delay=delay, seed=4), np.complex64), FS[n_rb]

def _run(y, fs, n_rb, block, drop=None, load={}, **how):
    """Every message; drop: (a, n) the radio lost n samples at a (positions move on, as a source's do)"""
    rx = rp.profile.load("lte/downlink", n_rb=n_rb, **load).rx(**how)
    a, n = drop or (len(y), 0)
    y = np.concatenate((y[:a], y[a + n:]))
    stream, out = rp.Data(y[:0], Fs=fs).stream, []
    for i in range(0, len(y), block):
        stream.pos = i + (n if i >= a else 0)
        rx(rp.Data(y[i:i + block], Fs=fs, stream=stream, flush=i + block >= len(y)))
        out += rx.take_messages()
    return [(m.sample, m.kind, m.crc_ok, m.fields, m.payload) for m in sorted(out, key=lambda m: (m.sample, m.kind))]

def _same(got, want):
    assert {kind.split("_")[0] for _, kind, ok, _, _ in want if ok is not False} >= {"cfi", "pbch", "pdcch"}
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert a == b

@pytest.mark.parametrize("n_rb, ports, batch, block, more", [
    (25, 2, 20, 65536, {}), (6, 1, 7, 4096, {}), (25, 4, 20, 1 << 20, {}),
    (25, 2, 20, 30000, {"duplex": "tdd", "snr_db": 18, "delay": 1234}),
    (6, 4, 11, 30000, {"duplex": "tdd", "uldl": 2, "cfi": 3, "snr_db": 18, "delay": 1234}),
    (25, 2, 20, 30000, {"snr_db": 4, "delay": 100})])
def test_lte_messages(n_rb, ports, batch, block, more):
    y, fs = _signal(n_rb, ports, **more)
    _same(_run(y, fs, n_rb, block, batch=batch), _run(y, fs, n_rb, block))

@pytest.mark.parametrize("hows", [({}, {"batch": 20}), ({"batch": 20}, {})])
def test_receivers_of_one_profile(hows):
    """A receiver does not change what the next one of the same loaded profile says"""
    y, fs = _signal(6, frames=6, snr_db=25)
    p = rp.profile.load("lte/downlink", n_rb=6)
    got = []
    for how in hows:
        rx = p.rx(**how)
        rx(rp.Data(y, Fs=fs, flush=True))
        got.append(sorted((m.sample, m.kind) for m in rx.take_messages()))
    assert {"cfi", "pbch", "pdcch"} <= {kind.split("_")[0] for _, kind in got[0]}
    assert got[0] == got[1]

def test_two_messages_of_a_kind_in_a_subframe():
    """System information and paging DCIs in one subframe: both, each at its own sample"""
    y, fs = _signal(cfi=3, page=True, frames=6)
    load = {"paging": True}
    want = _run(y, fs, 25, 65536, load=load)
    assert {m[3].get("rnti") for m in want if m[1] == "pdcch" and m[2]} >= {0xFFFF, 0xFFFE}
    _same(_run(y, fs, 25, 65536, load=load, batch=20), want)

@pytest.mark.parametrize("gone", [0.0037, 0.1234])
def test_samples_a_radio_dropped(gone):
    y, fs = _signal(6, frames=60, snr_db=25)
    drop = (20*20000, int(gone*fs))
    _same(_run(y, fs, 6, 20000, drop, batch=20), _run(y, fs, 6, 20000, drop))

@pytest.mark.parametrize("block", [4096, 1 << 20])
def test_a_fade(block):
    """Lost and acquired again: the periods missed count, whichever block the next one is in"""
    y, fs = _signal(6, frames=60, snr_db=25)
    a, n = int(0.2*fs), int(0.15*fs)
    rng = np.random.default_rng(0)
    y[a:a + n] = 0.05*np.std(y)*(rng.standard_normal(n) + 1j*rng.standard_normal(n))
    got = _run(y, fs, 6, block, batch=20)
    # (the plain receiver also reads a CFI from the zeros it puts out for a lock it has lost)
    zeros = lambda m: m[1] == "cfi" and m[3] == {"cfi": 0}
    _same([m for m in got if not zeros(m)], [m for m in _run(y, fs, 6, block) if not zeros(m)])

def test_a_profile_it_does_not_take_is_refused():
    with pytest.raises(rp.errors.ConfigError, match="rx\\(batch=\\)"):
        rp.profile.load("ccsds/tm_rs").rx(batch=20)

def test_a_control_by_what_a_branch_reads_is_refused(monkeypatch):
    monkeypatch.setattr(rp.symbol.FrameOrder, "SAYS_BY_LENGTH", False)
    with pytest.raises(rp.errors.ConfigError, match="drives later steps"):
        rp.profile.load("lte/downlink", n_rb=6).rx(batch=20)

NR_FC = 2185e6

def _nr(scs=15e3, common=None, nfft=512, frames=8, fc=0.0, ssb=(0,), tdra=0):
    """(samples, Fs, the profile's parameters) of an NR downlink through a carrier offset and noise"""
    common = scs if common is None else common
    rb = nr.phy.coreset0(0, scs, common, 5)["rbs"]
    sib = np.random.default_rng(2).integers(0, 2, nr.tx.sib_size(rb, tdra + 1, 2, 2)).astype(np.uint8)
    y = nr.tx.downlink(pci=17, nfft=nfft, frames=frames, sib=sib, ssb=ssb, k_ssb=2, scs=scs, scs_common=common, tdra=tdra, fc=fc)
    fs = scs*nfft
    x = nr.tx.awgn(np.concatenate((np.zeros(3000), y))*np.exp(2j*np.pi*3.3e3*np.arange(len(y) + 3000)/fs), 15, ref=y)
    return np.asarray(x, np.complex64), fs, {"scs": scs, "nfft": nfft, "fc": fc}

def _nr_run(x, fs, params, block, drop=None, **how):
    rx = rp.profile.load("nr/downlink", **params).rx(**how)
    a, n = drop or (len(x), 0)
    x = np.concatenate((x[:a], x[a + n:]))
    stream, out = rp.Data(x[:0], Fs=fs).stream, []
    for i in range(0, len(x), block):
        stream.pos = i + (n if i >= a else 0)
        rx(rp.Data(x[i:i + block], Fs=fs, stream=stream, flush=i + block >= len(x)))
        out += rx.take_messages()
    return [(m.sample, m.kind, m.crc_ok, m.fields, m.payload) for m in sorted(out, key=lambda m: (m.sample, m.kind))]

def _nr_same(got, want):
    assert {kind for _, kind, ok, _, _ in want if ok} == {"pbch", "pdcch", "pdsch"}
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert a == b

@pytest.mark.parametrize("batch, block, how", [
    (20, 100000, {}), (7, 4096, {"fc": NR_FC}), (20, 1 << 20, {"scs": 30e3}), (20, 33333, {"common": 30e3, "nfft": 1024}),
    (20, 100000, {"scs": 30e3, "common": 15e3}), (20, 100000, {"scs": 30e3, "ssb": (5,)})])
def test_nr_messages(batch, block, how):
    x, fs, params = _nr(**how)
    _nr_same(_nr_run(x, fs, params, block, batch=batch), _nr_run(x, fs, params, block))

def test_nr_samples_a_radio_dropped():
    x, fs, params = _nr(frames=40)
    drop = (int(fs)//5//20000*20000, int(0.0037*fs))
    _nr_same(_nr_run(x, fs, params, 20000, drop, batch=20), _nr_run(x, fs, params, 20000, drop))
