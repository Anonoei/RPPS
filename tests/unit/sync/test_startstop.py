"""Asynchronous start-stop framing (rpps.sync.StartStop)"""
import numpy as np
import pytest

import rpps as rp


def line(chars, sps, data=7, parity="even", stop=1.5, clock=1.0, idle=4.0, seed=0, mark=-1):
    rng = np.random.default_rng(seed)
    levels = [(1, 5.0)]
    for c in chars:
        bits = [(c >> i) & 1 for i in range(data)]
        if parity:
            bits.append({"even": sum(bits) % 2, "odd": 1 - sum(bits) % 2, "mark": 1, "space": 0}[parity])
        levels += [(0, 1.0)] + [(b, 1.0) for b in bits] + [(1, stop + idle*rng.random())]
    levels.append((1, 3.0))
    edges = np.rint(np.cumsum([n for _, n in levels])*sps*clock).astype(int)
    return np.repeat([float(mark if v else -mark) for v, _ in levels],
                     np.diff(np.concatenate(([0], edges)))).astype(np.float32)

def run(stage, x, sps, cuts=None):
    sizes = [len(x)]
    if cuts is not None:
        rng, sizes = np.random.default_rng(cuts), []
        while sum(sizes) < len(x):
            sizes.append(min(int(rng.choice([0, 1, 13, 200, 3000])), len(x) - sum(sizes)))
    st, out, i = None, [], 0
    for k, n in enumerate(sizes):
        d = rp.Data(x[i:i + n], Fs=100.0*sps, sps=sps, stream=st, flush=k == len(sizes) - 1)
        st, i = d.stream, i + n
        y = d + stage
        out.append(np.asarray(y.data))
    return np.concatenate(out), st

def values(soft, data=7):
    b = (soft < 0).astype(int).reshape(-1, data)
    return (b << np.arange(data)).sum(axis=1).tolist()

CHARS = np.random.default_rng(1).integers(0, 128, 150).tolist()

@pytest.mark.parametrize("sps,parity,stop,clock", [(8, None, 1.0, 1.02), (16, "even", 1.5, 0.98), (21.3, "odd", 2.0, 1.01),
                                                   (32, "mark", 1.0, 0.97)])
def test_characters(sps, parity, stop, clock):
    x = line(CHARS, sps, parity=parity, stop=stop, clock=clock)
    y, st = run(rp.sync.StartStop(sps, 7, parity, stop), x, sps)
    assert values(y) == CHARS
    assert st.est["startstop"] == {"characters": 150, "framing": 0, "parity": 0}

def test_blocks_and_positions():
    x = line(CHARS, 16, seed=2)
    x = x + 0.5*np.random.default_rng(3).standard_normal(len(x)).astype(np.float32)
    stage = rp.sync.StartStop(16, 7, "even", 1.5)
    whole, st = run(stage, x, 16)
    for seed in range(5):
        cut, st2 = run(stage, x, 16, cuts=seed)
        assert np.array_equal(whole, cut) and st.est == st2.est

def test_noise_margin():
    """16 samples a bit, noise of 0.5 a sample on levels of 1, clocks up to 1.6% off: every character, over seeds (one
    character in 9000 is lost at 0.6)"""
    for seed in range(20):
        x = line(CHARS, 16, seed=seed, clock=1 + (seed % 5 - 2)*0.008)
        x = x + 0.5*np.random.default_rng(seed).standard_normal(len(x)).astype(np.float32)
        y, _ = run(rp.sync.StartStop(16, 7, "even", 1.5), x, 16)
        got = values(y)
        assert sum(a != b for a, b in zip(got, CHARS)) == 0 and len(got) == len(CHARS), seed

def test_parity_and_framing_errors():
    x = line([5, 6, 7], 16, idle=0.0)
    bit = lambda k: slice(int((5 + k)*16), int((6 + k)*16))
    per = 1 + 8 + 1.5
    x[bit(2)] *= -1 # a data bit of the first character: parity
    y, st = run(rp.sync.StartStop(16, 7, "even", 1.5), x, 16)
    assert values(y) == [6, 7] and st.est["startstop"]["parity"] == 1
    x = np.concatenate((line([5], 16, idle=0.0), line([7], 16)))
    x[int((5 + per - 1.5)*16):int((5 + per)*16)] = 1.0 # the first character's stop at space
    y, st = run(rp.sync.StartStop(16, 7, "even", 1.5), x, 16)
    assert st.est["startstop"]["framing"] >= 1 and values(y)[-1:] == [7] and 5 not in values(y)

def test_idle_and_empty_give_nothing():
    y, st = run(rp.sync.StartStop(16), -np.ones(5000, np.float32), 16)
    assert not len(y) and st.est["startstop"]["characters"] == 0

def test_transmit():
    bits = np.random.default_rng(4).integers(0, 2, 5*80).astype(bool)
    syms = (1 - 2*bits.astype(np.float32))
    for mark in (-1, 1):
        tx = rp.sync.StartStopTx(11.5, 5, "odd", 1.5, mark)
        st, out, i = None, [], 0
        for k, n in enumerate([0, 3, 97, 300]):
            d = rp.Data(syms[i:i + n].astype(np.complex64), Fs=50.0, sps=1, stream=st, flush=k == 3)
            st, i = d.stream, i + n
            o = d + tx
            out.append(np.asarray(o.data))
        assert o.Fs == 50.0*11.5
        y, _ = run(rp.sync.StartStop(11.5, 5, "odd", 1.5, mark), np.concatenate(out), 11.5)
        assert np.array_equal(y < 0, bits)
    with pytest.raises(ValueError):
        rp.sync.StartStop(16, parity="no")
