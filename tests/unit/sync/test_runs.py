"""Run-length timing of on-off keying (rpps.sync.RunTiming)"""
import numpy as np

import rpps as rp


def keyed(units, dot, Fs=1000.0, seed=0, jitter=0.0):
    rng = np.random.default_rng(seed)
    edge = np.flatnonzero(np.diff(units)) + 1
    runs = np.diff(np.concatenate(([0], edge, [len(units)])))
    env = np.concatenate([np.full(int(round(n*dot*Fs*(1 + jitter*rng.uniform(-1, 1)))), float(units[a]))
                          for a, n in zip(np.concatenate(([0], edge)), runs)])
    return np.concatenate((np.zeros(500), env, np.zeros(1500))).astype(np.float32)

def message(n=120, seed=1):
    """Random keying: marks of 1 or 3 units, gaps of 1, 3 or 7"""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out += [1]*int(rng.choice([1, 3])) + [0]*int(rng.choice([1, 1, 3, 7]))
    while out[-1] == 0:
        out.pop()
    return np.array(out)

def run(x, cuts=None, **kw):
    stage = rp.sync.RunTiming(**kw)
    sizes = [len(x)]
    if cuts is not None:
        rng, sizes = np.random.default_rng(cuts), []
        while sum(sizes) < len(x):
            sizes.append(min(int(rng.choice([0, 1, 99, 1000, 5000])), len(x) - sum(sizes)))
    st, out, i = None, [], 0
    for k, n in enumerate(sizes):
        d = rp.Data(x[i:i + n], Fs=1000.0, stream=st, flush=k == len(sizes) - 1)
        st, i = d.stream, i + n
        out.append(np.asarray((d + stage).data))
    return np.concatenate(out), st

def test_units_over_seeds():
    for seed in range(12):
        units = message(seed=seed)
        dot = float(np.random.default_rng(seed).uniform(0.035, 0.15))
        x = keyed(units, dot, seed=seed, jitter=0.12)
        x = x + 0.07*np.random.default_rng(seed).standard_normal(len(x)).astype(np.float32)
        y, st = run(x)
        assert np.array_equal(y[:len(units)], units) and not y[len(units):].any(), seed
        assert abs(st.est["runs"]["unit"]/dot - 1) < 0.15, seed

def test_blocks():
    x = keyed(message(), 0.06, jitter=0.1)
    x = x + 0.1*np.random.default_rng(2).standard_normal(len(x)).astype(np.float32)
    whole, st = run(x)
    for seed in range(4):
        cut, st2 = run(x, cuts=seed)
        assert np.array_equal(whole, cut) and st.est == st2.est

def test_noise_and_silence_give_nothing():
    for seed in range(5):
        n = np.random.default_rng(seed).standard_normal((2, 30000))
        y, _ = run((n[0] + 1j*n[1]).astype(np.complex64))
        assert not len(y), seed
    assert not len(run(np.zeros(5000, np.float32))[0])

def test_transmit():
    units = message(40)
    d = rp.Data(units.astype(np.complex64), Fs=1/0.06, sps=1, flush=True)
    o = d + rp.sync.RunTimingTx(60)
    assert abs(o.Fs - 1000) < 1e-6 and o.sps == 60
    y, _ = run(np.concatenate((np.zeros(300, np.float32), np.asarray(o.data).real, np.zeros(900, np.float32))))
    assert np.array_equal(y[:len(units)], units)
