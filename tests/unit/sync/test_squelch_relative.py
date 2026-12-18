"""rp.sync.Squelch(relative=True): the thresholds under the level the signal has had, centered on each sample"""
import numpy as np

import rpps as rp


def keyed(rng, level, noise, bursts=4, on=400, off=600, ramp=40):
    env = np.concatenate([np.concatenate((np.zeros(off), np.hanning(2*ramp)[:ramp], np.ones(on - 2*ramp),
                                          np.hanning(2*ramp)[ramp:])) for _ in range(bursts)] + [np.zeros(off)])
    x = level*env*np.exp(1j*0.3*np.arange(len(env)))
    return env, (x + noise*(rng.normal(size=len(x)) + 1j*rng.normal(size=len(x)))/np.sqrt(2)).astype(np.complex64)

def run(x, cuts=None, **kw):
    op = rp.sync.Squelch(relative=True, **kw)
    st, i, out, delay = None, 0, [], 0.0
    for n in cuts or [len(x)]:
        d = rp.Data(x[i:i + n], Fs=1e3, sps=1, flush=i + n >= len(x), stream=st)
        d.ctx.update({})
        st, i = d.stream, i + n
        o = d + op
        out.append(np.asarray(o.data))
        delay = o.delay
    return np.concatenate(out), delay

def test_the_level_of_the_signal_sets_the_threshold_not_one():
    rng = np.random.default_rng(1)
    for level in (0.01, 1.0, 30.0):
        env, x = keyed(rng, level, 0.01*level)
        y, delay = run(x, threshold_db=-6.0, hysteresis_db=0.5)
        assert abs(delay - 3/1e3) < 1e-9 # (half the window)
        y = y[3:]
        on = np.abs(y) > 0
        full = env[:len(y)] > 0.9
        assert on[full].all() # the burst at its level passes
        later = np.arange(len(y)) > 1000 # (what is before the first burst has only noise to be relative to)
        gap = (env[:len(y)] == 0) & later
        assert on[gap].mean() < 0.02 # the gaps between bursts stay shut
        foot = (env[:len(y)] < 0.3) & (env[:len(y)] > 0) & later
        assert on[foot].mean() < 0.35 # and most of the ramps' noisy foot

def test_it_is_the_same_for_any_block_cut():
    rng = np.random.default_rng(2)
    _, x = keyed(rng, 1.0, 0.02)
    whole, _ = run(x, threshold_db=-6.0, hysteresis_db=0.5)
    cut, _ = run(x, [1, 999, 1500, 1] + [len(x) - 2501], threshold_db=-6.0, hysteresis_db=0.5)
    assert np.array_equal(whole, cut)
