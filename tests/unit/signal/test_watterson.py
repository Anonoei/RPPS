"""Watterson's HF channel (rpps.signal.channel.Watterson): the paths' powers, delays and Doppler spectrum, any block cut"""
import numpy as np

import rpps as rp
from support.blocks import run


def test_paths_powers_and_doppler_spread():
    Fs, spread = 100.0, 2.0
    x = np.zeros(200000, np.complex64)
    x[::10] = 1 # impulses: each path alone at its delay
    p, f2 = np.zeros(2), np.zeros(2)
    for seed in range(8):
        y = (rp.Data(x, Fs=Fs) + rp.signal.channel.Watterson([0, 3], spread, gains_db=[0, -6], seed=seed)).data
        for i, d in enumerate((0, 3)):
            g = y[d::10]
            p[i] += np.mean(np.abs(g)**2)/8
            G = np.abs(np.fft.fft(g))**2
            f = np.fft.fftfreq(len(g), 10/Fs)
            f2[i] += np.sum(G*f*f)/np.sum(G)/8
        assert np.abs(y[1::10]).max() == 0
    assert np.allclose(p, np.array([1, 10**-0.6])/(1 + 10**-0.6), rtol=0.15)
    assert np.allclose(2*np.sqrt(f2), spread, rtol=0.12) # the spread: twice the spectrum's standard deviation

def test_any_block_cut():
    x = np.exp(2j*np.pi*np.random.default_rng(1).random(5000)).astype(np.complex64)
    make = lambda: rp.signal.channel.Watterson([0, 7], [0.5, 3.0], seed=4)
    whole = run(make, x, [5000], Fs=2400.0)
    assert np.allclose(run(make, x, [1, 0, 3, 996, 4000], Fs=2400.0), whole, atol=1e-5)
