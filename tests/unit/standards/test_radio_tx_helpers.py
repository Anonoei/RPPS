"""The test transmitters in tests/support/radio_tx.py do what their names say (they stand in for a standard's text in a test)"""
import numpy as np

import rpps as rp
from support import radio_tx as tx

def test_psk_points_and_linear_modulation_hold_their_levels():
    pts = tx.psk([0, 1, 2, 3], 4)
    assert np.allclose(pts, [1, 1j, -1, -1j]) and np.allclose(np.abs(tx.psk([0, 5], 8, np.pi/4)), 1)
    held = tx.linear(pts, 4)
    assert len(held) == 16 and np.allclose(held[4:8], 1j)
    shaped = tx.linear(pts, 4, tx.rrc(0.35, 4))
    assert len(shaped) == 16 and np.allclose(shaped[::4], pts, atol=0.5) # (a root-raised cosine alone is not zero ISI)

def test_spreading_and_ofdm():
    chips = tx.spread([1, -1], np.array([1, 1, -1, 1]))
    assert list(chips.real) == [1, 1, -1, 1, -1, -1, 1, -1]
    grid = np.zeros((2, 16), complex)
    grid[:, 3] = 1
    y = tx.ofdm(grid, 16, 4)
    assert len(y) == 2*20 and np.allclose(y[:4], y[16:20]) and np.isclose(np.mean(np.abs(y[4:20])**2), 1/16) # (one of 16 bins used)
    assert np.allclose(np.fft.fft(y[4:20])/np.sqrt(16), grid[0])

def test_impairments_set_the_offset_the_noise_and_the_silence():
    x = np.ones(4000, np.complex64)
    y = tx.impair(x, 1e6, cfo=25e3, snr_db=20, lead=100, tail=50)
    assert len(y) == 4150 and np.mean(np.abs(y[:100])) < 0.2
    f = np.fft.fftfreq(4000, 1/1e6)[np.argmax(np.abs(np.fft.fft(y[100:4100])))]
    assert abs(f - 25e3) < 500
    noise = y[100:4100]*np.exp(-2j*np.pi*25e3*np.arange(100, 4100)/1e6) - 1
    assert abs(10*np.log10(1/np.mean(np.abs(noise)**2)) - 20) < 1.5
