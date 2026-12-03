"""Captures written to files, as a radio's"""
import numpy as np

import rpps as rp

SHORT = 12*16384/8e6 # 12 blocks of the 8 MS/s capture

def capture(path, x, Fs, shift, rng, noise=0.05):
    n = np.arange(len(x))
    y = x*np.exp(2j*np.pi*shift/Fs*n) + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    iq = np.empty(2*len(y), np.int16)
    iq[0::2], iq[1::2] = np.round(y.real*8000), np.round(y.imag*8000)
    iq.tofile(path)
    return rp.source.File("ci16t", str(path), Fs=Fs)
