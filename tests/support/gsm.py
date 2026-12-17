"""A GSM mobile's and base station's common parts written from 3GPP TS 45.003 and 45.004, for tests: parity, the rate 1/2
convolutional code and GMSK. Used by tests/unit/standards/test_gsm.py and test_gsm_rach.py"""
import numpy as np

SPS, FS = 4, 4*1625e3/6

def parity(bits, taps, width):
    """Remainder of bits(D) D^width mod g(D), g = D^width + sum D^taps, inverted"""
    r = [0]*width
    for b in list(bits):
        fb = r[0] ^ int(b)
        r = r[1:] + [0]
        for t in taps:
            r[width - 1 - t] ^= fb
    return [v ^ 1 for v in r]

def conv(u):
    u = [0, 0, 0, 0] + [int(b) for b in u]
    out = []
    for k in range(4, len(u)):
        out += [u[k] ^ u[k-3] ^ u[k-4], u[k] ^ u[k-1] ^ u[k-3] ^ u[k-4]]
    return out

def modulate(frames, sps=4, over=4, slots="equal"):
    """frames: lists of 8 bursts (148 bits each, or None: the carrier on, a dummy of ones). GMSK BT 0.3 of the differentially
    encoded bit stream, one continuous phase, guard periods 1s; returns complex samples at sps a symbol"""
    fs = sps*over
    nsym = 1250*len(frames)
    stream = np.ones(nsym*fs)         # alpha(t) as impulses placed at each bit's own instant
    imp = np.zeros(nsym*fs + 16*fs)
    start = {"equal": [625*i/4 for i in range(8)], "integer": [0, 157, 313, 469, 625, 782, 938, 1094]}[slots]
    edges = start + [1250]
    for f, bursts in enumerate(frames):
        for tn in range(8):
            b = bursts[tn]
            length = edges[tn + 1] - edges[tn]
            n = int(np.floor(length))
            bits = list(b) if b is not None else [1]*148
            bits = bits + [1]*(n - 148)
            prev = 1
            for i, d in enumerate(bits):
                a = 1 - 2*(d ^ prev); prev = d
                pos = int(round((1250*f + start[tn] + i)*fs))
                imp[pos + 8*fs] += a
            # the fraction of a symbol a 156.25-symbol slot leaves is a gap in the impulses
    delta = np.sqrt(np.log(2))/(2*np.pi*0.3)
    t = np.arange(-4*fs, 4*fs + 1)/fs
    h = np.exp(-t**2/(2*delta**2))/(np.sqrt(2*np.pi)*delta)/fs
    rect = np.ones(fs)/fs
    g = np.convolve(h, rect)*fs           # frequency pulse g(t), area 1 symbol
    g /= g.sum()
    freq = np.convolve(imp, g, mode="same")
    phase = np.pi/2*np.cumsum(freq)
    x = np.exp(1j*phase)[8*fs:8*fs + nsym*fs]
    return x[::over].astype(np.complex64)
