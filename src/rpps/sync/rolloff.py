"""A pulse's roll-off from its shape in time (`fit_rolloff`), where the roll-offs it may be are known

    beta = rp.sync.rolloff.fit_rolloff(x, Fs, baud, "qpsk", [0.2, 0.35])

The decided symbols are shaped again by each roll-off's root raised cosine; the one leaving least of x unexplained wins.
It needs far fewer symbols than the spectrum (rate.find_rolloff) and holds through echoes and a filter at the signal's
edge. A filter cutting into the edges makes a high roll-off read as a lower one, by either method.
"""
import functools

import numpy as np

from ..math.interp import fractional
from ..signal.filters import rrc_pulse
from .acquire import candidates, correct, symmetry, track_timing
from .time.mat import centres_in, matrix_mf

FIT_SYMBOLS = 2048 # Symbols fitted, at most: with the rate 2e-4 off, 11 of 540 wrong at 5 to 14 dB (4096: 28),
                   # none at 8 to 16 dB with it 1e-4 off
MIN_SYMBOLS = 256
PER = 4 # Samples a symbol the signal is fitted at: the filter bank's (`_bank`)
BLOCK = 128 # Symbols a complex gain is fitted over: a carrier left a little off moves little in one
DECIDE = 1024 # Symbols decided on one estimate of the carrier

def measured_rolloff(det):
    """A detection's roll-off: the pulse's fit (`det.pulse`) where there is one, else the spectrum's, else None"""
    pulse = getattr(det, "pulse", None)
    return pulse if pulse is not None else getattr(det, "rolloff", None)

def fit_rolloff(x, Fs, baud, mod, betas, span=12):
    """The one of `betas` whose RRC pulse x is nearest, None with no modulation, rate or MIN_SYMBOLS symbols, or silence

    x: complex baseband at Fs with the signal centred and filtered; baud: its symbol rate, as measured; mod: its
    constellation's name (rpps.sync.detect's); span: the pulse's reach either side, symbols"""
    betas = [float(b) for b in betas]
    if not (mod and baud and baud > 0 and betas):
        return None
    sps = Fs/baud
    x = np.asarray(x, np.complex128)[:int(np.ceil(FIT_SYMBOLS*sps))]
    if len(x) < (MIN_SYMBOLS + 2*span)*sps or not np.any(x):
        return None
    if len(betas) == 1:
        return betas[0]
    pts = candidates([mod])[mod]
    beta0 = sorted(betas)[len(betas)//2] # (what times and decides: any near one does)
    refined = sps
    for symbols in (1024, FIT_SYMBOLS): # The rate from a short look, then all of it (a rate a little off over all of
        refined = track_timing(x[:int(np.ceil(symbols*refined))], refined, beta0, span)[0] # them walks past a symbol)
    # At the rate given and at that one, whichever leaves less: a small roll-off's timing line is too weak to refine by
    left = np.min([_left(x, r, pts, betas, beta0, span) for r in (sps, refined)], axis=0)
    return betas[int(np.argmin(left))]

def _left(x, sps, pts, betas, beta0, span):
    """What each of `betas` leaves of x unexplained, its symbols taken `sps` samples apart"""
    for derotate in (True, False): # A first pass for the carrier's offset: the matched filter then sits on the signal
        tau = track_timing(x, sps, beta0, span, rounds=0)[1]
        c = centres_in(len(x), tau + np.ceil((span*sps + 5 - tau)/sps)*sps, sps, span)
        y = matrix_mf(x, c, sps, beta0, span)
        y = y/np.sqrt(np.mean(np.abs(y)**2))
        if derotate:
            cfo = correct(y, pts, symmetry(pts))[1]
            x = x*np.exp(-2j*np.pi*cfo/sps*np.arange(len(x)))
    sent = np.empty(len(y), np.complex128) # Each symbol as decided, on the carrier it was received on
    for k in np.array_split(np.arange(len(y)), max(1, len(y)//DECIDE)): # (short enough that what the offset's estimate
        yc, _, _ = correct(y[k], pts, symmetry(pts))                    # leaves doesn't turn the symbols past their decisions)
        decided = pts[np.argmin(np.abs(yc[:, None] - pts[None, :]), axis=1)]
        sent[k] = decided*np.exp(1j*np.angle(y[k]*np.conj(yc)))
    # x at PER samples a symbol, in step with the symbols: one filter a roll-off then serves every symbol
    k = np.arange(span, len(c) - span)
    k = k[:len(k)//BLOCK*BLOCK]
    at = (c[k, None] + sps*np.arange(PER)[None, :]/PER).ravel()
    X = fractional(x.astype(np.complex64), at, 12).reshape(-1, BLOCK*PER)
    near = np.lib.stride_tricks.sliding_window_view(sent, 2*span - 1)[k - span + 1] # each symbol's neighbours
    def residual(beta):
        Z = (near @ _bank(beta, span)).reshape(-1, BLOCK*PER)
        g = np.sum(np.conj(Z)*X, axis=1)/np.sum(np.abs(Z)**2, axis=1)
        return float(np.sum(np.abs(X - g[:, None]*Z)**2))
    return [residual(b) for b in betas]

@functools.lru_cache(maxsize=256)
def _bank(beta, span):
    """A roll-off's filters, (2 span - 1 symbols, PER samples): what symbol d from this one gives at j/PER after it"""
    d = np.arange(1 - span, span)
    return rrc_pulse(np.arange(PER)[None, :]/PER - d[:, None], beta)
