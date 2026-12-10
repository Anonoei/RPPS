"""A tone on a signal (a carrier leaking through, a CW on top of it) as identification meets it
(rpps.analysis.identify.capture)

A strong one reads as points of a constellation that is not there (QPSK as 16QAM), at no rate of it. A signal no
modulation was read in, with a line in its band, is read again with its tones cancelled (rpps.sync.CancelTones), and
what that gives is kept only where it is a modulation: a signal read at the first go keeps its lines, which may be its
own (a residual carrier)."""
import numpy as np

from ....math.spectral import lines
from ... import settings

STEPS = [{"sync": "cancel_tones"}] # (what a signal read this way needs ahead of its demodulation)

def find(x, Fs, width):
    """The frequency [Hz] of the strongest line of channel samples x within a signal `width` wide, or None"""
    S = settings.tone
    found = lines(x[:S.SAMPLES], Fs, -width/2, width/2, pfa=S.PFA, top=1)
    if not found or not found[0].significant or found[0].strength < S.STRENGTH:
        return None
    return found[0].freq

def cancelled(x, Fs):
    """x at Fs with its tones cancelled"""
    from ....base import Data
    from ....sync import CancelTones
    return np.asarray((Data(np.asarray(x, np.complex64), Fs=Fs, flush=True) + CancelTones()).data, np.complex64)
