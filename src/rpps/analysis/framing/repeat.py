"""The period a symbol stream repeats with"""
import numpy as np

from ..._sentinel import SENTINEL
from .. import settings
from ...math.fft import fft, ifft

def repeat_period(symbols, agree=SENTINEL, periods=3):
    """The period (symbols) the symbol stream repeats with, or None: fill, a test pattern or one frame sent again and again

    The symbols against themselves P later, |sum y[n] conj(y[n+P])| over the energy: about 1/sqrt(N) on data, the share
    of signal in signal and noise on a repeating stream, whatever the constellation and through a carrier offset (it
    turns every product alike). The shortest P whose agreement is over `agree`, seen at least `periods` times over.
    One period is all the evidence such a stream holds: a code test counted over every copy finds structure that is
    only the copying (rpps.analysis.identify runs on one period)"""
    if agree is SENTINEL:
        agree = settings.repeat.AGREE
    y = np.asarray(symbols, dtype=np.complex128)
    n = len(y)
    if n < 4*periods:
        return None
    F = fft(y - y.mean(), 1 << int(np.ceil(np.log2(2*n)))) # (a power of two: the kernel's, the same correlation)
    ac = np.abs(ifft(np.abs(F)**2)[:n//2])
    ac = ac/np.arange(n, n - len(ac), -1)/(np.mean(np.abs(y - y.mean())**2) + 1e-30) # per overlapping pair
    # Every multiple too: neighbours alike (symbols read at too high a rate, a narrow filter) agree at one lag only
    for P in np.nonzero(ac[1:] > agree)[0] + 1:
        if (periods - 1)*P >= len(ac):
            break
        if all(ac[k*P] > agree for k in range(2, periods)):
            return int(P)
    return None
