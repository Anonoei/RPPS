"""Bit streams from symbols, and symbols that repeat (rpps.analysis.identify)"""
import numpy as np

from ...symbol.mapping import hard_bits
from .. import settings
from ..._sentinel import SENTINEL
from ._window import digest, keep


# --- Bit streams from symbols -------------------------------------------------------------------------

def _constellation(c):
    from ... import symbol
    return symbol.load_or_generate(c) if isinstance(c, str) else c


def diff_alphabets(constellation):
    """Phase-change alphabets a differential receiver of `constellation` would demap against: {name: Constellation}

    The PSK definitions with as many points (config/constellation/psk: QPSK is the pi/4-DQPSK alphabet, qpsk_axes 802.11b's;
    a standard's labelling is a named map on them, not another file), and the constellation itself when 1 is one of its points
    (DBPSK is BPSK)."""
    from ... import symbol
    c = _constellation(constellation)
    out = {}
    for stem in symbol.ls(blind=True).get("psk", []):
        d = symbol.load(f"psk/{stem}")
        if d.order == c.order and np.allclose(np.abs(d.points), 1, atol=1e-6):
            out[stem] = d
    if np.min(np.abs(c.points - 1)) < 1e-6:
        out[c.name] = c
    return out


def bit_streams(symbols, constellation, differential=True, keys=None):
    """Hard bits of symbols under every map a receiver that doesn't know the carrier phase or the IQ sense has to try

    ("abs", i): the constellation's map i of `blind_maps`: every rotation, with and without spectral inversion, then each
        turn of a map that labels the points turned (DVB-S2 8PSK on 8PSK): symbols a carrier put on the points as given
        carry its labels just the same, the turn being a carrier phase
    ("diff", name, i): phase changes y[n]/y[n-1] demapped with map i of a differential alphabet (`diff_alphabets`), only its
        unrotated maps (a phase change doesn't see the carrier phase, only the IQ sense)
    keys: only these. Returns {key: bits}
    """
    c = _constellation(constellation)
    y = np.asarray(symbols, dtype=np.complex128)
    out = {}
    d0 = None
    if len(y) >= settings.streams.KEEP_FROM: # (a long window is read by several steps: its streams are kept, `_window`; by what the map holds)
        d0 = (digest(y), c.name, digest(np.asarray(c._base)), digest(np.concatenate([np.asarray(m.arr).ravel() for m in c.blind_maps])))
    def one(key, make):
        return make() if d0 is None else keep(("bits", d0, key), make)
    for i, m in enumerate(c.blind_maps):
        if keys is None or ("abs", i) in keys:
            out[("abs", i)] = one(("abs", i), lambda m=m: hard_bits(y, c._base, m.arr))
    if differential and len(y) > 1:
        r = None
        for name, d in diff_alphabets(c).items():
            for i, m in enumerate(d.maps):
                if abs(np.angle(np.exp(1j*m.rotation))) > 1e-6:
                    continue
                if keys is None or ("diff", name, i) in keys:
                    if r is None:
                        r = y[1:]/np.where(np.abs(y[:-1]) < 1e-12, 1.0, y[:-1])
                        r = r/np.maximum(np.abs(r), 1e-12)
                    out[("diff", name, i)] = one(("diff", name, i), lambda d=d, m=m: hard_bits(r, d.points, m.arr))
    return out

# --- One answer: which code a symbol stream carries ------------------------------------------------------


def repeat_period(symbols, agree=SENTINEL, periods=3):
    """The period (symbols) the symbol stream repeats with, or None: fill, a test pattern or one frame sent again and again

    The symbols against themselves P later, |sum y[n] conj(y[n+P])| over the energy: about 1/sqrt(N) on data, the share
    of signal in signal and noise on a repeating stream, whatever the constellation and through a carrier offset (it
    turns every product alike). The shortest P whose agreement is over `agree`, seen at least `periods` times over.
    One period is all the evidence such a stream holds: a code test counted over every copy finds structure that is
    only the copying (rpps.analysis.identify runs on one period)"""
    if agree is SENTINEL:
        agree = settings.streams.REPEAT_AGREE
    y = np.asarray(symbols, dtype=np.complex128)
    n = len(y)
    if n < 4*periods:
        return None
    F = np.fft.fft(y - y.mean(), 2*n)
    ac = np.abs(np.fft.ifft(np.abs(F)**2)[:n//2])
    ac = ac/np.arange(n, n - len(ac), -1)/(np.mean(np.abs(y - y.mean())**2) + 1e-30) # per overlapping pair
    # Every multiple too: neighbours alike (symbols read at too high a rate, a narrow filter) agree at one lag only
    for P in np.nonzero(ac[1:] > agree)[0] + 1:
        if (periods - 1)*P >= len(ac):
            break
        if all(ac[k*P] > agree for k in range(2, periods)):
            return int(P)
    return None
