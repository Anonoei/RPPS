"""Tones taken out of samples: a jammer, a carrier leaking through, a spur (rpps.sync.CancelTones)

Each tone is estimated and subtracted, as rpps.analysis.modulation.cancel does with a whole signal: only what a steady
sinusoid explains goes, about Fs/win of the band around it, where a notch or a stop band takes the signal's with it."""
from types import SimpleNamespace

import numpy as np

from .. import _strings
from .._sentinel import SENTINEL
from ..base import Stage
from ..math.spectral import lines
from . import settings

_s = _strings.of(__name__)

class CancelTones(Stage):
    """Estimate the strongest tones of each window of `win` samples and subtract them

        clean = x + rp.sync.CancelTones()                    # up to settings.cancel.COUNT tones, wherever they are
        clean = x + rp.sync.CancelTones(count=1, band=(-5e3, 5e3))

    Block estimation, windows at absolute positions (the output does not depend on how the stream is cut): in each, the
    lines standing `strength` times over the spectrum around them (rpps.math.spectral.lines: the signal's own spectrum
    counts as the floor), their frequencies refined from the phase's slope across the window, then amplitude and phase of
    them together by least squares. A window with no such line goes out as it came. A tone may drift: by less than about
    Fs/(2 win) within a window to be taken off well.

    count: tones a window at most; strength: a line's power over the floor around it, at least; band: (low, high) [Hz] to
    look in (default: all). stream.est[name]: {"freq": [Hz], "level": [amplitude]} of the last window's.
    A narrow signal of its own is a tone to this: use it where what is wanted is wider than the tones."""
    def __init__(self, count=SENTINEL, win=SENTINEL, strength=SENTINEL, band=None, name="tones"):
        S = settings.cancel
        self.count = S.COUNT if count is SENTINEL else int(count)
        self.win = S.WIN if win is SENTINEL else int(win)
        self.strength = S.STRENGTH if strength is SENTINEL else float(strength)
        self.band, self.name = None if band is None else (float(band[0]), float(band[1])), name
        if self.count < 1 or self.win < 64:
            raise ValueError(_s.canceltones_count_is_1_or_more())

    def __str__(self):
        return f"CancelTones({self.count} of each {self.win})"

    def new_state(self, meta):
        return SimpleNamespace(held=None)

    def step(self, x, st, meta):
        x = np.asarray(x)
        if st.held is not None and len(st.held):
            x = np.concatenate((st.held, x))
        n = len(x) if meta.flush else len(x)//self.win*self.win
        st.held = x[n:].copy()
        out = np.empty(n, np.complex64 if x.dtype.kind == "c" else np.float32)
        for a in range(0, n, self.win):
            out[a:a + self.win] = self._window(x[a:min(a + self.win, n)], meta)
        return out

    def _window(self, x, meta):
        Fs, real = float(meta.Fs), x.dtype.kind != "c"
        low, high = self.band or ((0.0 if real else -Fs/2), Fs/2)
        found = [q for q in lines(x, Fs, low, high, pfa=settings.cancel.PFA, top=self.count)
                 if q.significant and q.strength >= self.strength]
        est = {"freq": [], "level": []}
        meta.stream.est[self.name] = est
        if not found:
            return x
        t = (np.arange(len(x)) - len(x)/2)/Fs
        h = len(x)//2
        columns = []
        for q in found:
            z = x*np.exp(-2j*np.pi*q.freq*t)
            turn = np.angle(np.sum(z[h:2*h])*np.conj(np.sum(z[:h]))) # (the frequency left, from the two halves)
            f = q.freq + turn*Fs/(2*np.pi*h)
            est["freq"].append(float(f))
            tone = np.exp(2j*np.pi*f*t)
            columns += [tone.real, tone.imag] if real else [tone]
        A = np.array(columns).T
        c = np.linalg.lstsq(A.conj().T @ A, A.conj().T @ x, rcond=None)[0]
        est["level"] = [float(np.hypot(*c[2*k:2*k + 2])) if real else float(abs(c[k])) for k in range(len(found))]
        return x - A @ c
