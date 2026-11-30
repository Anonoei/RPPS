"""Vestigial sideband (VSB): real symbols on one sideband and a vestige of the other, with a pilot at the carrier

    samples = symbols + rp.wave.VSB(2, rolloff=0.1152, pilot=1.25)          # transmit: 8VSB's modulator
    matched = (samples + rp.sync.ToneLock(-0.25, unit="baud", search=0.003)     # receive: the pilot locks the carrier
               + rp.wave.VSBMatched(rolloff=0.1152))                          # and the matched filter
    levels = matched + rp.sync.time.WordTiming(word, period) + rp.sync.equalize.FrameLS(layout, levels)

**The signal.** Symbols a[n] at rate R take a band of R/2: from the carrier (the suppressed carrier the pilot stands at)
up to R/2 above it, with root raised cosine edges `rolloff*R/4` wide on either side of both ends. So the channel is the
shifted root raised cosine

    s(t) = sum (a[n] + pilot) (-j)^n g(t - n T),    g: root raised cosine for a symbol period of 2 T

with its centre at 0 Hz and the carrier at -R/4. A constant added to the symbols (the pilot) is a line at the carrier.
Mixed so the carrier is at 0 Hz, x = s exp(j pi t / (2 T)), and filtered with g(t) exp(j pi t / (2 T)), the pair is a
raised cosine turned a quarter turn a symbol: its real part at the symbol instants is a[n] + pilot, free of
intersymbol interference, and its imaginary part is the neighbours' (the quadrature a vestigial sideband carries). So a
receiver reads the **real part** at one sample a symbol; an equalizer takes the complex samples and gives the real value
(`rp.sync.equalize.FrameLS`), which removes what a channel mixes in from the quadrature.

A residual sideband is the same thing with a wider vestige: `rolloff`.
"""
from types import SimpleNamespace

import numpy as np

from ..base import Stage
from ..signal.filters.convolve import convolve
from ..signal.filters.shaping import rrc_pulse

def _pulse(sps, rolloff, span):
    """g at `sps` samples a symbol, `span` symbols to either side, and t in symbols"""
    n = int(round(span*sps))
    t = np.arange(-n, n + 1)/sps
    return rrc_pulse(t/2, rolloff), t

class VSB(Stage):
    """Real symbols to a vestigial sideband signal, `sps` complex samples a symbol, its channel's centre at 0 Hz and the
    carrier at -R/4 (the module). pilot: added to every symbol (1.25 for 8VSB's levels of +-1 .. +-7); rolloff: the
    edges'; span: the pulse's length in symbols to either side. The output trails the input by `span` symbols; a flush
    gives the tail. Complex input: its real part"""
    def __init__(self, sps=2, rolloff=0.1152, pilot=0.0, span=64):
        if not 0 < rolloff <= 1 or span < 1:
            raise ValueError("VSB: rolloff in (0, 1], span 1 or more")
        self.sps, self.rolloff, self.pilot, self.span = sps, float(rolloff), float(pilot), int(span)

    def __str__(self):
        return f"VSB({self.sps}, {self.rolloff:g})"

    def new_state(self, meta):
        if self.sps < 2 or int(self.sps) != self.sps:
            raise ValueError(f"VSB: transmitting takes a whole number of samples a symbol, 2 or more, not {self.sps:g} "
                             "(resample what it gives)")
        g, _ = _pulse(int(self.sps), self.rolloff, self.span)
        taps = (g/np.sqrt(np.sum(g*g))).astype(np.float32)
        return SimpleNamespace(taps=taps, hist=np.zeros(len(taps) - 1, np.complex64), n=0)

    def step(self, x, st, meta):
        a = np.real(np.asarray(x)).astype(np.float32) + np.float32(self.pilot)
        turn = np.array([1, -1j, -1, 1j], np.complex64)[(st.n + np.arange(len(a))) % 4]
        st.n += len(a)
        sps = int(self.sps)
        up = np.zeros(len(a)*sps, np.complex64)
        up[::sps] = a*turn
        if meta.flush:
            up = np.concatenate((up, np.zeros(len(st.taps) - 1, np.complex64)))
        buf = np.concatenate((st.hist, up))
        y = convolve(buf, st.taps, "valid") if len(up) else up
        st.hist = buf[len(buf) - (len(st.taps) - 1):]
        meta.op.Fs = meta.state.Fs*sps
        meta.op.sps = sps
        return y.astype(np.complex64)

class VSBMatched(Stage):
    """The matched filter of a vestigial sideband signal whose carrier is at 0 Hz (rp.sync.ToneLock on the pilot):
    complex samples in and out at the same rate, `meta.sps` a symbol (any value, 1.2 or more). Their real part at the
    symbol instants is the symbol plus the pilot's level; see the module. rolloff, span: as `VSB`'s. The group delay,
    `span` symbols, goes on `meta.delay`"""
    def __init__(self, rolloff=0.1152, span=32):
        if not 0 < rolloff <= 1 or span < 1:
            raise ValueError("VSBMatched: rolloff in (0, 1], span 1 or more")
        self.rolloff, self.span = float(rolloff), int(span)

    def __str__(self):
        return f"VSBMatched({self.rolloff:g})"

    def new_state(self, meta):
        sps = float(meta.sps)
        if sps < 1.2:
            raise ValueError(f"VSBMatched: at least 1.2 samples a symbol, not {sps:g} (set sps, or resample)")
        g, t = _pulse(sps, self.rolloff, self.span)
        # (unit energy: with VSB's at the same rate, the cascade's peak is 1; an equalizer takes up any other gain)
        taps = (g*np.exp(0.5j*np.pi*t)/np.sqrt(np.sum(g*g))).astype(np.complex64)
        return SimpleNamespace(taps=taps, hist=np.zeros(len(taps) - 1, np.complex64), delay=(len(taps) - 1)/2/meta.Fs)

    def step(self, x, st, meta):
        buf = np.concatenate((st.hist, np.asarray(x, np.complex64)))
        y = convolve(buf, st.taps, "valid") if len(x) else st.hist[:0]
        st.hist = buf[len(buf) - (len(st.taps) - 1):]
        meta.delay += st.delay
        return y.astype(np.complex64)
