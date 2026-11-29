from types import SimpleNamespace

import numpy as np

from ..base import Stage
from ..base.rpps import FRAME
from ..base.control import anchor

class PilotEqualizer(Stage):
    """Equalize OFDM carriers from their pilots: n_fft carrier values per OFDM symbol in, the same with the channel removed

    The channel seen on the pilots of each OFDM symbol is fitted with a short impulse response (least squares, `taps`
    long), and every carrier is divided by that response's frequency response. A multipath channel shorter than the prefix
    and a constant phase offset come off. Block estimation, one OFDM symbol at a time.

    Which OFDM symbol a block starts on (the pilots' sign alternates) comes from its absolute stream position, so any
    block cut gives the same output.

    carriers: the `rp.symbol.Carriers` layout. taps: channel length (default 3/4 of the pilots, at most `max_taps`)
    """
    def __init__(self, carriers, taps=None, max_taps=16):
        self.carriers = carriers
        k = np.asarray(carriers.pilots)
        self.order = np.argsort(k)
        self.pk = k[self.order]
        self.pb = carriers.bins(self.pk)
        n = carriers.n_fft
        L = taps or max(1, min(max_taps, (3*len(self.pk))//4))
        lags = np.arange(L)
        fit = np.linalg.pinv(np.exp(-2j*np.pi*np.outer(self.pk, lags)/n)) # pilot response -> impulse response
        all_k = np.arange(n)
        self.response = np.exp(-2j*np.pi*np.outer(all_k, lags)/n) @ fit # pilot response -> response on every bin

    def new_state(self, meta):
        return SimpleNamespace(held=None, held_pos=None)

    def step(self, samples, st, meta):
        n = self.carriers.n_fft
        if st.held is None:
            st.held, st.held_pos = np.asarray(samples)[:0], meta.pos
        x = np.concatenate((st.held, samples))
        m = len(x)//n
        first = st.held_pos//n # The OFDM symbol number of the first whole one: from the stream position
        st.held, st.held_pos = x[m*n:], st.held_pos + m*n
        if not m:
            return x[:0].astype(np.complex64)
        grid = x[:m*n].reshape(m, n)
        known = self.carriers.pilot_values(first + np.arange(m))[:, self.order]
        h_p = grid[:, self.pb]/known
        h = (self.response @ h_p.T).T
        return (grid/np.where(np.abs(h) < 1e-9, 1e-9, h)).reshape(-1).astype(np.complex64)

class PilotPhase(Stage):
    """Carrier phase over each frame from its known symbols: a line through the phases they measure, taken off the frame

        payload = symbols + rp.sync.PilotPhase("dvbs2/pilots", data=360*90)

    Block estimation per frame, data-aided: the phase of each of the layout's blocks of known symbols
    (rpps.symbol.layout: the mean of the symbols times the conjugate values) at its centre, unwrapped in order, and a
    least-squares line through them (and through `lead`: a position before the payload where the phase is known to be 0,
    the frame's preamble once a frame sync took its phase off). A frame is held until it is whole. `left`: a frequency
    (cycles a symbol) known to be on the frame still, taken off from `lead` first
    (a control: FrameSync's `cfo_left`, the part of a tracked frequency its preambles, far apart, could not place),
    so the blocks' phases are unwrapped about it. Without pilots, or before a profile says how many data symbols a frame
    has (`data`, unless the layout does), the symbols pass unchanged (`left` too: with nothing to check it by, it is not
    taken off). Frames start where a profile applies a change (rpps.profile.control), or at the start of the stream;
    repeat: they follow one another, the layout's in turn.
    Estimates in stream.est[name]: the last frame's phase line (phase at the start, per symbol).
    """
    CONTROLS = {"frame": "live", "data": "live", "pilots": "live", "left": "live", "number": "live"}
    SCOPE = FRAME

    def __init__(self, layout, data=None, pilots=True, lead=None, name="pilots", left=0.0, repeat=False):
        from ..symbol.layout import load_layout
        self.layout = load_layout(layout)
        self.data = self.layout.data if data is None else int(data)
        self.pilots, self.lead, self.name = bool(pilots), lead, name
        self.left, self.repeat = float(left), bool(repeat)
        self.number = None
        self._start = True

    def __str__(self):
        return f"PilotPhase({self.name})"

    def control(self, frame=None, data=None, pilots=None, left=None, number=None):
        if data is not None:
            self.data = int(data)
        if pilots is not None:
            self.pilots = bool(pilots)
        if left is not None:
            self.left = float(left)
        if number is not None:
            self.number = int(number)
        self._start = True

    def pos_rate(self, decode):
        return 1.0

    def kernel(self, params, how):
        """The batch carrier fit, for the frame `params` set (without one, or without pilots, the symbols pass). Not for
        frames that repeat or differ in turn"""
        from .kernels import PilotLine
        if self.repeat or (self.layout.cycle > 1 and self.pilots):
            return None
        if params:
            self.control(**params)
        if self.data is None or not self.pilots:
            return PilotLine((), 0, self.lead, self.name) # the symbols pass
        f = self.layout.frame(0, self.data)
        return PilotLine(f.blocks, f.total, self.lead, self.name, self.left)

    def new_state(self, meta):
        return SimpleNamespace(held=np.zeros(0, np.complex128), i=0, k=-1)

    def _fit(self, y, blocks):
        w = 2*np.pi*self.left
        if w and blocks:
            y = y*np.exp(-1j*w*(np.arange(len(y)) - (self.lead or 0.0)))
        pos = [s + len(v)/2 for s, v in blocks]
        ph = [float(np.angle(np.mean(y[s:s + len(v)]*np.conj(v)))) for s, v in blocks]
        if self.lead is not None:
            pos, ph = [float(self.lead)] + pos, [0.0] + ph
        if not ph:
            return y, (0.0, 0.0)
        ph = np.unwrap(ph)
        line = np.polyfit(pos, ph, 1) if len(ph) > 1 else np.array([0.0, ph[0]])
        if w and blocks: # (reported as one line from the frame's start: `left` and the fit)
            y = y*np.exp(-1j*np.polyval(line, np.arange(len(y))))
            return y, (float(line[1] - w*(self.lead or 0.0)), float(line[0] + w))
        return y*np.exp(-1j*np.polyval(line, np.arange(len(y)))), (float(line[1]), float(line[0]))

    def step(self, x, st, meta):
        out = []
        if self._start:
            self._start = False
            if len(st.held): # A frame cut short: out as it came
                out.append(st.held)
            anchor(meta, self, meta.pos, len(st.held))
            st.held, st.i = np.zeros(0, np.complex128), 0
            st.k = st.k + 1 if self.number is None else self.number
            self.number = None
        x = np.asarray(x, dtype=np.complex128)
        if self.data is None or not self.pilots:
            out.append(x)
        else:
            while True:
                f = self.layout.frame(st.k, self.data)
                need = f.total - st.i
                if need > 0:
                    st.held = np.concatenate((st.held, x[:need]))
                    st.i += min(len(x), need)
                    if st.i >= f.total:
                        y, line = self._fit(st.held, f.blocks)
                        out.append(y)
                        st.held = np.zeros(0, np.complex128)
                        meta.stream.est[self.name] = {"phase": line[0], "rate": line[1]}
                    elif meta.flush:
                        out.append(st.held)
                        st.held = np.zeros(0, np.complex128)
                x = x[max(need, 0):]
                if not self.repeat or st.i < f.total:
                    break
                st.i, st.k = 0, st.k + 1
                if not len(x):
                    break
            if len(x): # Past the frame: out unchanged (the pilot remover drops it)
                out.append(x)
                st.i += len(x)
        return np.concatenate(out).astype(np.complex64) if out else np.zeros(0, np.complex64)
