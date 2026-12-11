r"""Where a spreading code's symbols start, among chips: found block by block, so that despreading is aligned

    chips = timed + rp.sync.SpreadSync("barker11")           # then * / rp.symbol.Spread or Keying

A direct-sequence receiver that despreads from wherever its stream happens to start correlates across two symbols: for
Barker-11 at all ten other offsets the correlation is a sidelobe, an eleventh of the peak (21 dB down), which still
decodes without noise. Over each window of `window` symbols the energy despread at every offset $o$ of a code period
$N$ is summed, $E_o = \sum_m \max_i |\langle x[mN + o \ldots], w_i \rangle|^2$ (the strongest waveform of a set), and the
window's chips are passed from its best offset on: `window*N` of them, so a symbol of the output starts every $N$.

The offset is taken afresh only where it stands out ($E_o$ at least `settings.spread.GATE` times the median over the
offsets) and beats the one in use (once there is one) by `settings.spread.HOLD`; elsewhere (noise between packets, a payload switched to
another code set) the one in use is kept. Windows sit at positions counted from the stream's start, so the output does
not depend on how the stream is cut. A packet that arrives at another offset is picked up at its window; chips are then
repeated or left out there. Timing and the carrier come first (this takes one sample a chip). First class (rpps.sync).

`pair`: the set's chips go even on I, odd on Q (O-QPSK, as `rpps.symbol.Keying`'s `pair`): the input is complex chips at
half the chip rate, and offsets and symbols are counted in those.

Estimates in stream.est[name]: offset (chips), metric (E_o over the median, the last window's), windows, moves.
"""
from types import SimpleNamespace

import numpy as np

from .. import _accel
from ..base.rpps import Stage
from . import settings


def despread_power(x, waveforms):
    """The despread power at every alignment: the largest |sum_k x[n + k] conj(w[k])|^2 over the waveforms (count, N),
    at each of the len(x) - N + 1 places one fits, x one sample a chip. float32"""
    W = np.conj(np.atleast_2d(waveforms)).astype(np.complex64)
    N = W.shape[1]
    x = np.ascontiguousarray(x, np.complex64)
    lags = len(x) - N + 1
    if lags <= 0:
        return np.zeros(0, np.float32)
    if _accel.native is not None:
        return _accel.native.spread_power(x, W)
    parts = (x,)
    if not np.any(W.imag): # Real waveforms: each rail on its own, half the multiplications
        parts, W = (x.real, x.imag), W.real
    E = np.empty(lags, np.float32)
    for a in range(0, lags, settings.spread.LAGS):
        n = min(settings.spread.LAGS, lags - a)
        power = 0.0
        for part in parts:
            chips = np.empty((N, n), part.dtype) # (chip j of every lag in row j: contiguous for the product and the max)
            for j in range(N):
                chips[j] = part[a + j:a + j + n]
            r = W @ chips
            power = power + (r*r if r.dtype == np.float32 else r.real*r.real + r.imag*r.imag)
        E[a:a + n] = power.max(axis=0)
    return E

class SpreadSync(Stage):
    """Align chips to a spreading code's symbols (see the module)

    code: a chip sequence or waveform set, or its name (rp.sequence.load); window: symbols an estimate takes;
    pair: the chips go on two rails, even on I and odd on Q; hold: once that many windows running agree on an offset,
    it stays for the rest of the stream (None: followed for ever). For a burst a stream of its own whose later part is
    spread otherwise (802.11b's CCK payload after a Barker header): the chips, timed, do not move, and a payload
    without the code would move the offset"""
    def __init__(self, code, window=None, name="spread_sync", pair=False, hold=None):
        if isinstance(code, str):
            from ..sequence import load
            code = load(code)
        self.code, self.name = code, name
        w = np.atleast_2d(code.waveforms)
        if pair:
            if np.iscomplexobj(w) or w.shape[1] % 2:
                raise ValueError("SpreadSync: pair needs real waveforms of an even number of chips")
            w = w[:, 0::2] + 1j*w[:, 1::2]
        self.waveforms, self.length = np.asarray(w, np.complex64), w.shape[1] # As they are in the input
        self.window = int(settings.spread.WINDOW if window is None else window)
        if self.window < 1:
            raise ValueError("SpreadSync: a window of one symbol or more")
        self.hold = None if hold is None else int(hold)
        if self.hold is not None and self.hold < 1:
            raise ValueError("SpreadSync: hold is 1 window or more")
        self.gate = self._gate()

    def _gate(self):
        """The gate: settings.spread.GATE, or less for a code that cannot show that much over its own median offset"""
        rng = np.random.default_rng(0)
        symbols = 126
        pick = rng.integers(0, len(self.waveforms), symbols + 2)
        x = np.concatenate([self.waveforms[i] for i in pick])
        E = self._energies(x, 1, symbols)[0]
        ratio = float(E.max()/max(np.median(E), 1e-30))
        return settings.spread.GATE if ratio >= settings.spread.GATE else 1.0 + settings.spread.SELF*(ratio - 1.0)

    def __str__(self):
        return f"SpreadSync({self.code.name})"

    def new_state(self, meta):
        # buf: the chips from N before the next window (zeros before the stream)
        return SimpleNamespace(buf=np.zeros(self.length, np.complex64), offset=0, found=False, windows=0, moves=0, metric=0.0,
                               agreed=0) # (windows running on the offset in use)

    def _energies(self, x, windows, symbols):
        """(windows, N): the energy despread at every offset, over each of `windows` runs of `symbols` symbols from x on"""
        N = self.length
        E = despread_power(x[:windows*symbols*N + N - 1], self.waveforms)
        return E.reshape(windows, symbols, N).sum(axis=1, dtype=np.float64)

    def _take(self, st, E, median):
        """Take the offset a window's energies point to"""
        if self.hold is not None and st.agreed >= self.hold:
            return
        best = int(np.argmax(E))
        st.metric = float(E[best]/max(median, 1e-30))
        if st.metric >= self.gate and (not st.found or best == st.offset or E[best] >= settings.spread.HOLD*E[st.offset]):
            st.agreed = st.agreed + 1 if st.found and best == st.offset else 1
            st.moves += st.found and best != st.offset
            st.offset, st.found = best, True
        else:
            st.agreed = 0

    def _moved(self, st, count):
        """`count` chips of the window at buf[N], moved by the offset the short way round (zeros past the end)"""
        N = self.length
        shift = st.offset - N if st.offset > N//2 else st.offset
        y = st.buf[N + shift:N + shift + count]
        if len(y) == count:
            return y
        return np.concatenate((y, np.zeros(count - len(y), np.complex64)))

    def step(self, x, st, meta):
        N = self.length
        L = self.window*N
        st.buf = np.concatenate((st.buf, np.asarray(x, np.complex64)))
        out = []
        whole = max(0, (len(st.buf) - 2*N + 1)//L) # Windows whose every offset is here, taken together
        if whole:
            E = self._energies(st.buf[N:], whole, self.window)
            for e, median in zip(E, np.median(E, axis=1)):
                self._take(st, e, median)
                out.append(self._moved(st, L))
                st.windows += 1
                st.buf = st.buf[L:]
        if meta.flush:
            while len(st.buf) > N:
                symbols = min(self.window, (len(st.buf) - 2*N + 1)//N) # Whole symbols at every offset
                if symbols >= 1:
                    E = self._energies(st.buf[N:], 1, symbols)[0]
                    self._take(st, E, np.median(E))
                n = min(L, len(st.buf) - N)
                out.append(self._moved(st, n))
                st.windows += 1
                st.buf = st.buf[n:]
        meta.stream.est[self.name] = dict(offset=st.offset, metric=st.metric, windows=st.windows, moves=st.moves,
                                          latency=0.0 if not meta.Fs else (L + N - 1)/meta.Fs)
        return np.concatenate(out) if out else np.zeros(0, np.complex64)
