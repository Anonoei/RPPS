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

`lock` (waveform indices, a frame's preamble and start delimiter as the code's symbols): the offset is taken at every frame, where
that word is read. For frames that come one after another each at an offset of its own (802.15.4: a window of 64 symbols
holds several, and a code whose waveforms are shifts of each other reads nearly as well two chips off), the word read at an
offset and nowhere else tells it: at every offset the symbol read at each place is the waveform it despreads strongest to, and
a frame starts where all but one of the word's symbols match, with the word's power standing out over the median offset's
(`settings.spread.STAND`). From the frame on its offset is used, until the next one; before any it is 0. The chips of
an offset are taken forward from it (a frame ending the stream keeps its tail), those a move passes over left out, in the
quiet or the preamble before the delimiter. The word also gives the frame's carrier: its symbols' correlations are the
phase and, from one symbol to the next, the frequency (rad a chip), and the frame's chips are turned back by them.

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

def despread_index(x, waveforms):
    """(power, index): at every alignment, the largest |sum_k x[n + k] conj(w[k])|^2 over the waveforms (count, N) and which
    one it was, as `despread_power` but with the waveform (float32, int16)"""
    W = np.conj(np.atleast_2d(waveforms)).astype(np.complex64)
    N = W.shape[1]
    x = np.ascontiguousarray(x, np.complex64)
    lags = len(x) - N + 1
    if lags <= 0:
        return np.zeros(0, np.float32), np.zeros(0, np.int16)
    power, index = np.empty(lags, np.float32), np.empty(lags, np.int16)
    for a in range(0, lags, settings.spread.LAGS):
        n = min(settings.spread.LAGS, lags - a)
        chips = np.empty((N, n), np.complex64)
        for j in range(N):
            chips[j] = x[a + j:a + j + n]
        r = W @ chips
        p = r.real*r.real + r.imag*r.imag
        index[a:a + n] = np.argmax(p, axis=0)
        power[a:a + n] = p.max(axis=0)
    return power, index

class SpreadSync(Stage):
    """Align chips to a spreading code's symbols (see the module)

    code: a chip sequence or waveform set, or its name (rp.sequence.load); window: symbols an estimate takes; lock: a frame's
    first symbols (waveform indices), read at every offset: its frames' offsets are followed one by one;
    pair: the chips go on two rails, even on I and odd on Q; hold: once that many windows running agree on an offset,
    it stays for the rest of the stream (None: followed for ever). For a burst a stream of its own whose later part is
    spread otherwise (802.11b's CCK payload after a Barker header): the chips, timed, do not move, and a payload
    without the code would move the offset"""
    def __init__(self, code, window=None, name="spread_sync", pair=False, hold=None, lock=None):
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
        self.lock = None if lock is None else tuple(int(i) for i in lock)
        if self.lock is not None:
            if hold is not None or len(self.lock) < 2 or not all(0 <= i < len(w) for i in self.lock):
                raise ValueError(f"SpreadSync: lock is 2 or more indices of the {len(w)} waveforms, and does not go with hold")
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
        # buf: the chips from N before the next window (zeros before the stream). pos: the chips before buf[N]; turn: the
        # carrier of the frame the stream is in (its start, phase and frequency), for `lock`
        return SimpleNamespace(buf=np.zeros(self.length, np.complex64), offset=0, found=False, windows=0, moves=0, metric=0.0,
                               agreed=0, pos=0, turn=None) # (windows running on the offset in use)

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

    def _frames(self, st, E, idx, use, chips):
        """The offset each of the first `use` symbols is taken at: where a frame's word is read (at least all but one of
        its symbols, the power over the other offsets by the gate), its offset to the next frame's"""
        N, P = self.length, len(self.lock)
        have = len(E)
        word = np.asarray(self.lock)
        match = np.zeros((have - P + 1, N), np.int64)
        power = np.zeros((have - P + 1, N), np.float64)
        for k in range(P):
            match += idx[k:have - P + 1 + k] == word[k]
            power += E[k:have - P + 1 + k]
        stands = power >= settings.spread.STAND*np.maximum(np.median(power, axis=1, keepdims=True), 1e-30)
        got = (match >= P - 1) & stands
        out = np.full(use, st.offset, np.int64)
        turns = []
        j = np.flatnonzero(got[:use].any(axis=1))
        for at in j:
            o = int(np.argmax(np.where(got[at], match[at]*1e30 + power[at], -1.0))) # (the best read, the strongest of them)
            st.moves += st.found and o != st.offset
            out[at:] = st.offset = o
            st.found = True
            # (the carrier: each word symbol's correlation is the frame's phase turned by the frequency, a symbol on)
            start = at*N + o
            r = np.array([chips[start + k*N:start + (k + 1)*N] @ np.conj(self.waveforms[word[k]]) for k in range(P)])
            freq = float(np.angle(np.sum(r[1:]*np.conj(r[:-1]))))/N # rad a chip
            phase = float(np.angle(np.sum(r*np.exp(-1j*freq*N*np.arange(P)))))
            turns.append((start, phase, freq))
        return out, turns

    def _angles(self, st, size, turns):
        """The angle each of `size` chips from buf[N] is turned by (what the frame's word read of the carrier), the frames
        found in them (start, phase, frequency) taking over from where they start"""
        ang = np.zeros(size)
        segs = ([] if st.turn is None else [(st.turn[0] - st.pos, st.turn[1], st.turn[2])]) + list(turns)
        for c0, phase, freq in segs:
            a = max(c0, 0)
            ang[a:] = phase + freq*(np.arange(a, size) - c0)
        if segs:
            c0, phase, freq = segs[-1]
            st.turn = (st.pos + c0, phase, freq)
        return ang

    def _step_lock(self, x, st, meta):
        """`step` with `lock`: a frame is looked for in the symbols as far as its word reaches, the offset it is read at
        taken from there"""
        N, P = self.length, len(self.lock)
        st.buf = np.concatenate((st.buf, np.asarray(x, np.complex64)))
        out = []
        while True:
            have = (len(st.buf) - 2*N + 1)//N # the symbols whose chips, and the next one's, are all here
            use = have if meta.flush else have - P
            if use < 1 or (not meta.flush and use < self.window):
                break
            use = use if meta.flush else min(use, 8*self.window)
            power, idx = despread_index(st.buf[N:N + have*N + N - 1], self.waveforms)
            E, idx = power[:have*N].reshape(have, N), idx[:have*N].reshape(have, N)
            turns = []
            if have >= P:
                off, turns = self._frames(st, E, idx, min(use, have - P + 1), st.buf[N:])
                if len(off) < use:
                    off = np.concatenate((off, np.full(use - len(off), st.offset, np.int64)))
            else:
                off = np.full(use, st.offset, np.int64)
            at = N + np.arange(use)[:, None]*N + off[:, None] + np.arange(N)[None, :] # (forward: a frame ending the stream keeps its tail)
            ext = np.concatenate((st.buf, np.zeros(N, np.complex64)))
            ext[N:len(st.buf)] *= np.exp(-1j*self._angles(st, len(st.buf) - N, turns)).astype(np.complex64)
            out.append(ext[np.minimum(at, len(ext) - 1)].ravel())
            st.windows += 1
            st.buf = st.buf[use*N:]
            st.pos += use*N
            if not meta.flush or len(st.buf) <= N:
                if not meta.flush:
                    continue
                break
        if meta.flush and len(st.buf) > N:
            n = len(st.buf) - N
            ext = np.concatenate((st.buf, np.zeros(2*N + n, np.complex64)))
            ext[N:len(st.buf)] *= np.exp(-1j*self._angles(st, len(st.buf) - N, [])).astype(np.complex64)
            out.append(ext[N + st.offset:N + st.offset + n])
            st.buf = st.buf[n:]
        meta.stream.est[self.name] = dict(offset=st.offset, metric=st.metric, windows=st.windows, moves=st.moves,
                                          latency=0.0 if not meta.Fs else ((P + 1)*N + 2*N - 1)/meta.Fs)
        return np.concatenate(out) if out else np.zeros(0, np.complex64)

    def step(self, x, st, meta):
        if self.lock is not None:
            return self._step_lock(x, st, meta)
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
