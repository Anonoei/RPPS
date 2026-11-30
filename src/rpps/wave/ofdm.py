from types import SimpleNamespace

import numpy as np

from ..base import Stage
from ..base.control import anchor

class _Symbols(Stage):
    """The time structure of OFDM symbols: n_fft samples and a cyclic prefix of n_cp, the first symbols (of every frame, when
    there are frames) with prefixes of their own, and before each frame's first a gap of samples that are no symbol"""
    def __init__(self, n_fft=64, n_cp=16, cps=(), frame=None, gap=0):
        self.n_fft, self.n_cp = int(n_fft), int(n_cp)
        self.cps = tuple(int(c) for c in cps)
        self.frame = None if frame is None else int(frame)
        held = np.ndim(gap) > 0 # (samples to send there)
        self.fill = np.asarray(gap, np.complex64) if held else None
        self.gap = len(self.fill) if held else int(gap)
        if self.gap < 0 or (self.gap and not self.frame):
            raise ValueError("OFDM: a gap of 0 or more samples before each frame (`frame`)")

    def gap_before(self, l):
        """Samples between symbol l and the one before it"""
        return self.gap if self.gap and l % self.frame == 0 else 0

    def cp_of(self, l):
        j = l % self.frame if self.frame else l
        return self.cps[j] if j < len(self.cps) else self.n_cp

    def _regular(self, l):
        """Symbols from l on with the plain prefix (a number, or None: all of them)"""
        if not self.cps and not self.gap:
            return None
        if self.frame:
            j = l % self.frame
            return 0 if j < len(self.cps) or (self.gap and j == 0) else self.frame - j
        return 0 if l < len(self.cps) else None


class OFDMTx(_Symbols):
    """IFFT and cyclic prefix: n_fft carrier values per OFDM symbol in (see `rp.symbol.Carriers`), n_fft + n_cp samples out.
    A partial OFDM symbol waits in the stage for the rest

    cps: prefix lengths of the first symbols (of every frame, with `frame` symbols a frame), where they differ: a longer
    prefix, one longer than the symbol (its cyclic extension: a short training field), none. A resource map's `timing()`
    gives all four (`rp.wave.OFDMTx(**carriers.map.timing())`). Symbol 0 is the stream's first

    gap: samples that are no OFDM symbol before each frame's first (a preamble of another structure): a number of zeros, or
    the samples themselves; `OFDMRx` passes over them (a map's timing() gives it)"""

    def new_state(self, meta):
        return SimpleNamespace(held=None, l=0)

    def step(self, samples, st, meta):
        x = np.asarray(samples) if st.held is None else np.concatenate((st.held, samples))
        N = self.n_fft
        n = len(x)//N
        st.held = x[n*N:]
        time = np.fft.ifft(x[:n*N].reshape(n, N), axis=1)*np.sqrt(N)
        out, i = [], 0
        while i < n:
            run = self._regular(st.l)
            if run == 0: # A symbol with its own prefix, or behind a gap
                if self.gap_before(st.l):
                    out.append(np.zeros(self.gap, np.complex64) if self.fill is None else self.fill)
                cp = self.cp_of(st.l)
                out.append(time[i][(np.arange(N + cp) - cp) % N])
                k = 1
            else:
                k = n - i if run is None else min(run, n - i)
                t = time[i:i + k]
                out.append(np.concatenate((t[:, N - self.n_cp:], t), axis=1).reshape(-1))
            i += k
            st.l += k
        y = np.concatenate(out) if out else np.zeros(0, np.complex64)
        ratio = (N + self.n_cp)/N
        meta.op.Fs = meta.Fs*ratio
        meta.op.sps = ratio # samples per carrier value: more than one, so this is samples
        return y.astype(np.complex64)


class OFDMRx(_Symbols):
    """Cyclic prefix off, then the FFT: samples starting on an OFDM symbol's prefix in, n_fft carrier values per OFDM symbol
    out (one value per carrier: symbols). Finding where the OFDM symbols start is sync's job

    cps, frame: as `OFDMTx`'s. back: the FFT window starts this many samples early, inside the prefix, so a timing a few
    samples late takes nothing of the next symbol; the phase that gives each carrier is taken off. A block of several
    channels (n, C) (receive antennas, one timing) is transformed channel by channel: (m, C) out"""
    def __init__(self, n_fft=64, n_cp=16, cps=(), frame=None, back=0, gap=0):
        super().__init__(n_fft, n_cp, cps, frame, gap)
        self.back = int(back)
        if not 0 <= self.back <= self.n_cp:
            raise ValueError(f"OFDMRx: back is within the prefix, 0..{self.n_cp}")
        k = np.fft.fftfreq(self.n_fft)*self.n_fft
        self._turn = None if not self.back else np.exp(2j*np.pi*k*self.back/self.n_fft)

    def new_state(self, meta):
        return SimpleNamespace(held=None, l=0)

    def step(self, samples, st, meta):
        N, b = self.n_fft, self.back
        samples = np.asarray(samples)
        ch = samples.shape[1:] # () or (channels,)
        if st.held is None: # `b` samples before the first symbol: zeros
            st.held = np.zeros((b, *ch), samples.dtype)
        base = meta.pos - len(st.held) # x[0]'s position in the stage's input
        x = np.concatenate((st.held, samples))
        out, at, made = [], b, 0 # at: the next symbol's first sample in x
        while True:
            run = self._regular(st.l)
            cp = self.cp_of(st.l)
            L = N + cp
            skip = self.gap_before(st.l)
            if skip: # (passed over once its symbol is whole, with it)
                if len(x) - at < skip + L:
                    break
                at += skip
            fit = (len(x) - at)//L
            k = min(fit, 1 if run == 0 else fit if run is None else run)
            if k < 1:
                break
            blocks = x[at - b + cp:at - b + cp + (k - 1)*L + N]
            blocks = np.lib.stride_tricks.sliding_window_view(blocks, N, axis=0)[::L] # (k, [C,] N)
            y = np.fft.fft(blocks, axis=-1)/np.sqrt(N)
            y = y if self._turn is None else y*self._turn
            out.append((np.moveaxis(y, -1, 1) if ch else y).reshape((-1, *ch)))
            anchor(meta, self, base + at, made, N/L) # where these symbols are, whatever prefixes came before
            made += k*N
            at += k*L
            st.l += k
        st.held = x[at - b:]
        meta.op.Fs = meta.Fs*N/(N + self.n_cp)
        meta.op.sps = 1
        y = np.concatenate(out) if out else np.zeros((0, *ch), np.complex64)
        return y.astype(np.complex64)
