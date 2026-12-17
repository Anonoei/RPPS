from types import SimpleNamespace

import numpy as np


from ..base import Stage
from ..base.control import anchor
from ..math.fft import fft, ifft

class _Symbols(Stage):
    """The time structure of OFDM symbols: n_fft samples and a cyclic prefix of n_cp, the first symbols (of every frame, when
    there are frames) with prefixes of their own, and before each frame's first a gap of samples that are no symbol"""
    def __init__(self, n_fft=64, n_cp=16, cps=(), frame=None, gap=0, covers=()):
        self.n_fft, self.n_cp = int(n_fft), int(n_cp)
        self.cps = tuple(int(c) for c in cps)
        self.covers = tuple(None if c is None else (int(c[0]), np.asarray(c[1], np.float32)) for c in covers)
        if len(self.covers) > len(self.cps):
            raise ValueError("OFDM: covers go with the first symbols' own prefixes (cps)")
        for j, c in enumerate(self.covers):
            if c is not None and c[0]*len(c[1]) != self.n_fft + self.cps[j]:
                raise ValueError(f"OFDM: symbol {j}'s cover is {c[0]*len(c[1])} samples, the symbol {self.n_fft + self.cps[j]}")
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

    def cover_of(self, l):
        """A sign on each sample of symbol l (prefix included), or None"""
        j = l % self.frame if self.frame else l
        c = self.covers[j] if j < len(self.covers) else None
        return None if c is None else np.repeat(c[1], c[0])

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
    A partial OFDM symbol waits in the stage for the rest. A block of several channels (n, C) (transmit antennas, one
    timing) is transformed channel by channel: (m, C) out

    cps: prefix lengths of the first symbols (of every frame, with `frame` symbols a frame), where they differ: a longer
    prefix, one longer than the symbol (its cyclic extension: a short training field), none. A resource map's `timing()`
    gives all four (`rp.wave.OFDMTx(**carriers.map.timing())`). Symbol 0 is the stream's first

    covers: a sign on each `block` samples of the first symbols (as `cps`; None: none), (block, signs) each: a training
    field of repeated blocks sent with a sign cover (DECT-2020's STF); `OFDMRx` takes it off before the FFT

    gap: samples that are no OFDM symbol before each frame's first (a preamble of another structure): a number of zeros, or
    the samples themselves; `OFDMRx` passes over them (a map's timing() gives it)

    shift: subcarriers the whole signal is up from the map's grid, each symbol's phase zero where its useful part starts
    (NB-IoT: 0.5). `OFDMRx` takes the same off with its `carrier`"""

    def __init__(self, n_fft=64, n_cp=16, cps=(), frame=None, gap=0, covers=(), shift=0.0):
        super().__init__(n_fft, n_cp, cps, frame, gap, covers)
        self.shift = float(shift)

    def _up(self, cp):
        """The shift's phase over a symbol with a prefix of cp samples"""
        return np.exp(2j*np.pi*self.shift*(np.arange(self.n_fft + cp) - cp)/self.n_fft).astype(np.complex64)

    def new_state(self, meta):
        return SimpleNamespace(held=None, l=0)

    def step(self, samples, st, meta):
        x = np.asarray(samples) if st.held is None else np.concatenate((st.held, samples))
        N = self.n_fft
        n = len(x)//N
        st.held = x[n*N:]
        ch = x.shape[1:] # () or (channels,)
        each = x[:n*N].reshape(n, N) if not ch else np.moveaxis(x[:n*N].reshape(n, N, ch[0]), 2, 1)
        time = ifft(each)*np.sqrt(N)
        wide = (lambda v: v) if not ch else (lambda v: np.moveaxis(v, -1, -2)) # (the samples' axis before the channels')
        out, i = [], 0
        while i < n:
            run = self._regular(st.l)
            if run == 0: # A symbol with its own prefix, or behind a gap
                if self.gap_before(st.l):
                    gap = np.zeros(self.gap, np.complex64) if self.fill is None else self.fill
                    out.append(gap if not ch else np.repeat(gap[:, None], ch[0], axis=1))
                cp = self.cp_of(st.l)
                x1 = time[i][..., (np.arange(N + cp) - cp) % N]
                if self.shift:
                    x1 = x1*self._up(cp)
                cover = self.cover_of(st.l)
                out.append(wide(x1 if cover is None else x1*cover))
                k = 1
            else:
                k = n - i if run is None else min(run, n - i)
                t = time[i:i + k]
                t = np.concatenate((t[..., N - self.n_cp:], t), axis=-1)
                out.append(wide(t*self._up(self.n_cp) if self.shift else t).reshape(-1, *ch))
            i += k
            st.l += k
        y = np.concatenate(out) if out else np.zeros((0, *ch), np.complex64)
        ratio = (N + self.n_cp)/N
        if self.frame and (self.cps or self.gap): # (a frame's mean, its own prefixes and gap counted)
            ratio = (self.frame*N + sum(self.cp_of(l) for l in range(self.frame)) + self.gap)/(self.frame*N)
        meta.op.Fs = meta.Fs*ratio
        meta.op.sps = ratio # samples per carrier value: more than one, so this is samples
        return y.astype(np.complex64)


class OFDMRx(_Symbols):
    """Cyclic prefix off, then the FFT: samples starting on an OFDM symbol's prefix in, n_fft carrier values per OFDM symbol
    out (one value per carrier: symbols). Finding where the OFDM symbols start is sync's job

    cps, frame, covers: as `OFDMTx`'s. back: the FFT window starts this many samples early, inside the prefix, so a timing a few
    samples late takes nothing of the next symbol; the phase that gives each carrier is taken off. A block of several
    channels (n, C) (receive antennas, one timing) is transformed channel by channel: (m, C) out

    carrier, carrier_period: a standard that gives each symbol the phase of the carrier at its start, counted from the start of
    each `carrier_period` samples (NR's upconversion, 38.211 5.4: from each subframe's): the symbol's values are turned by
    e^(j 2 pi carrier t), t the useful part's start from there, as seconds of the stream's rate. 0 (default): not (a control
    sets it: whether the cell applies it is found out while receiving)"""
    CONTROLS = {"carrier": "live"}

    def __init__(self, n_fft=64, n_cp=16, cps=(), frame=None, back=0, gap=0, carrier=0.0, carrier_period=None, covers=()):
        super().__init__(n_fft, n_cp, cps, frame, gap, covers)
        self.carrier, self.carrier_period = float(carrier), None if carrier_period is None else int(carrier_period)
        if self.carrier and not self.carrier_period:
            raise ValueError("OFDMRx: a carrier phase needs the carrier_period (samples) it is counted in")
        self.back = int(back)
        if not 0 <= self.back <= self.n_cp:
            raise ValueError(f"OFDMRx: back is within the prefix, 0..{self.n_cp}")
        k = np.fft.fftfreq(self.n_fft)*self.n_fft
        self._turn = None if not self.back else np.exp(2j*np.pi*k*self.back/self.n_fft).astype(np.complex64)

    def new_state(self, meta):
        return SimpleNamespace(held=None, l=0)

    def control(self, carrier=None):
        if carrier is not None:
            self.carrier = float(carrier)
            if self.carrier and not self.carrier_period:
                raise ValueError("OFDMRx: a carrier phase needs the carrier_period (samples) it is counted in")

    BATCH = "rows" # (rpps.profile.batch: `decode_frames`)
    placed_rows = True # (`decode_frames` takes each frame's place in the stream: the carrier phase goes by it)

    def decode_frames(self, data, lengths, numbers=None):
        """Frames of one length joined, each from a frame's first symbol: (their carriers joined, each frame's items)"""
        n = int(lengths[0])
        if np.any(lengths != n):
            raise ValueError("OFDMRx.decode_frames: frames of one length")
        one = self.alone_symbols(n)
        x = np.asarray(data.data).reshape(len(lengths), n)
        y = self.frames(x, one, None if numbers is None else np.asarray(numbers)*n, data.meta.Fs)
        meta = data.meta.fork()
        meta.state, meta.op = data.meta.state.copy(), data.meta.state.copy()
        meta.op.Fs = meta.Fs*self.n_fft/(self.n_fft + self.n_cp)
        meta.op.sps = meta.state.sps = 1
        meta.state.Fs = meta.op.Fs
        out = type(data)(y.reshape(-1), data.CAT, data.DT, dict(data.ctx), meta, data.REP)
        return out, np.full(len(lengths), one*self.n_fft, np.int64)

    def alone_symbols(self, n):
        """The symbols `n` samples from a frame's start hold"""
        if self.frame:
            whole = sum(self.cp_of(l) + self.n_fft for l in range(self.frame))
            return n//whole*self.frame
        return n//(self.n_cp + self.n_fft)

    def frames(self, samples, nsym, first=None, Fs=None):
        """Whole runs of `nsym` symbols, each from the first symbol of the stage's stream or of a `frame`: samples (F, n)
        -> carrier values (F, nsym, n_fft), as `step` gives them, all transformed at once. Not with a gap. With a carrier
        phase, `first` (F,) is each run's first sample's position and `Fs` the sample rate"""
        if self.gap or self.carrier and (first is None or Fs is None):
            raise ValueError("OFDMRx.frames: no gap, and a carrier phase only with the runs' positions")
        if self.frame and nsym % self.frame or not self.frame and self.cps:
            raise ValueError(f"OFDMRx.frames: {nsym} symbols do not repeat the prefixes' pattern")
        N, b = self.n_fft, self.back
        cps = np.array([self.cp_of(l) for l in range(nsym)])
        starts = np.cumsum(cps + N) - N # the useful parts
        if samples.shape[1] != starts[-1] + N:
            raise ValueError(f"OFDMRx.frames: {nsym} symbols are {starts[-1] + N} samples, not {samples.shape[1]}")
        win = np.empty((len(samples), nsym, N), samples.dtype)
        for l, s in enumerate(starts - b): # (slices: a gather of the same samples by index takes several times as long)
            win[:, l] = samples[:, s:s + N]
        for l in range(nsym): # (a covered symbol: its signs off)
            cover = self.cover_of(l)
            if cover is not None:
                win[:, l] = win[:, l]*cover[cps[l] - b:cps[l] + N - b]
        y = fft(win)
        y *= samples.real.dtype.type(1/np.sqrt(N)) # (stays single)
        if self._turn is not None:
            y = y*self._turn
        if self.carrier:
            t = (np.asarray(first)[:, None] + starts) % self.carrier_period
            y = y*np.exp(2j*np.pi*((self.carrier*t/Fs) % 1.0))[..., None]
        return y.astype(np.complex64, copy=False)

    def step(self, samples, st, meta):
        N, b = self.n_fft, self.back
        samples = np.asarray(samples)
        ch = samples.shape[1:] # () or (channels,)
        if st.held is None: # `b` samples before the first symbol: zeros
            st.held = np.zeros((b, *ch), samples.dtype)
        base = meta.pos - len(st.held) # x[0]'s position in the stage's input
        x = np.concatenate((st.held, samples))
        starts, at, made, covered = [], b, 0, {} # at: the next symbol's first sample in x; starts: each run's useful parts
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
            if k == 1 and self.cover_of(st.l) is not None: # (a covered symbol is a run of its own)
                covered[sum(len(r) for r in starts)] = self.cover_of(st.l)[cp - b:cp + N - b]
            starts.append(at + cp + np.arange(k)*L)
            anchor(meta, self, base + at, made, N/L) # where these symbols are, whatever prefixes came before
            made += k*N
            at += k*L
            st.l += k
        y = np.zeros((0, *ch), np.complex64)
        if starts: # every symbol's FFT at once, whatever its prefix
            useful = np.concatenate(starts)
            blocks = np.lib.stride_tricks.sliding_window_view(x, N, axis=0)[useful - b] # (k, [C,] N)
            if covered:
                blocks = blocks.copy()
                for r, sign in covered.items():
                    blocks[r] = blocks[r]*sign
            y = fft(blocks)*blocks.real.dtype.type(1/np.sqrt(blocks.shape[-1])) # (single for single samples)
            y = y if self._turn is None else y*self._turn
            if self.carrier: # each symbol's carrier phase, from its useful part's start in its subframe
                t = (base + useful) % self.carrier_period
                y = y*np.exp(2j*np.pi*((self.carrier*t/meta.Fs) % 1.0))[(slice(None), *([None]*(y.ndim - 1)))]
            y = (np.moveaxis(y, -1, 1) if ch else y).reshape((-1, *ch))
        st.held = x[at - b:]
        meta.op.Fs = meta.Fs*N/(N + self.n_cp)
        meta.op.sps = 1
        return y.astype(np.complex64)
