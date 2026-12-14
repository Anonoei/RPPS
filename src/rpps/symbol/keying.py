r"""One of a set of waveforms per symbol: M-ary orthogonal keying and its relatives (rpps.symbol.Keying)"""
import numpy as np

from .. import _effort
from ..base import Mod, dtype
from ..base.types import Category, Rep
from ..base.rpps import align, FRAME
from .modulation import Modulation
from ..sequence.waveforms import Waveforms
from .despread import correlate

class Keying(Modulation):
    STREAM_FLAGS = ("_restart",)
    r"""Each symbol picks one waveform of a set: bits to chips (samples) and back to LLRs, one sample per chip

        k = rp.symbol.Keying(rp.sequence.tones(8, 8))            # 8-FSK, 3 bits a symbol
        chips = bits * k
        llr = chips / k                                          # three LLRs per 8 samples

    The sets (rp.sequence.Waveforms: a definition, or `tones`, `cyclic`, `walsh`, `phased`, a chip Code) hold the label
    map (the value each entry carries) and the order its bits are sent in. M entries carry log2(M) bits.

    ## Demapping

    With $r_i = \sum_n x_n w_i^*[n]$ and $E_i = \|w_i\|^2$, each entry's metric is $|r_i| - E_i/2$ (noncoherent: the carrier
    phase unknown) or $\Re r_i - E_i/2$ (`coherent`: the phase and amplitude 1 known), and a bit's LLR is the best metric
    among the entries whose bit is 0 less the best whose bit is 1 (max-log; for the noncoherent metric $\log I_0(z)
    \approx z$). The signal is taken to be at unit amplitude, as any demapper takes it.

    noise: None leaves the LLRs in correlation units (any scale does for a Viterbi or min-sum decoder); "estimate" scales
        them by $2/N_0$, $N_0$ estimated from what the winning entry does not explain,
        $(\|x\|^2 - |r|^2/E)/(N - 1)$ a symbol, averaged over the last `WINDOW` symbols (so the same however the stream
        is cut); a number is $N_0$ = E|n|^2 per sample

    ## Bits on the symbol's phase

    phase: a constellation (or its name) whose points are phase changes: the first bits of each symbol turn the whole
    waveform from the symbol before (differential, as `Differential` does on symbols), the rest pick the entry. Receiving,
    the winning entry's correlation $c_n = r/E$ is that symbol's phase, and $c_n c_{n-1}^*$ is demapped as the
    constellation does; the phase's LLRs come first. A set's "rotate" adds its degrees to the changes, symbol by symbol,
    from the stream's start or from where a control last applied (a frame's first symbol). A set of one waveform then
    carries only its phase bits (differential keying of a spreading code).

    pair: chips go even on I, odd on Q (complex chips at half the chip rate), as O-QPSK carries a +-1 set. Receiving, the
    carrier phase must be off already: the two rails are read as real chips.

    Rates (`Fs`): without `phase` the bits' Fs is their rate, and the chips' follows from it (bits/s times chips per bit);
    with `phase` it is the symbol rate, as for a constellation, unless the set states its chip "rate", which then holds
    whatever each symbol carries. Decoding gives the symbol rate.

    method: the correlator's backend, "matrix" or "fft" (None: the cheaper, `Waveforms.best_method`)

    A control (rpps.profile.control) may name another set (`name`) or phase constellation (`phase`), from a symbol on:
    the phase reference carries over.
    """
    name = "Keying"
    WINDOW = 256 # Symbols a noise estimate averages
    CHUNK = 1 << 18 # (symbols x entries) correlated at a time: bounds the memory
    SCOPE = FRAME
    CONTROLS = {"name": "live", "phase": "live"}

    def __init__(self, waveforms: Waveforms, phase=None, coherent=False, noise=None, pair=False, method=None):
        super().__init__()
        if noise is not None and noise != "estimate" and not (np.isscalar(noise) and not isinstance(noise, str) and noise > 0):
            raise ValueError(f"noise is None, \"estimate\" or a variance above 0, not {noise!r}")
        self.coherent, self.noise, self.pair, self.method = bool(coherent), noise, bool(pair), method
        self._restart = False
        self._loaded = {} # {(kind, name): definition}: a header names the same few again and again
        self._use(waveforms, self._constellation(phase))

    def _use(self, s, phase):
        """Take a set and a phase constellation, checked together"""
        k = int(s.count).bit_length() - 1
        if 2**k != s.count:
            raise ValueError(f"A set of {s.count} waveforms is not a power of two")
        if k == 0 and phase is None:
            raise ValueError(f"{s.name} is one waveform: it carries bits on its phase only (`phase`), else use Spread")
        if self.pair:
            if np.iscomplexobj(s.waveforms) or s.length % 2:
                raise ValueError("pair needs real waveforms of an even number of chips")
            if phase is not None:
                raise ValueError("pair puts the chips on two rails: there is no phase to carry bits")
        if self.noise == "estimate" and k and s.length < 2:
            raise ValueError("a noise estimate needs waveforms of 2 or more samples")
        shifts = k - 1 - np.arange(k) if s.bit_order == "msb" else np.arange(k) # Of each bit sent, in the value
        self.waveforms, self.phase = s, phase
        entry_of = np.empty(s.count, dtype=np.int64)
        entry_of[s.labels] = np.arange(s.count)
        self._entry_of, self._shifts = entry_of, shifts

    def _constellation(self, phase):
        if not isinstance(phase, str):
            return phase
        from .serial import load
        return self._load("constellation", phase, load)

    def _load(self, kind, name, load):
        got = self._loaded.get((kind, name))
        if got is None:
            got = self._loaded[kind, name] = load(name)
        return got

    def __str__(self):
        p = "" if self.phase is None else f"+{self.phase.name}"
        return f"Keying:{self.waveforms.name}{p}"

    def takes(self, encode):
        """Encodes channel bits (or data bits, uncoded), decodes chips (symbols)"""
        return {Rep.CHANNEL, Rep.DATA} if encode else {Rep.SYMBOLS}

    @property
    def bits_per_symbol(self):
        """Bits a symbol carries: its phase's, then the entry's"""
        return (0 if self.phase is None else self.phase.bits_per_symbol) + len(self._shifts)

    @property
    def chips_per_symbol(self):
        """Samples out per symbol (half the set's length with `pair`)"""
        return self.waveforms.length//(2 if self.pair else 1)

    def pos_rate(self, decode):
        """Output items per input item (rpps.profile positions)"""
        r = self.bits_per_symbol/self.chips_per_symbol
        return r if decode else 1/r

    def control(self, name=None, phase=None):
        """Another set (a sequence definition's name, or a Waveforms) and/or phase constellation from here on; a frame
        starts here (the set's "rotate" counts from it)"""
        s = self.waveforms
        if name is not None:
            if isinstance(name, str):
                from .. import sequence
                s = self._load("sequence", name, sequence.load)
            else:
                s = name
        self._use(s, self.phase if phase is None else self._constellation(phase))
        self._restart = True

    def mark_frame(self):
        """A frame starts here"""
        self._restart = True

    def _state(self, ctx, encode):
        """What carries from symbol to symbol, kept in ctx: the symbol's number in its frame, the phase before, the
        noise estimates of the last symbols"""
        key = (self, "tx" if encode else "rx")
        st = dict(ctx.get(key) or {"n": 0, "prev": 0.0 if encode else 1+0j,
                                                                   "noise": np.zeros(0)})
        if self._restart:
            self._restart = False
            st["n"] = 0
        ctx[key] = st
        return st

    def _rotation(self, st, count):
        """The extra phase change [rad] of the next `count` symbols"""
        rot = self.waveforms.rotate
        if not rot:
            return np.zeros(count)
        return np.deg2rad(np.asarray(rot))[(st["n"] + np.arange(count)) % len(rot)]

    def _meta(self, data, Fs):
        """The rate after: one sample per item"""
        m = data.meta.fork()
        m.op.Fs = Fs
        m.op.sps = 1
        return m.fork()

    # ---- encode

    def encode(self, data):
        ctx = dict(data.ctx)
        st = self._state(ctx, True)
        per_symbol, k = self.bits_per_symbol, len(self._shifts)
        bits = align(ctx, (self, True), np.asarray(data.bits(), dtype=np.uint8), per_symbol, pad=True).reshape(-1, per_symbol)
        S = len(bits)
        p = per_symbol - k
        value = (bits[:, p:].astype(np.int64) << self._shifts).sum(axis=1)
        chips = self.waveforms.waveforms[self._entry_of[value]]
        if self.phase is not None and S:
            step = np.angle(self.phase.modulate(bits[:, :p].reshape(-1)).astype(np.complex128))
            ph = st["prev"] + np.cumsum(step + self._rotation(st, S))
            st["prev"] = float(ph[-1] % (2*np.pi))
            chips = chips*np.exp(1j*ph)[:, None]
        st["n"] += S
        chips = chips.reshape(-1)
        if self.pair:
            chips = chips[0::2] + 1j*chips[1::2]
        if self.phase is None: # The input's Fs is its bit rate: each bit takes its share of a symbol's chips
            Fs = data.Fs*self.chips_per_symbol/per_symbol
        else: # As bits for a constellation say the symbol rate; a set that states its chip rate keeps it whatever it carries
            Fs = self.waveforms.rate or data.Fs*self.chips_per_symbol
        return data.derive(chips.astype(np.complex64), Category.SYMBOL, dtype.SYMBOLS, Mod, ctx, self._meta(data, Fs))

    # ---- decode

    def decode(self, data):
        ctx = dict(data.ctx)
        st = self._state(ctx, False)
        s, N = self.waveforms, self.waveforms.length
        x = np.asarray(data.data)
        if self.pair:
            x = np.stack((x.real, x.imag), axis=1).reshape(-1) # Back to one rail of chips
        x = align(ctx, (self, False), x, N, pad=False, log=self.log)
        S, k = len(x)//N, len(self._shifts)
        llr = np.empty((S, k), dtype=np.float64)
        win = np.empty(S, dtype=np.int64)
        c = np.empty(S, dtype=np.complex128) # The winner's correlation, normalised: the symbol's phase
        step = max(1, self.CHUNK//s.count)
        for i in range(0, S, step):
            part = x[i*N:(i + step)*N]
            r = (s.correlate(part, self.method) if np.iscomplexobj(s.waveforms)
                 else correlate(part, s, 1, self.method)*s.energy) # (real sets have the despreading kernel)
            metric = (r.real if self.coherent else np.abs(r)) - s.energy/2
            j = slice(i, i + len(metric))
            win[j] = np.argmax(metric, axis=1)
            c[j] = r[np.arange(len(metric)), win[j]]/s.energy[win[j]]
            llr[j] = self._max_log(metric)
        if k and self.noise is not None:
            llr *= 2/self._noise(x, c, s.energy[win], st)[:, None]
        llr = llr.astype(np.float32)
        if self.phase is not None and S:
            prev = np.concatenate(([st["prev"]], c[:-1]))
            rot = self._rotation(st, S)
            y = c*np.conj(prev)
            if s.rotate:
                y = y*np.exp(-1j*rot)
            st["prev"] = complex(c[-1])
            ph = self.phase.llr(y.astype(np.complex64), maxlog=_effort.choice("maxlog", self.phase.maxlog))
            llr = np.concatenate((ph.reshape(S, -1), llr), axis=1)
        st["n"] += S
        return data.derive(llr.reshape(-1).astype(np.float32), Category.SYMBOL, dtype.LLR, Mod, ctx,
                           self._meta(data, data.Fs/self.chips_per_symbol), rep=Rep.CHANNEL)

    def _max_log(self, metric):
        """Max-log LLRs (symbols, bits), bits in the order sent, of the metrics (symbols, entries)"""
        S, k = len(metric), len(self._shifts)
        llr = np.empty((S, k), dtype=np.float64)
        best = metric[:, self._entry_of] # By value; a bit's two halves, then the best of both for the bits below it
        for bit in range(k - 1, -1, -1):
            halves = best.reshape(S, 2, 1 << bit)
            top = halves.max(axis=2)
            llr[:, k - 1 - bit if self.waveforms.bit_order == "msb" else bit] = top[:, 0] - top[:, 1]
            best = np.maximum(halves[:, 0], halves[:, 1])
        return llr

    def _noise(self, x, c, energy, st):
        """N0 for each of the symbols (the given one, or the running estimate)"""
        S, N = len(c), self.waveforms.length
        if self.noise != "estimate":
            return np.full(S, float(self.noise))
        total = np.sum(np.abs(x.reshape(S, N))**2, axis=1)
        left = np.maximum(total - np.abs(c)**2*energy, 0.0)/(N - 1)
        if self.pair:
            left = 2*left # (a rail holds one of the noise's two dimensions)
        W = self.WINDOW
        before = st["noise"]
        both = np.concatenate((before, left))
        sums = np.concatenate(([0.0], np.cumsum(both)))
        end = len(before) + np.arange(1, S + 1)
        start = np.maximum(end - W, 0)
        st["noise"] = both[-(W - 1):].copy()
        return np.maximum((sums[end] - sums[start])/(end - start), 1e-9)
