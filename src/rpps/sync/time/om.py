from types import SimpleNamespace

import numpy as np

from ...base import Stage
from ...base.control import anchor
from ...base.device import DeviceForm, DeviceIn, SAMPLES, SYMBOLS
from .. import settings, track
from ..spread import despread_power
from ... import _accel, _effort
from ...math import interp
from ...base.device import gpu_only

R = interp.REACH # Samples the symbol interpolation reads on each side (any effort level's: one may change mid-stream)

class OerderMeyr(Stage):
    """Symbol timing by square-law block estimation (Oerder & Meyr), tracked across windows: samples at `sps` in (after
    their matched filter), one symbol each out, or `out` samples a symbol on the tracked clock, the first of each on the
    symbol's instant (2: what a T/2 equalizer takes, `rpps.sync.equalize.BlockLS(sps=2)`)

        symbols = matched + rp.sync.time.OerderMeyr()

    First class (rpps.sync). Windows sit at absolute stream positions [k*W, (k+1)*W): W is `window`
    seconds, at least `min_symbols` symbols (the square-law line is weak: at roll-off 0.2 it is about 3% of the power, so it
    wants a few thousand samples). Each window's timing phase is the angle of sum |x[n]|^2 exp(-j 2 pi n / sps), and a
    block-rate loop (rpps.sync.track) carries the phase and the clock's rate (ppm: the transmitter's clock fast by that much) from window to window, so a clock some ppm
    off is followed and each symbol's instant comes from the line, not a step per window. A window whose line is weaker
    than `gate` (its SNR, |X| / sum|x|^2 * sqrt(n): noise alone is about 1) is skipped, the loop coasting through it (a gap
    between bursts), as is a window of zeros at any gate (a squelch's: rpps.sync.NoiseSquelch).

    Where a signal starts or ends part way into a window (one half under `settings.om.HALVES` of the other's line and
    energy: silence or a squelch's zeros there), the window's line is a few symbols' and would mistime them. The window a
    signal starts in is held: the loop starts on the next one when that is whole and reads the held window's symbols by
    it (else on the held one, the stronger of a burst's two); a window it ends in does not move a running loop, which
    coasts through it (one a later burst starts in moves it: that burst's own timing). Noise in the empty half (no squelch) makes the window whole, as before.

    `code`: a spreading code parts of the signal are made of, one value a chip, `sps` samples a chip (802.11's Barker
    word, or its name: rp.sequence.load). A window whose chip line is under `gate` is timed by the despread power's line
    instead, once a code symbol: chips filtered with no excess bandwidth have no line of their own, the despread peaks
    still do. Only the stretches the code spreads count in it (`settings.om.CODE_BLOCK` code symbols at a time, those
    whose line is `settings.om.CODE_LINE` of their despread power), so noise and parts spread otherwise (CCK) move
    nothing. Out come the chips, one each, either way.

    Symbols are interpolated from the samples (cubic, or a windowed sinc under 4 samples a symbol:
    rpps._effort.interp_taps); any sps from 1, fractional too (under 2: a 30 MBd carrier in 50 MS/s), and any block cut.

    Block based: every window a call completes is summed first, then the loop runs over the sums, then all their symbols
    are interpolated in one pass. `gpu`: the sums and the interpolation on the GPU of `rpps._accel.gpu()` (the host
    without one, and under 4 samples a symbol).

    Latency: a window, as `latency` (seconds) in stream.est[name] with the phase, the rate (ppm) and the line's SNR.
    Nothing comes out before the window before the first that passes the gate (or the window held). The
    loop itself is the host's (under 4 samples a symbol the upsampled window is made on the host too).
    """
    CONTROLS = {}
    ACQUIRE = 4 # Windows the loop runs wide (bandwidth 0.6) while it pulls in, then `bw`


    def __init__(self, sps=None, window=1e-3, min_symbols=2048, bw=0.25, gate=2.0, name="timing", clock=True,
                 gpu=False, code=None, out=1):
        if int(out) != out or out < 1:
            raise ValueError(f"OerderMeyr: out is the samples given a symbol, a whole number from 1, not {out!r}")
        self.out = int(out)
        if isinstance(code, str):
            from ...sequence import load
            code = load(code)
        # (the code's chips, a symbol's: None for the chip-rate line)
        self.code = None if code is None else np.asarray(getattr(code, "waveforms", code), np.complex64).reshape(-1)
        self.sps, self.window, self.min_symbols, self.bw, self.gate, self.name = sps, window, min_symbols, bw, gate, name
        self.use_gpu = bool(gpu)
        self.clock = bool(clock) # False: the phase only, no clock rate (a burst a few windows long: two windows' phases
        # say nothing of the clock, and a rate taken from them slips symbols)

    def __str__(self):
        return "OerderMeyr"

    def new_state(self, meta):
        return SimpleNamespace(buf=np.zeros(0, np.complex64), base=None, k=None, W=None, m=None, tr=track.new(), snr=0.0, best=0.0,
                               begin=None, out=False, # (the stream's first position; whether a symbol has been given)
                               late=[], # (symbols whose instants are fixed and whose samples are not all in yet)
                               held=None) # (a window the signal starts in, before the loop starts: its tau, |X| and (start, end))

    def _sums(self, st, seg, a0, u, sps):
        """(X, sum of the first half, of the second, sum |x|^2) of p = |x|^2 e^{-j 2 pi n / (sps u)} over the window"""
        line = (2*np.pi*a0/sps, 2*np.pi/(sps*u))
        h = len(seg)//2
        if len(seg) and _accel.native is not None: # One pass in C++ (the lines below are its reference)
            first, second, energy = _accel.native.oerder_meyr_sums(np.ascontiguousarray(seg), *line, h)
            return first + second, first, second, float(energy)
        p = (seg.real**2 + seg.imag**2)*track.line_phasor(*line, len(seg)) # |x|^2 e^{-j 2 pi n / sps}
        first, second = np.sum(p[:h]), np.sum(p[h:])
        return np.sum(p), first, second, float(np.sum(np.abs(seg)**2))

    def _code_sums(self, seg, a0, u, sps):
        """`_sums` of the despread power's line (a code symbol long), of the stretches the code spreads"""
        step = int(round(sps*u)) # samples a chip
        h = len(seg)//2
        n = len(seg) - (len(self.code) - 1)*step # (where the whole code lies within the window: a window then says
        if n <= 0:                               # the same however the stream is cut)
            return 0j, 0j, 0j, 0.0
        power = np.empty(n, np.float32)
        for phase in range(step): # One sample a chip from each phase of the chip: SpreadSync's despreading
            power[phase::step] = despread_power(seg[phase::step], self.code)[:len(power[phase::step])]
        period = sps*len(self.code)
        p = power*track.line_phasor(2*np.pi*a0/period, 2*np.pi/(period*u), len(power))
        block = int(round(settings.om.CODE_BLOCK*period*u))
        halves, energy = [], 0.0
        for lo, hi in ((0, min(h, len(power))), (min(h, len(power)), len(power))):
            if hi <= lo:
                halves.append(0j)
                continue
            starts = np.arange(0, max(hi - lo - block//2, 1), block) # (a short end goes with the block before it)
            line = np.add.reduceat(p[lo:hi], starts)
            total = np.add.reduceat(power[lo:hi], starts, dtype=np.float64)
            spread = np.abs(line) >= settings.om.CODE_LINE*np.maximum(total, 1e-30)
            halves.append(np.sum(line[spread]))
            energy += float(np.sum(total[spread]))
        return halves[0] + halves[1], halves[0], halves[1], energy

    def _weight(self, st, X):
        """What two windows' estimates are weighed by (the lines of a code and of chips differ in scale: their SNRs)"""
        return abs(X) if self.code is None else st.snr

    def step(self, x, st, meta):
        sps = float(self.sps or meta.sps)
        if sps < 1:
            raise ValueError(f"OerderMeyr needs a sample a symbol or more, got {sps}")
        if self.code is not None and sps != int(sps):
            raise ValueError(f"OerderMeyr with a code needs a whole number of samples a chip, got {sps}")
        W = max(int(round(self.window*meta.Fs)), int(np.ceil(self.min_symbols*sps)))
        if st.begin is None:
            st.begin = meta.pos
        wins = list(track.windows(st, x, meta, W))
        end = st.base + len(st.buf) if wins else 0
        worth = self.use_gpu and sps >= 4 and wins and len(st.buf) >= settings.om.GPU_MIN
        gpu = _accel.gpu() if worth else None
        held = None if gpu is None else gpu.hold(st.buf)
        # Under 4 samples a symbol |x|^2 reaches past Nyquist and its line at 1/T aliases onto its mirror (at 2 they cancel
        # at some phases): the line is taken at u times the rate, u the least power of 2 to 4 samples a symbol (under 2, a
        # 30 MBd carrier in 50 MS/s: the samples hold the signal, its square wants more of them)
        u = 1 if sps >= 4 else 1 << int(np.ceil(np.log2(4/sps)))
        sets = [] # the symbols wanted, a line each: (first symbol, count, value - rate at, rate)
        for i, ((a0, b, seg), found) in enumerate(zip(wins, self._all_sums(st, wins, u, sps, gpu, held))):
            if found is not None:
                n = len(seg)*u
                X, first, second, energy = found
                st.snr = float(np.abs(X)/max(energy, 1e-30)*np.sqrt(n/u))
                period = sps # (the line's: a chip's)
                if self.code is not None and st.snr < self.gate: # No chip line: the despread power's, a code symbol long
                    samples = seg if u == 1 else interp.upsampled(st.buf, a0, b, st.base, u)
                    X, first, second, energy = self._code_sums(samples, a0, u, sps)
                    st.snr = float(np.abs(X)/max(energy, 1e-30)*np.sqrt(n/u))
                    period = sps*len(self.code)
                st.best = max(st.best, st.snr)
                weak, strong = sorted((abs(first), abs(second)))
                steady = weak > 0 and weak >= settings.om.HALVES*strong # (the line in both halves: its rate says something)
                whole = steady # (the signal in the whole window: where it starts or ends, a few symbols' line)
                if not whole: # (the halves' energies only where the line's differ: the common window is steady)
                    e1, e2 = self._halves(seg)
                    whole = min(e1, e2) > 0 and min(e1, e2) >= settings.om.HALVES*max(e1, e2)
                ends = not whole and abs(first) > abs(second) # (where it ends, its line in the first half, noise
                # having none; a burst's next starting part way into a window is timed by it)
                if st.tr.started and ends: # A window the signal ends part way into does not move the loop: it would
                    track.miss(st.tr, (a0 + b)/2) # for its own last symbols (a burst's last frame)
                elif energy > 0 and st.snr >= self.gate: # (a window of zeros, squelched, says nothing at any gate)
                    tau = (-np.angle(X)*period/(2*np.pi)) % sps
                    rate = None
                    if not st.tr.started: # The clock's rate to start from: the two halves of the window
                        h = n//2
                        if steady: # (a half of noise or zeros can lock the loop a symbol a window off)
                            rate = track.wrap(-np.angle(second/first)*period/(2*np.pi), period)/(h/u)
                        if not whole and st.held is None and not (meta.flush and i == len(wins) - 1):
                            # A window the signal starts part way into: a few symbols' estimate. Held, the loop starts
                            # on the next window when that one is whole, and reads this one's symbols by it
                            st.held = (tau, self._weight(st, X), (a0, b))
                            continue
                        if st.held is not None:
                            self._start_held(st, sps, not whole and self._weight(st, X) < st.held[1], sets)
                    if st.tr.started and ends: # (the held window started it: this one, where a burst ends, coasts)
                        track.miss(st.tr, (a0 + b)/2)
                    else:
                        bw = self.bw if st.tr.windows >= self.ACQUIRE else max(self.bw, 0.6) # Wide while it pulls in
                        track.update(st.tr, tau, (a0 + b)/2, sps, bw, rate if self.clock else 0.0)
                        if not self.clock:
                            st.tr.rate = 0.0
                else:
                    if st.held is not None: # (the window after the one held says nothing: a burst within it)
                        self._start_held(st, sps, True, sets)
                    track.miss(st.tr, (a0 + b)/2)
            elif st.held is not None: # (the stream ends too soon after it for another window)
                self._start_held(st, sps, True, sets)
            if st.tr.started: # The first time from what is held: the window before, too (a signal that starts part way into a
                # window gated out has its first symbols there: a frame's preamble)
                start = a0 if st.m is not None else max(st.base, a0 - st.W)
                # To the window's end whatever has come of the samples past it: an instant is the line's as it is now,
                # and one left for a later call would be the next window's, by where the blocks were cut
                self._wanted(st, start, min(b, end - 3) if meta.flush else b, sps, sets) # (flushed: zeros after)
        sets, st.late = self._in_reach(st, st.late + sets, sps, meta.flush)
        if sets and not st.out:
            st.out = True
            m, _, v, rate = sets[0]
            first = (m*sps/self.out + v)/(1 - rate)
            if first - st.begin >= 2*sps: # Windows gated out before it gave no symbols: positions map past them
                anchor(meta, self, int(round(first)), 0)
        out = self._read(st, sets, sps, gpu, held)
        # Keep the window being gathered (until the tracker starts, the one before it too), and what the next symbol's
        # interpolation needs
        keep = st.k*st.W if st.tr.started else (st.k - 1)*st.W
        if st.m is not None:
            nxt = st.late[0][0] if st.late else st.m
            step = sps/self.out
            t = (nxt*step + st.late[0][2])/(1 - st.late[0][3]) if st.late else self._time(st, nxt, step)
            keep = min(keep, int(np.floor(t)) - R)
        track.keep(st, keep)
        W, tr = st.W, st.tr
        meta.stream.est[self.name] = dict(phase=tr.value % sps if tr.started else None, ppm=-tr.rate*1e6 if tr.started else None,
                                          snr=st.snr, best=st.best, gate=self.gate, windows=tr.windows, missed=tr.missed, latency=W/meta.Fs)
        meta.op.Fs = meta.Fs*self.out/sps
        meta.op.sps = self.out
        return out

    @staticmethod
    def _halves(seg):
        """The energy of each half of a window: neither under `settings.om.HALVES` of the other, the signal fills it (a
        squelch's zeros or silence in one: it starts or ends there). Asked only where the line's halves differ (a weak
        line differs by the data alone), which they always do where a half is empty"""
        h = len(seg)//2
        return float(np.sum(np.abs(seg[:h])**2)), float(np.sum(np.abs(seg[h:])**2))

    def _start_held(self, st, sps, use, sets):
        """The window held (`use`: its estimate starts the loop and reads its symbols, the signal starting in it; else it
        is dropped, the next window starting the loop and reading them)"""
        tau, _, (a0, b) = st.held
        st.held = None
        if use:
            track.update(st.tr, tau, (a0 + b)/2, sps, max(self.bw, 0.6), 0.0)
            self._wanted(st, max(st.base, a0), b, sps, sets)

    @staticmethod
    def _time(st, m, sps):
        """Instant of symbol m: t = theta(t) + m*sps, theta the tracked line"""
        tr = st.tr
        return (m*sps + tr.value - tr.rate*tr.at)/(1 - tr.rate)

    def _all_sums(self, st, wins, u, sps, gpu, held):
        """(X, first half, second half, energy) of every window long enough to say anything, None for the others"""
        long = [len(seg) >= 16*sps for _, _, seg in wins]
        out = [None]*len(wins)
        if gpu is not None:
            some = [i for i, ok in enumerate(long) if ok]
            first, second, energy = gpu.line_sums(held, np.array([wins[i][0] - st.base for i in some], np.int64),
                                                  np.array([len(wins[i][2]) for i in some], np.int64),
                                                  np.array([(wins[i][0] % sps)/sps for i in some]),
                                                  np.full(len(some), 1/sps))
            for i, f, g, e in zip(some, first, second, energy):
                out[i] = (f + g, f, g, float(e))
            return out
        for i, ((a0, b, seg), ok) in enumerate(zip(wins, long)):
            if not ok:
                continue
            if u == 1:
                if _accel.native is None: # (C++ sums single precision samples in double as they are)
                    seg = seg.astype(np.complex128) # (held as it came, single precision; the line is summed in double)
            else: # x at 1/u samples, band limited, from what the window holds (so any block cut gives the same)
                seg = interp.upsampled(st.buf, a0, b, st.base, u)
            out[i] = self._sums(st, seg, a0, u, sps)
        return out

    def _wanted(self, st, a, b, sps, sets):
        """Add to `sets` the symbols whose instants fall before b (the window's end, or what the interpolation can reach),
        by the line as it is now"""
        tr = st.tr
        if st.m is None: # (m counts outputs: `out` a symbol, the first of them on the symbol)
            st.m = self.out*int(np.ceil((a + 1 - track.at(tr, a))/sps))
        step = sps/self.out
        hi = int(np.ceil((b*(1 - tr.rate) - tr.value + tr.rate*tr.at)/step)) # m*step < b(1 - r) - v + r*c
        lo = st.m
        first = not st.out and not sets
        while lo < hi and (self._time(st, lo, step) - 1 < st.base or (first and lo % self.out)): # (only before the first
            lo += 1                             # window, never after; samples before the stream are zeros)
        if lo < hi:
            sets.append((lo, hi - lo, tr.value - tr.rate*tr.at, tr.rate))
            st.m = hi

    def _in_reach(self, st, sets, sps, flush):
        """`sets` in two: the symbols whose interpolation has its samples, and those that wait for more"""
        if not sets or st.base is None:
            return sets, []
        if flush:
            return sets, []
        limit = st.base + len(st.buf) - R - 1
        step = sps/self.out
        ready, late = [], []
        for m, n, v, r in sets:
            k = min(max(int(np.ceil((limit*(1 - r) - v)/step)) - m, 0), 0 if late else n)
            if k:
                ready.append((m, k, v, r))
            if k < n:
                late.append((m + k, n - k, v, r))
        return ready, late

    def _read(self, st, sets, sps, gpu, held):
        """The symbols of every set, in one pass"""
        if not sets:
            return np.zeros(0, np.complex64)
        taps = _effort.interp_taps(sps)
        step = sps/self.out
        if gpu is not None and taps == 4:
            return gpu.values(held, np.array([(m*step + v)/(1 - r) - st.base for m, _, v, r in sets]),
                              np.array([step/(1 - r) for *_, r in sets]), np.array([n for _, n, _, _ in sets]))
        t = np.concatenate([(np.arange(m, m + n)*step + v)/(1 - r) for m, n, v, r in sets])
        return interp.fractional_edge(st.buf, t - st.base, taps).astype(np.complex64)

    @gpu_only
    def rows_form(self, i, rows, gpu):
        """rpps.base.rows, a GPU's: a whole number of 4 or more samples a symbol, windows of whole symbols"""
        sps = float(self.sps or i.sps or 0)
        if i.kind != SAMPLES or sps < 4 or sps != int(sps) or self.code is not None or self.out != 1:
            return None
        W = max(int(round(self.window*i.Fs)), int(np.ceil(self.min_symbols*sps)))
        if W % int(sps):
            return None
        stage = gpu.timing_rows(rows, int(sps), W, self.gate, self.bw, self.clock, block=i.cap)
        return DeviceForm(lambda x, flush: stage.push(x, flush) if x is not None or flush else None,
                          DeviceIn(SYMBOLS, stage.cap, i.Fs/sps, 1, i.real), stage=stage)
