"""The wave pair of a continuous-phase modulation: `CPM` (bits to samples) and `CPMDemod` (samples to LLRs)"""
from types import SimpleNamespace

import numpy as np

from ...base import Stage
from ...base.types import Rep
from ...code.types import siso, bit_llrs
from ...math.interp import parabolic_offset
from ...sync import track
from .modulation import Modulation, Modulator, load
from ...math.fft import fft
from .. import settings

def _modulation(mod):
    return mod if isinstance(mod, Modulation) else load(mod)

class CPM(Stage):
    """Continuous-phase modulator: bits to `sps` complex samples a symbol, unit amplitude, the phase continuous across
    blocks (and the same however the bits are cut)

        tx = bits + rp.wave.CPM("soqpsk/irig106", sps=8)

    mod: a modulation, by name (config/cpm) or a `rp.wave.cpm.Modulation`. The sample rate out is `sps` times the bits'
    Fs, which is the symbol rate (as for bits a constellation maps; for a binary modulation that is the bit rate). With
    more than one bit a symbol, bits short of one wait for the next block. A flush adds the L - 1 symbol times in which
    the last pulses finish. A binary modulation also takes its antipodal symbols, +1 a 0 and -1 a 1 (what a burst's
    layout puts its known bits in as: GSM's)"""
    GIVES = Rep.SAMPLES

    def __init__(self, mod, sps=8):
        self.mod, self.sps = _modulation(mod), int(sps)
        if self.sps != sps or self.sps < 1:
            raise ValueError(f"CPM: whole samples a symbol, not {sps} (resample afterwards)")

    def __str__(self):
        return f"CPM({self.mod.name}, {self.sps})"

    def takes(self, encode=True):
        return {Rep.SYMBOLS, Rep.CHANNEL, Rep.DATA} if self.mod.bits_per_symbol == 1 else {Rep.CHANNEL, Rep.DATA}

    def new_state(self, meta):
        return SimpleNamespace(m=Modulator(self.mod, self.sps), rest=np.zeros(0, np.uint8))

    def step(self, bits, st, meta):
        x = np.asarray(bits)
        if x.dtype.kind == "c":
            if self.mod.bits_per_symbol != 1 or (x.size and np.abs(x - np.where(x.real < 0, -1, 1)).max() > 1e-3):
                raise ValueError(f"CPM: symbols are a binary modulation's +1 (a 0) and -1 (a 1), not of {self.mod.name}")
            x = x.real < 0
        elif x.dtype.kind == "f":
            x = x < 0 # (LLRs: their hard decisions)
        elif x.dtype != bool and x.size and x.max() > 1:
            raise ValueError("CPM takes bits")
        x = np.concatenate((st.rest, x.astype(np.uint8)))
        k = self.mod.bits_per_symbol
        n = len(x)//k*k
        st.rest = x[n:].copy()
        out = st.m.run(self.mod.inputs(x[:n]))
        if meta.flush:
            out = np.concatenate((out, st.m.tail()))
            st.rest = st.rest[:0]
        meta.op.Fs = meta.Fs*self.sps
        meta.op.sps = self.sps
        return out

class CPMDemod(Stage):
    """Coherent CPM receiver: samples at a whole number a symbol, a symbol starting at the first, to one LLR a bit

        llr = samples + rp.sync.CPMSync("soqpsk/irig106") + rp.wave.CPMDemod("soqpsk/irig106")

    A bank of correlators (one a waveform of the receiver's trellis), the carrier's phase estimated window by window,
    and the forward-backward algorithm (rp.code.types.siso) for the input symbols' posteriors. The LLRs
    (log P(0) / P(1)) are of the modulation's input bits, its precoder undone.

    Windows of `window` seconds (`min_symbols` to `max_symbols` symbols) sit at fixed symbols of the stream. Each is
    decoded with the forward metrics of the one before and the backward metrics of `tail` symbols beyond it, so the
    output does not depend on how the stream is cut.

    **Carrier** (rpps.sync's first class): the first window is searched over the carrier's phase (the whole circle),
    over frequencies up to `fmax` cycles a symbol either way, and, where the modulation has a period (multi-h, a
    precoder that counts symbols), over which of its symbols comes first (`offset` fixes it): the hypothesis whose
    decisions add up most coherently wins. Then each window's residual phase comes from the correlations with what was
    sent, averaged over its posteriors, and a block-rate loop (rpps.sync.track, bandwidth `bw`) carries phase and
    frequency on. Only the turn the trellis cannot take up is tracked (its `ambiguity`). When the fit falls under
    `gate` of its running level for `relock` windows, the search runs again; so it does when a window holds
    `settings.cpm_demod.ARRIVAL` times the power of the one last searched (the signal came part way through the search's
    window, whose noise can make a false lock). phase False: the samples are coherent already.

    reduce: the symbols of the frequency pulse the trellis spans (the modulation's default; its L: the full trellis).
    maxlog: max-log-MAP (the default; False: log-MAP). Estimates in stream.est[name]: phase (rad), frequency (cycles a
    symbol), fit (0..1: 1 a clean signal of this modulation), offset, windows, latency (s)"""
    GIVES = Rep.CHANNEL
    KEEP = 4 # Hypotheses of the search followed further
    ACQUIRE = 4 # Windows the carrier loop runs wide after a search

    def __init__(self, mod, reduce=None, window=1e-3, min_symbols=128, max_symbols=512, tail=None, phase=True,
                 offset=None, bw=0.25, fmax=2e-3, gate=0.9, relock=4, maxlog=True, name="cpm"):
        self.mod = _modulation(mod)
        self.reduce, self.window, self.min_symbols, self.max_symbols = reduce, window, min_symbols, max_symbols
        self.tail, self.phase, self.offset = tail, bool(phase), offset
        self.bw, self.fmax, self.gate, self.relock = bw, fmax, gate, relock
        self.maxlog, self.name = bool(maxlog), name

    def __str__(self):
        return f"CPMDemod({self.mod.name})"

    def takes(self, encode=True):
        return {Rep.SAMPLES}

    def new_state(self, meta):
        ns = int(round(meta.sps))
        if ns < 2 or abs(meta.sps - ns) > 1e-6:
            raise ValueError(f"CPMDemod: a whole number of samples a symbol, 2 or more, not {meta.sps:g} (rp.sync.CPMSync "
                             "gives it, or resample)")
        rx = self.mod.receiver(ns, self.reduce)
        T = self.mod.period
        W = int(round(self.window*meta.Fs/ns))
        W = min(max(W, self.min_symbols), self.max_symbols)
        W = -(-W//T)*T
        D = max(32, 8*self.mod.L) if self.tail is None else int(self.tail)
        D = -(-D//T)*T
        off = 0 if (self.offset is not None or T == 1) else None
        if self.offset is not None:
            off = int(self.offset) % T
        return SimpleNamespace(rx=rx, W=W, D=D, buf=np.zeros(0, np.complex64), base=0, k=0, off=off,
                               tr=track.new(), alpha=None, gain=None, fit=0.0, level=None, bad=0, windows=0, shift=0,
                               searched=None)

    # ---- one window

    def _rows(self, st, m0, count):
        """(count, ns): the samples the sections of symbols off + m0 ... read"""
        ns = st.rx.ns
        a = (st.off + m0)*ns + st.rx.delay - st.base
        return st.buf[a:a + count*ns].reshape(count, ns).astype(np.complex128)

    def _decode(self, st, corr, start, end_corr, **kw):
        """siso over a window's correlations, the tail beyond it giving the backward metrics at its end"""
        rx, gain = st.rx, st.gain
        end = None
        if len(end_corr):
            end = siso(rx.trellis, rx.metrics(end_corr, gain)[None], maxlog=self.maxlog).beta
        return siso(rx.trellis, rx.metrics(corr, gain)[None], start=start, end=end, maxlog=self.maxlog, **kw)

    def _reference(self, st, corr, res):
        return st.rx.reference(corr, res.labels[0])

    def _fit(self, st, z, rows):
        """How coherently the decisions add up: 1 for a clean signal of this modulation"""
        energy = float(np.sum(np.abs(rows)**2))*rows.size
        return float(np.abs(np.sum(z))/np.sqrt(max(energy, 1e-30)))

    def _scale(self, st, z, rows):
        """Set the metrics' scale, 2 A / sigma^2, from what the decisions leave over"""
        ns = st.rx.ns
        e = np.angle(np.sum(z))
        y = z*np.exp(-1j*e)/ns
        A = max(float(np.mean(y.real)), 1e-12)
        var = max(2*ns*float(np.mean(y.imag**2)), 1e-3*A*A)
        st.gain = 2*A/var

    def _hypothesis(self, st, off, count):
        """(correlations, samples) of the first `count` symbols taken as starting at symbol `off`"""
        rx = st.rx
        st.off = off
        rows = self._rows(st, st.k*st.W, count)
        st.gain = 2/max(float(np.mean(np.abs(rows)**2))**0.5, 1e-12)
        return rx.correlate(rows, np.exp(-1j*rx.tilt(st.k*st.W + np.arange(count)))), rows

    def _try(self, st, corr, off, n, ph, fr):
        """The correlations with what the decisions say was sent, the carrier taken as phase ph, frequency fr (rad a
        symbol) at the symbols n"""
        rx = st.rx
        c = corr[:len(n)]*np.exp(-1j*(ph + fr*n))[:, None]
        res = siso(rx.trellis, rx.metrics(c, st.gain)[None], start=rx.start if off == 0 and st.k == 0 else None,
                   maxlog=self.maxlog, labels=True)
        return self._reference(st, c, res)

    def _search(self, st, count):
        """(fit, offset, phase, frequency) from the first `count` symbols of the window: the hypothesis whose decisions fit
        best, the phase at their middle, the frequency in radians a symbol. None with fewer than 8 symbols"""
        rx, mod = st.rx, self.mod
        offs = list(range(mod.period)) if self.offset is None else [st.off]
        count = min(count, (len(st.buf) + st.base - rx.delay)//rx.ns - st.k*st.W - max(offs))
        if count < 8:
            return None
        A = rx.ambiguity
        step = A/(2*np.pi*count) # cycles a symbol: half an ambiguity of phase drift across the window
        nf = int(np.ceil(self.fmax/step)) if self.phase else 0
        freqs = np.arange(-nf, nf + 1)*(self.fmax/max(nf, 1))
        J = max(4, int(np.ceil(A/(np.pi/4) - 1e-9))) # starts over a turn the trellis cannot take up, pi/4 apart or less
        starts = A*np.arange(J)/J if self.phase else [0.0]
        # Every hypothesis once over half the symbols, then the best few followed to their decisions' own line
        short = max(8, count//2)
        found = []
        for off in offs:
            c, rows = self._hypothesis(st, off, short)
            n = np.arange(short) - (count - 1)/2
            for f in freqs:
                for p0 in starts:
                    ph, fr = float(p0), 2*np.pi*float(f)
                    z = self._try(st, c, off, n, ph, fr)
                    found.append((self._fit(st, z, rows), off, ph + float(np.angle(np.sum(z))), fr))
        found.sort(key=lambda t: -t[0])
        # The best few of each first symbol: the short look can rank them by noise alone (a signal that begins part way
        # through it), and the symbols of a period are told apart only by the whole window
        keep = [h for off in offs for h in [t for t in found if t[1] == off][:self.KEEP if self.phase else 1]]
        best = None
        n = np.arange(count) - (count - 1)/2
        for _, off, ph, fr in keep:
            c, rows = self._hypothesis(st, off, count)
            for it in range(4 if self.phase else 1):
                z = self._try(st, c, off, n, ph, fr)
                if not self.phase or it == 3:
                    break
                # The residual line of the decisions: the peak of their spectrum (within what one try can have got
                # wrong), then its phase
                Z = fft(z, 16*len(z))
                m = max(int(np.ceil(step*2*len(Z))), 1)
                near = np.arange(-m, m + 1)
                P = np.abs(Z[near])**2
                i = int(np.argmax(P))
                d = parabolic_offset(P[i - 1], P[i], P[i + 1]) if 0 < i < 2*m else 0.0
                df = 2*np.pi*(near[i] + d)/len(Z)
                ph += float(np.angle(np.sum(z*np.exp(-1j*df*n))))
                fr += df
            fit = self._fit(st, z, rows)
            if best is None or fit > best[0] + 1e-9 or (fit > best[0] - 1e-9 and off < best[1]):
                best = (fit, off, ph, fr)
        return best

    def _acquire(self, st, count):
        """Search from the window about to be decoded and, when what it finds fits (`gate` of the level held before: a
        search in a dropout is not taken), set the receiver by it"""
        saved, gain = st.off, st.gain
        found = self._search(st, count)
        st.off = saved
        if found is None:
            return
        fit, off, ph, fr = found
        st.searched = self._power(st, count, off)
        if st.level is not None and fit < self.gate*st.level:
            st.level *= 0.99 # (a signal back weaker than it left is taken in the end)
            st.gain = gain
            return
        if st.windows and off != saved: # (a later symbol first: that many more or fewer come out)
            st.shift += off - saved
        st.off, st.alpha, st.tr = off, None, track.new()
        if self.phase:
            n = min(count, (len(st.buf) + st.base - st.rx.delay)//st.rx.ns - st.k*st.W - off)
            track.update(st.tr, ph, st.k*st.W + (n - 1)/2, rate=fr)
        st.level = st.fit = fit

    def _power(self, st, count, off=None):
        """The mean power of the next window's first `count` symbols (the first of them `off`, else the receiver's)"""
        ns, off = st.rx.ns, st.off if off is None else off
        a = (off + st.k*st.W)*ns + st.rx.delay - st.base
        x = st.buf[max(a, 0):a + max(1, count)*ns]
        return float(np.mean(np.abs(x)**2)) if len(x) else 0.0

    def _arrived(self, st, count):
        """The signal came after the last search: this window holds ARRIVAL times its power (that search saw mostly
        noise, and what it chose, the symbol first among a period's above all, can be wrong)"""
        if st.searched is None or st.off is None or count < 8:
            return False
        return self._power(st, count) > settings.cpm_demod.ARRIVAL*max(st.searched, 1e-30)

    def _window(self, st, count, tail):
        """The LLRs of the next window: `count` symbols, `tail` more beyond it"""
        rx = st.rx
        m0 = st.k*st.W
        rows = self._rows(st, m0, count + tail)
        m = m0 + np.arange(count + tail)
        corr = rx.correlate(rows, np.exp(-1j*rx.tilt(m)))
        start = st.alpha if st.alpha is not None else (rx.start if m0 == 0 and st.off == 0 else None)
        if st.gain is None:
            st.gain = 2/max(float(np.mean(np.abs(rows)**2))**0.5, 1e-12)
        own = rows[:count]
        if self.phase:
            c = m0 + (count - 1)/2
            turned = corr*np.exp(-1j*track.at(st.tr, m))[:, None]
            res = self._decode(st, turned[:count], start, turned[count:], labels=True)
            z = self._reference(st, turned[:count], res)
            fit = self._fit(st, z, own)
            if st.level is None or fit >= self.gate*st.level:
                e = float(np.angle(np.sum(z)))
                bw = self.bw if st.tr.windows > self.ACQUIRE else max(self.bw, 0.5) # wide while it pulls in
                track.update(st.tr, track.at(st.tr, c) + e, c, rx.ambiguity, bw)
                st.level = fit if st.level is None else 0.9*st.level + 0.1*fit
                st.bad = 0
                self._scale(st, z, own)
            else:
                track.miss(st.tr, c)
                st.bad += 1
            corr = corr*np.exp(-1j*track.at(st.tr, m))[:, None]
        res = self._decode(st, corr[:count], start, corr[count:], labels=not self.phase)
        if not self.phase:
            z = self._reference(st, corr[:count], res)
            fit = self._fit(st, z, own)
            self._scale(st, z, own)
        st.fit = fit
        st.alpha = res.alpha
        st.windows += 1
        return bit_llrs(res.inputs[0], self.mod.bit_table, self.maxlog).reshape(-1)

    def step(self, x, st, meta):
        x = np.asarray(x, dtype=np.complex64)
        st.buf = np.concatenate((st.buf, x))
        rx, W, D = st.rx, st.W, st.D
        ns = rx.ns
        out = []
        while True:
            have = (st.base + len(st.buf) - rx.delay)//ns # symbols (from the stream's first) whose samples are all in
            off = st.off if st.off is not None else self.mod.period - 1
            ready = have - off - st.k*W
            if ready < W + D and not meta.flush:
                break
            if ready <= 0:
                break
            if st.windows == 0 or (self.phase and st.bad >= self.relock) or self._arrived(st, min(W, ready, 512)):
                self._acquire(st, min(W, 512))
                if st.off is None:
                    st.off = 0
                if self.phase and not st.tr.started: # (too short to search)
                    track.update(st.tr, 0.0, st.k*W)
                st.bad = 0
                ready = have - st.off - st.k*W
                if ready <= 0:
                    break
            count = min(W, ready)
            if not st.windows and st.off: # The symbols before the first decoded one (the search chose a later one)
                out.append(np.zeros(st.off*self.mod.bits_per_symbol, np.float32))
            llr = self._window(st, count, max(0, min(D, ready - count)))
            if st.shift > 0: # A new search moved the first symbol: keep one output a symbol of the samples
                out.append(np.zeros(st.shift*self.mod.bits_per_symbol, np.float32))
            elif st.shift < 0:
                llr = llr[-st.shift*self.mod.bits_per_symbol:]
            st.shift = 0
            out.append(llr)
            st.k += 1
            keep = st.k*W*ns + rx.delay - st.base # (from any offset a new search may choose)
            keep = min(max(keep, 0), len(st.buf))
            st.buf, st.base = st.buf[keep:], st.base + keep
            if count < W:
                break
        meta.stream.est[self.name] = dict(
            phase=float(track.at(st.tr, st.k*W) % (2*np.pi)) if st.tr.started else None,
            frequency=float(st.tr.rate/(2*np.pi)) if st.tr.started else None, fit=st.fit, offset=st.off,
            windows=st.windows, latency=((W + D)*ns + rx.delay)/meta.Fs)
        meta.op.Fs = meta.Fs/ns
        meta.op.sps = 1
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)
