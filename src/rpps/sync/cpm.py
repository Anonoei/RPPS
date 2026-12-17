"""Symbol timing and coarse frequency of continuous-phase modulations (rpps.wave.cpm), by blocks"""
from types import SimpleNamespace

import numpy as np

from .. import _effort
from ..base import Stage
from ..math import interp
from . import track
from . import settings
from ..math.fft import fft
from .. import _strings
_s = _strings.of(__name__)

R = interp.REACH

class CPMSync(Stage):
    """Symbol timing and coarse carrier frequency of a CPM signal, block estimation tracked across windows: samples at any
    rate in, `ns` samples a symbol out, a symbol starting at the first: what `rp.wave.CPMDemod` reads

        llr = x + rp.sync.CPMSync("gmsk/bt0p3") + rp.wave.CPMDemod("gmsk/bt0p3")

    First class (rpps.sync). No decisions: windows of `window` symbols at absolute stream positions, each filtered to
    `bandwidth` (symbol rates either side) and measured by one of two feed-forward estimators, chosen by the modulation:

    - **h a multiple of 1/2** (MSK, GMSK, SOQPSK): the square of the signal has a line each side of twice the carrier,
      half a symbol rate away (R. de Buda, 1972; J. Massey, 1980). Where they are gives the carrier (searched within
      `fmax` symbol rates), their phase difference the timing. About 0.02 symbols rms from 512 symbols at Eb/N0 7 dB.
      Until the loop starts, a window whose lines are not `settings.cpm.GATE` over the power a quarter symbol rate off
      them is noise and does not start it; the window before the first that passes comes out too (the signal may start
      in it, or be too weak there to pass). Once started, every window measures.
    - **any other h** (PCM/FM, multi-h): the mean of z^p, z = x(t) conj(x(t - T)), p = 1, 2, repeats every symbol; its
      phase at 1/T against that at 0 gives the timing, whatever the carrier. **No frequency estimate**: the offset is
      left to the demodulator's search (its `fmax`). About 0.005 symbols rms for PCM/FM, 0.07 for ARTM CPM, from 512
      symbols at 10 dB (the default window is longer for these).

    Both estimators' phases for no delay are read once from a noiseless reference made by the modulator itself, so any
    pulse and precoder is calibrated without formulae of its own. A block-rate loop (rpps.sync.track, bandwidth `bw`)
    carries the timing and its rate (the clock's offset) from window to window; the frequency is averaged over windows
    (each new one weighing at least `smooth`) and taken off with a continuous phase.

    The input: at least 2 samples a symbol (`sps`, or the stream's), the signal near 0 Hz and channel filtered; much more
    than `ns` samples a symbol aliases noise into the output (decimate first). Nothing comes out before the window before the first that passes.
    Estimates in stream.est[name]: phase (the timing, samples), ppm (the clock's), frequency (Hz, None when not
    estimated), line (the estimator's strength), windows, latency (s)"""
    CONTROLS = {}
    ACQUIRE = 4 # Windows the timing loop runs wide (bandwidth 0.6) while it pulls in
    REFERENCE = 4096 # Symbols of the calibration's reference signal

    def __init__(self, mod, sps=None, ns=8, window=None, bw=0.2, frequency=True, fmax=0.1, smooth=0.05, bandwidth=None,
                 name="cpm_sync"):
        from ..wave.cpm import Modulation, load # (rpps.wave builds on rpps.sync)
        self.mod = mod if isinstance(mod, Modulation) else load(mod)
        self.sps, self.ns = sps, int(ns)
        if self.ns < 2:
            raise ValueError(_s.cpmsync_ns_of_2_or_more(ns=ns))
        self.lines = self.mod.P == 2
        self.window = int(window) if window else (512 if self.lines else 2048)
        self.bw, self.frequency, self.fmax, self.smooth = bw, bool(frequency) and self.lines, float(fmax), float(smooth)
        if bandwidth is None:
            bandwidth = max(0.6, 0.3 + (self.mod.M - 1)*float(max(self.mod.h))/2)
        self.bandwidth = float(bandwidth)
        self.name = name

    def __str__(self):
        return f"CPMSync({self.mod.name})"

    def takes(self, encode=True):
        from ..base.types import Rep
        return {Rep.SAMPLES}

    def new_state(self, meta):
        sps = float(self.sps or meta.sps)
        if sps < 2:
            raise ValueError(_s.cpmsync_needs_2_samples_a_symbol(sps=sps))
        cut = min(self.bandwidth/sps, 0.45)
        half = int(np.ceil(3*sps))
        n = np.arange(-half, half + 1)
        taps = 2*cut*np.sinc(2*cut*n)*np.hamming(len(n))
        st = SimpleNamespace(sps=sps, taps=taps, half=half, D=int(round(sps)), buf=np.zeros(0, np.complex64), base=None,
                             k=0, W=int(round(self.window*sps)), m=None, tr=track.new(), f=0.0, fn=0, turn=0.0,
                             at=None, line=0.0)
        st.ref = self._calibrate(st)
        return st

    # ---- the estimators; positions n in samples from the stream's first

    def _filtered(self, st, a, b):
        """Samples [a, b) through the channel filter (zeros outside what is held)"""
        lo, hi = a - st.half - st.base, b + st.half - st.base
        x = st.buf[max(lo, 0):max(hi, 0)].astype(np.complex128)
        x = np.concatenate((np.zeros(max(-lo, 0), complex), x, np.zeros(max(hi - len(st.buf), 0), complex)))
        return np.convolve(x, st.taps, "valid")

    def _delayed(self, st, y, a):
        """[(C0, C+, C-) of z^p, z = y(n) conj(y(n - D))] for p = 1, 2, and each p's sum of magnitudes"""
        z = y[st.D:]*np.conj(y[:-st.D])
        turn = np.exp(-2j*np.pi*(a + st.D + np.arange(len(z)))/st.sps)
        out = []
        for p in (1, 2):
            v = z if p == 1 else z*z
            out.append((np.sum(v), np.sum(v*turn), np.sum(v*np.conj(turn)), float(np.sum(np.abs(v)))))
        return out

    def _pair(self, st, z, a, f):
        """The two lines' sums at 2 fc = f (cycles a sample), -1/(2T) and +1/(2T)"""
        out = []
        for g in (f - 0.5/st.sps, f + 0.5/st.sps):
            out.append(np.sum(z*track.line_phasor(2*np.pi*g*a, 2*np.pi*g, len(z))))
        return out

    def _calibrate(self, st):
        """The estimator's phases for a signal whose symbols start at the stream's samples 0, sps, ..."""
        mod, over = self.mod, 32
        rng = np.random.default_rng(0)
        y = mod.modulate(rng.integers(0, 2, self.REFERENCE*mod.bits_per_symbol), over)
        pos = np.arange(int((self.REFERENCE - 1)*st.sps))*over/st.sps
        x = interp.interpolate(y, pos)
        y = np.convolve(x, st.taps, "same")[st.half:-st.half]
        if self.lines:
            lo, up = self._pair(st, y*y, st.half, 0.0)
            return np.angle(up*np.conj(lo))
        return [(np.angle(c1*np.conj(c0)), np.angle(cm*np.conj(c0)), abs(c0*(abs(c1) + abs(cm)))/max(e, 1e-30)**2)
                for c0, c1, cm, e in self._delayed(st, y, st.half)]

    def _lines(self, st, a, b):
        """(timing in samples, 2 fc in cycles a sample, strength) from the squared signal's lines over [a, b)"""
        z = self._filtered(st, a, b)**2
        nfft = 2*(1 << int(np.ceil(np.log2(len(z)))))
        F = fft(z, nfft)
        shift = nfft/(2*st.sps) # half a symbol rate, in bins
        reach = max(int(2*self.fmax/st.sps*nfft), 1) if self.frequency else 0
        k = np.arange(-reach, reach + 1)
        def power(away): # the power `away` bins either side of each candidate, between bins linearly
            S = 0.0
            for at in (k - away, k + away):
                i = np.floor(at).astype(np.int64)
                u = at - i
                lo, hi = F[i % nfft], F[(i + 1) % nfft]
                S = S + (1 - u)*(lo.real**2 + lo.imag**2) + u*(hi.real**2 + hi.imag**2)
            return S
        S = power(shift)
        # The lines against the same a quarter symbol rate off them, where noise reads alike and the signal has none
        present = S.max() >= settings.cpm.GATE*max(power(shift/2).max(), power(1.5*shift).max(), 1e-30)
        i = int(np.argmax(S))
        d = interp.parabolic_offset(S[i - 1], S[i], S[i + 1]) if 0 < i < len(S) - 1 else 0.0
        f = (k[i] + d)/nfft
        lo, up = self._pair(st, z, a, f)
        tau = -np.angle(up*np.conj(lo)*np.exp(-1j*st.ref))*st.sps/(2*np.pi)
        strength = float((abs(lo) + abs(up))/max(np.sum(np.abs(z)), 1e-30))
        return tau % st.sps, f, strength, present

    def _cyclic(self, st, a, b):
        """(timing in samples, None, strength) from the delayed products' cyclic mean over [a, b)"""
        y = self._filtered(st, a - st.D, b)
        total, strength = 0j, 0.0
        for (c0, c1, cm, e), (r1, rm, w) in zip(self._delayed(st, y, a - st.D), st.ref):
            v = c1*np.conj(c0)*np.exp(-1j*r1) + np.conj(cm*np.conj(c0)*np.exp(-1j*rm))
            total += w*v/max(e, 1e-30)**2
            strength = max(strength, float(abs(c1)/max(e, 1e-30)))
        return (-np.angle(total)*st.sps/(2*np.pi)) % st.sps, None, strength, True

    # ---- the stream

    @staticmethod
    def _time(st, m):
        """The sample at which symbol m starts: t = theta(t) + m sps, theta the tracked line"""
        tr = st.tr
        return (m*st.sps + tr.value - tr.rate*tr.at)/(1 - tr.rate)

    def _symbols(self, st, end, flush):
        """The samples of the symbols that start before sample `end`"""
        tr, ns = st.tr, self.ns
        if st.m is None:
            first = max(st.k - 1, 0)*st.W # (the window before the first one passed: the signal may start in it)
            st.m = int(np.ceil((first - track.at(tr, first))/st.sps - 0.25))
        hi = max(int(np.ceil((end*(1 - tr.rate) - tr.value + tr.rate*tr.at)/st.sps)), st.m)
        if flush: # the whole symbols there are
            have = st.base + len(st.buf)
            while hi > st.m and self._time(st, hi) > have + 0.5:
                hi -= 1
        if hi <= st.m:
            return np.zeros(0, np.complex64)
        t = self._time(st, st.m + np.arange((hi - st.m)*ns)/ns)
        st.m = hi
        y = interp.fractional_edge(st.buf, t - st.base, _effort.interp_taps(st.sps))
        if self.frequency:
            if st.at is None:
                st.at = t[0]
            w = 2*np.pi*st.f
            y = y*np.exp(-1j*(st.turn + w*(t - st.at)))
            last = self._time(st, hi) # where the next window's symbols begin
            st.turn, st.at = (st.turn + w*(last - st.at)) % (2*np.pi), last
        return y.astype(np.complex64)

    def step(self, x, st, meta):
        if st.base is None:
            st.base = 0
        st.buf = np.concatenate((st.buf, np.asarray(x, dtype=np.complex64)))
        margin = int(np.ceil(2*st.sps)) + st.half + R
        out = []
        while True:
            a, b = st.k*st.W, (st.k + 1)*st.W
            end = st.base + len(st.buf)
            last = b + margin > end
            if last and not (meta.flush and a < end):
                break
            b1 = min(b, end)
            if b1 - a >= 32*st.sps or (not st.tr.started and b1 - a >= 8*st.sps):
                tau, f, st.line, present = (self._lines if self.lines else self._cyclic)(st, a, b1)
                bw = self.bw if st.tr.windows >= self.ACQUIRE else max(self.bw, 0.6)
                present = present or st.tr.started # (a window of noise before the signal does not start the loop;
                # once it runs, a weak window still measures: at a low SNR many windows of signal fall under the gate)
                if present:
                    track.update(st.tr, tau, (a + b1)/2, st.sps, bw)
                if self.frequency and present:
                    st.fn += 1
                    st.f += (f/2 - st.f)*max(1/st.fn, self.smooth)
            if st.tr.started:
                # a last window also takes what lies beyond it, to the end
                out.append(self._symbols(st, end if last else b, meta.flush and last))
            st.k += 1
            if st.m is not None:
                keep = int(np.floor(self._time(st, st.m))) - R - st.half - st.D
                keep = min(keep, st.k*st.W - st.half - st.D)
            else: # (until the loop starts, the last window is kept: its symbols come out with the first that passes)
                keep = (st.k - 1)*st.W - st.half - st.D
            keep = min(max(keep - st.base, 0), len(st.buf))
            st.buf, st.base = st.buf[keep:], st.base + keep
            if last:
                break
        tr = st.tr
        meta.stream.est[self.name] = dict(
            phase=tr.value % st.sps if tr.started else None, ppm=-tr.rate*1e6 if tr.started else None,
            frequency=st.f*meta.Fs if self.frequency and st.fn else None, line=st.line, windows=tr.windows,
            latency=(st.W + margin)/meta.Fs)
        meta.op.Fs = meta.Fs/st.sps*self.ns
        meta.op.sps = self.ns
        return np.concatenate(out) if out else np.zeros(0, np.complex64)
