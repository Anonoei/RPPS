"""Squelch: detects that a signal is present, and gates the stream on it (by its power: Squelch; by an FM discriminator's
noise: NoiseSquelch)"""
from types import SimpleNamespace

import numpy as np

from .. import _strings
from ..base import Stage
from ..signal.filters.filter import FIR
from ..signal.filters.iir import RunningMean
from ..signal.filters.impl.designer import designer
from . import settings

_s = _strings.of(__name__)

class Squelch(Stage):
    """Silence the signal while it is quieter than `threshold_db` (power, dB re 1.0), with hysteresis

    The level follows a running average of the power (`alpha` of the gap a sample, from the first sample on: an IIR
    section), so a brief dip doesn't close it. It opens where the level is over the open threshold, closes where it is at
    or under the close one, and in between stays as it was: the last of those events, carried forward (no loop over the
    samples).

    `relative`: the thresholds are dB under the level the signal has had (the highest the level reached, held for
    `hold` samples and falling by e per `hold` after), not under 1.0, and the level is the power averaged over `window`
    samples centered on each: bursts of a keyed transmitter whose level is not known, the noise between them and on
    their power ramps (a ramp's low samples are mostly noise, and a frequency discriminator turns them into spikes that
    outweigh the symbols in a timing estimator) gated out. The output is the input delayed by half the window (added to
    meta.delay; at the stream's end it comes out too), so the gate sees what is after a sample as well as before it.
    """
    __slots__ = ("open_db", "close_db", "alpha", "relative", "hold", "window")
    def __init__(self, threshold_db=-40.0, hysteresis_db=3.0, alpha=0.01, relative=False, hold=1e5, window=7):
        self.open_db = threshold_db
        self.close_db = threshold_db - hysteresis_db
        self.alpha = alpha
        self.relative, self.hold = bool(relative), float(hold)
        self.window = int(window) + 1 - int(window) % 2 # (odd: centered on a sample)

    def new_state(self, meta):
        return SimpleNamespace(mean=RunningMean(self.alpha), z=None, is_open=False, ref=0.0, lines={}, mh=None, n=0,
                               avg=np.full(self.window, 1.0/self.window))

    def _reference(self, level, st):
        """The level's peak, held and decaying: max over k <= n of level[k] d^(n-k), in chunks"""
        d = np.exp(-1.0/self.hold)
        out = np.empty(len(level))
        for a in range(0, len(level), 1024):
            seg = level[a:a + 1024]
            k = np.arange(len(seg))
            scaled = np.maximum.accumulate(seg*d**(-k))*d**k
            out[a:a + 1024] = np.maximum(scaled, st.ref*d**(k + 1))
            st.ref = out[a + len(seg) - 1]
        return out

    def _relative(self, x, st, meta):
        from ..signal.filters.filter import FIR
        lag = (self.window - 1)//2
        if meta.flush: # (what the delay holds comes out)
            x = np.concatenate((x, np.zeros(lag, x.dtype)))
        power, st.mh = FIR.stream(np.abs(x).astype(np.float64)**2, st.avg, st.mh) # (centered on the sample lag back)
        ref = self._reference(power, st)
        lo, hi = 10**(self.close_db/10)*ref, 10**(self.open_db/10)*ref
        is_open = gate(power, lo, hi, st.is_open)
        if len(is_open):
            st.is_open = bool(is_open[-1])
        buf = np.concatenate((st.lines.get("x", np.zeros(lag, x.dtype)), x)) # (the delay's zeros before the first block)
        out, st.lines["x"] = buf[:len(power)], buf[len(power):]
        st.n += len(x)
        meta.delay += lag/meta.Fs
        return np.where(is_open, out, np.zeros((), out.dtype))

    def step(self, samples, st, meta):
        x = np.asarray(samples)
        if self.relative:
            return self._relative(x, st, meta)
        lo, hi = 10**(self.close_db/10), 10**(self.open_db/10)
        level, st.z = st.mean.run(np.abs(x).astype(np.float64)**2, st.z)
        is_open = gate(level, lo, hi, st.is_open)
        if len(is_open):
            st.is_open = bool(is_open[-1])
        return np.where(is_open, x, np.zeros((), x.dtype))

def gate(level, lo, hi, was_open=False):
    """Hysteresis: open where level > hi, closed where level <= lo, else as at the sample before (`was_open` before the
    first): each sample takes the last decisive one's state"""
    level = np.asarray(level)
    up, down = level > hi, level <= lo
    decisive = up | down
    last = np.maximum.accumulate(np.where(decisive, np.arange(len(level)), -1)) if len(level) else np.zeros(0, int)
    return np.where(last >= 0, up[np.maximum(last, 0)], bool(was_open))

class NoiseSquelch(Stage):
    """Silence an FM discriminator's output while it is noise: the classic FM noise squelch, block estimated

    A discriminator gives the frequency (in units of the deviation, whatever the input's level), so on noise it gives
    large wideband noise, and on a signal only what the signal's band holds. The level is the output's power above
    `cutoff` [Hz] (default `settings.squelch.CUTOFF` symbol rates: where the levels' pulses have nothing), averaged over
    `span` symbols centered on each sample. The gate opens where the level is under `threshold_db` (dB, re the deviation
    squared) and closes where it is `hysteresis_db` over it; in between it stays as it was. A sample passes where any
    level that reads it is open (the gate widened by the level's reach, the highpass's and the average's half lengths,
    either side), so the signal's first and last symbols pass; and where a symbol's level is under the closing threshold
    on both sides of it, within about the reach (past such a symbol's center by half a symbol), which cuts the noise
    beside the signal to within half a symbol of it (a few noise samples outweigh thousands of the signal's in a timing
    estimator's square law) and keeps a click within it, but for one where the carrier comes up or drops
    (`settings.squelch.CLICK`): inside a signal a sample that large is its own, in noise or off frequency. The output is the input delayed by twice the reach (added to
    meta.delay), and at the stream's end the delay comes out too. A timing estimator then sees a signal's windows and
    zeros, not the noise around it (a window half noise moves the timing for its symbols).

    Real input (the discriminator's), at any sample rate with a symbol rate (meta.sps)."""
    __slots__ = ("cutoff", "threshold_db", "hysteresis_db", "span")
    def __init__(self, cutoff=None, threshold_db=-6.0, hysteresis_db=6.0, span=None):
        self.cutoff = None if cutoff is None else float(cutoff)
        self.threshold_db, self.hysteresis_db = float(threshold_db), float(hysteresis_db)
        self.span = span

    def __str__(self):
        return "NoiseSquelch"

    def new_state(self, meta):
        if not meta.sps:
            raise ValueError(_s.noisesquelch_needs_the_symbol_rate_the())
        cutoff = self.cutoff if self.cutoff is not None else settings.squelch.CUTOFF*meta.Fs/meta.sps
        if not 0 < cutoff < meta.Fs/2:
            raise ValueError(_s.noisesquelch_the_cutoff_hz_is_not(cutoff=cutoff, meta_fs=meta.Fs))
        n = settings.squelch.TAPS
        high = designer(n, cutoff/meta.Fs, pass_zero=False, fs=1.0)
        span = settings.squelch.SPAN if self.span is None else float(self.span)
        L = max(int(round(span*meta.sps)), 1)
        L += 1 - L % 2 # (odd: the average centered on a sample)
        reach = (n - 1)//2 + (L - 1)//2 # (samples either side a level reads)
        S = max(int(round(meta.sps)), 1)
        S += 1 - S % 2
        c = (n - 1)//2 + (S - 1)//2 # (where a symbol's level is centered, behind the sample it is given at)
        D = 2*reach - c # (how far an edge's trim looks either side: within the delay)
        E = (S - 1)//2 + 1 # (and back past a good symbol's center: the first symbol's level reads the noise beside it)
        return SimpleNamespace(high=np.asarray(high, np.float64), mean=np.full(L, 1/L), widen=np.ones(2*reach + 1),
                               short=np.full(S, 1/S), near=np.ones(D + E + 1), c=c, back=D - E, sh=None, nh=None,
                               lines={}, hh=None, mh=None, wh=None, delay=2*reach, is_open=False, n=0)

    def step(self, samples, st, meta):
        x = np.asarray(samples)
        if np.iscomplexobj(x):
            raise ValueError(_s.noisesquelch_takes_a_discriminator_s_real())
        given = len(x)
        if meta.flush: # (the delay comes out at the end)
            x = np.concatenate((x, np.zeros(st.delay, x.dtype)))
        h, st.hh = FIR.stream(x.astype(np.float64), st.high, st.hh)
        level, st.mh = FIR.stream(h*h, st.mean, st.mh)
        level = 10*np.log10(np.maximum(level, 1e-30))
        # A level that reads before the stream or the zeros after it decides nothing (between the thresholds: the gate
        # stays as it was): the first ones would open it on noise, the last ones too
        k = st.n + np.arange(len(x))
        inside = lambda at: (at >= 0) & (at < st.n + given)
        level[(k < st.delay) | (k >= st.n + given)] = self.threshold_db + self.hysteresis_db/2
        closes = self.threshold_db + self.hysteresis_db
        # A symbol's level under the closing threshold: the signal's (noise's never is; none outside the stream)
        short, st.sh = FIR.stream(h*h, st.short, st.sh)
        good = (10*np.log10(np.maximum(short, 1e-30)) < closes) & inside(k - st.c)
        # and how many from E before each sample to D after it (`after`, at the sample the output gives) and from D before
        # it to E after it (`before`, D - E later)
        after, st.nh = FIR.stream(good.astype(np.float64), st.near, st.nh)
        before = self._delayed(st, "before", after, st.back)
        st.n += given
        # open under the threshold, closed at or over it plus the hysteresis: `gate` on the level's negative
        is_open = gate(-level, -(self.threshold_db + self.hysteresis_db), -self.threshold_db, st.is_open)
        if len(is_open):
            st.is_open = bool(is_open[-1])
        # a sample is let through where a level that reads it is open: the gate widened by the level's reach either side,
        # so the signal's own first and last symbols pass (a level near its edge reads the noise beside it), and trimmed
        # to the signal: noise beside it fails both (a click within it has the signal's symbols either side)
        is_open, st.wh = FIR.stream(is_open.astype(np.float64), st.widen, st.wh)
        is_open = (is_open > 0.5) & (after > 0.5) & (before > 0.5)
        out = self._delayed(st, "x", x, st.delay)
        meta.delay += st.delay/meta.Fs
        edge = np.minimum(after, before) < settings.squelch.EDGE*len(st.near) # (noise on one side of the sample)
        is_open &= (np.abs(out) < settings.squelch.CLICK) | ~edge
        return np.where(is_open, out, np.zeros((), out.dtype))

    @staticmethod
    def _delayed(st, name, x, n):
        """x, n samples later (a line kept in the state)"""
        line = st.lines.get(name)
        buf = np.concatenate((np.zeros(n, x.dtype) if line is None else line, x))
        st.lines[name] = buf[len(x):]
        return buf[:len(x)]
