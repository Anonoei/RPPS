"""What kind of waveform a signal is, when it isn't a single linearly modulated carrier: tones, OFDM, bursts

    w = rp.analysis.spectrum.waveform.classify(x, Fs)    # x: the signal at baseband (rp.signal.baseband / Signal.channel)
    print(w)                                    # e.g. "OFDM 15 kHz subcarriers ... LTE / NR 15 kHz, normal CP; bursts ..."

Each test is cheap and says why it holds:
  tones: nearly all the power in a few lines narrower than a few Hz (a beacon, a pilot, an unmodulated carrier; two
      tones beat, and the beat looks like a symbol rate to the cyclostationary search)
  ofdm: the cyclic prefix repeats the end of each symbol, so the signal correlates with itself at the useful symbol length
      Tu (1/subcarrier spacing), about Tcp/(Tu+Tcp) of its power; x(t)x*(t+Tu) then pulses once a symbol, at 1/(Tu+Tcp).
      Many subcarriers add up to a Gaussian (E|x|^4/E|x|^2^2 near 2), which tells OFDM from a single carrier whose frame
      repeats (a preamble and pilots correlate at the frame length too). (Tu, Tcp) names the system: `numerologies`
  chirps: the instantaneous frequency moves in straight lines: the second difference of the phase is one value (the sweep
      rate) over nearly every sample, wraps and symbol-edge jumps aside; frequency shift keying has zero, a carrier zero, noise
      and PSK random (chirp spread spectrum, radar, a sweep)
  bursts: the power switches on and off; the period of the switching (a TDD frame, a TDMA slot)
  envelope: E|x|^4/E|x|^2^2: 1 for a constant envelope (FM, FSK, CPM, a carrier), 1.3-1.7 for filtered PSK, 2 for noise
      or OFDM
"""
import functools
from typing import Any

import numpy as np

from ... import _config
from ...math.fft import fft, ifft, padded_length, zoom
from ...math.interp import parabolic_offset
from .. import settings


def numerologies():
    """(name, useful symbol us, cyclic prefix us), one a prefix length of a system (config/table/analysis/ofdm_numerologies)"""
    return _numerologies(_config.state())

@functools.lru_cache(maxsize=8)
def _numerologies(state):
    return [(name, tu, cp) for name, tu, cp in _config.table_rows("analysis/ofdm_numerologies")]

def envelope(x):
    """E|x|^4/E|x|^2^2, the envelope's kurtosis.

    1 constant envelope, about 1.3-1.7 filtered PSK, 2 Gaussian (noise, OFDM, many carriers); 0.0 for no samples or
    silence"""
    a2 = np.abs(np.asarray(x))**2
    return float(np.mean(a2**2)/max(np.mean(a2)**2, 1e-300)) if a2.size else 0.0

def autocorr(x):
    """|sum x(n+L) x*(n)| / sum |x|^2 for every lag L >= 0 (by FFT)"""
    n = len(x)
    X = fft(x, padded_length(2*n)) # (any length from 2n holds every lag)
    r = ifft(np.abs(X)**2)[:n]
    return np.abs(r)/np.real(r[0])

class Tones:
    """`tones`: lines [(Hz from the center, share of the power)], strongest first; share: of all of it, in them"""
    __slots__ = ("lines", "share", "resolution")
    def __init__(self, lines, share, resolution):
        self.lines, self.share, self.resolution = lines, share, resolution

    def __str__(self):
        if len(self.lines) == 1:
            what = f"an unmodulated carrier at {self.lines[0][0]:+.1f} Hz"
        else:
            sp = np.diff(sorted(f for f, _ in self.lines))
            what = (f"{len(self.lines)} tones at " + ", ".join(f"{f:+.1f}" for f, _ in sorted(self.lines)) + " Hz"
                    + (f" ({sp[0]:.1f} Hz apart)" if len(sp) == 1 else ""))
        return f"{what}: {self.share*100:.1f}% of the power in lines under {self.resolution*4:.1f} Hz wide"

    __repr__ = __str__

def tones(x, Fs, share=0.9, max_lines=4, width_bins=2):
    """Lines holding `share` of the power, at most `max_lines` of them, each within `width_bins` bins: Tones, or None.
    The resolution is Fs/len(x): a long stretch tells a carrier from a narrow modulated signal"""
    x = np.asarray(x, dtype=np.complex128)
    n = len(x)
    if n < 256:
        return None
    P = np.abs(fft(x*np.hanning(n)))**2
    total = P.sum()
    f = np.fft.fftfreq(n, 1/Fs)
    left, lines = P.copy(), []
    for _ in range(max_lines):
        k = int(np.argmax(left))
        idx = np.arange(k - width_bins - 1, k + width_bins + 2) % n # The Hann window spreads a line over 3 bins
        lines.append((float(f[k]), float(left[idx].sum()/total)))
        left[idx] = 0.0
        got = sum(s for _, s in lines)
        if got >= share:
            keep = [(fr, s) for fr, s in lines if s > 0.02*got]
            return Tones(keep, got, Fs/n)
        if lines[-1][1] < 0.02: # The rest is spread: not lines
            break
    return None

class OFDM:
    """`ofdm`: tu, tcp (s), strength (the correlation at Tu: about tcp/(tu+tcp) at a high SNR), ratio (over other lags),
    line (the symbol-rate line over its floor), envelope, systems [(name, misfit)] that fit, best first. comb: when the
    lag found repeats (correlating at 2x and 3x it too), it isn't the symbol but a pilot comb's period inside symbols:
    every comb-th subcarrier used, so the symbol is comb x tu (systems then fit that); None for plain OFDM"""
    __slots__ = ("tu", "tcp", "strength", "ratio", "line", "envelope", "systems", "comb")
    tu: Any; tcp: Any; strength: Any; ratio: Any; line: Any; envelope: Any; systems: Any; comb: Any
    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))

    @property
    def scs(self):
        return 1/self.tu

    def __str__(self):
        sy = f": {self.systems[0][0]}" if self.systems else ": no system in the table has these"
        if self.comb:
            return (f"OFDM pilot comb: the signal repeats every {self.tu*1e6:.2f} us within symbols, every "
                    f"{_nth(self.comb)} subcarrier of a {self.scs/self.comb/1e3:.4g} kHz grid (sync / reference symbols){sy}")
        return (f"OFDM {self.scs/1e3:.4g} kHz subcarriers (Tu {self.tu*1e6:.2f} us), CP {self.tcp*1e6:.2f} us "
                f"({self.tcp/self.tu:.3f} of Tu){sy}")

    __repr__ = __str__

def _nth(m):
    return f"{m}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(m, 'th')}"

def ofdm(x, Fs, tu_min=2e-6, tu_max=5e-3, min_ratio=8.0, min_envelope=1.8, max_samples=2**21, max_rate_line=8.0):
    """OFDM in baseband samples x at Fs: OFDM, or None (no lag stands out, no symbol period, or not Gaussian)

    tu_min/tu_max: useful symbol lengths searched. min_ratio: the correlation at Tu over the median of the other lags.
    max_rate_line: a |x|^2 line this far over its floor (rpps.sync.find_baud) is a single carrier's symbol rate"""
    x = np.asarray(x[:max_samples], dtype=np.complex128)
    x = x - x.mean()
    n = len(x)
    env = envelope(x)
    lo, hi = max(int(tu_min*Fs), 8), min(int(tu_max*Fs), n//4)
    if env < min_envelope or hi <= lo + 8:
        return None
    # A single carrier has a symbol-rate line in |x|^2 (near its bandwidth); OFDM's subcarriers have none there
    from ...sync.rate import find_baud
    if find_baud(x[:2**18], Fs)[1] >= max_rate_line:
        return None
    r = autocorr(x)
    floor = float(np.median(r[lo:hi]))
    # The band's own correlation falls from 1 at lag 0 over about 1/bandwidth, longer for a sharp edge (a signal cut by
    # the capture's band edge rings): search from where it has fallen to the floor
    near = np.nonzero(r[lo:hi] < 3*floor)[0]
    if not len(near):
        return None
    lo += int(near[0])
    k = int(np.argmax(r[lo:hi])) + lo
    peak = float(r[k])
    if peak < min_ratio*floor:
        return None
    # A prefix peak is isolated; the band shape's own correlation near zero lag falls smoothly
    side = np.concatenate((r[max(lo, int(k*0.75)):max(lo, int(k*0.9))], r[int(k*1.1):min(n, int(k*1.25))]))
    if len(side) and peak < min_ratio*np.median(side):
        return None
    a, b, c = r[k - 1], r[k], r[k + 1]
    L = k + parabolic_offset(a, b, c, peak_only=True)
    tu = L/Fs
    # The symbol period: the line of x(t) x*(t+Tu) between 1/(1.5 Tu) and 1/(1.003 Tu). Its phase is constant (the
    # carrier offset over Tu), so the line is at +-1/Ts: both sides are added
    Li = int(round(L))
    g = x[Li:]*np.conj(x[:-Li])
    m = 4*len(g)
    # (the band's bins alone, of the m-point transform: m is whatever the capture's length makes it)
    step = 1.0/(m*(1/Fs)) # (Hz a bin, as np.fft.fftfreq has it)
    k = np.arange(max(int(1/(1.5*tu)/step) - 1, 0), min(int(1/(1.003*tu)/step) + 2, (m + 1)//2))
    band = k[(k*step > 1/(1.5*tu)) & (k*step < 1/(1.003*tu))]
    if not len(band):
        return None
    up, down = np.abs(zoom(g - g.mean(), m, [band[0], -band[-1]], len(band)))
    G = up + down[::-1]
    kk = int(np.argmax(G))
    line = float(G[kk]/np.median(G))
    if line < 6:
        return None
    tcp = 1/(band[kk]*step) - tu
    # A cyclic prefix correlates at Tu only; a comb (every m-th subcarrier used) repeats m times within its symbol, and
    # correlates at 2x and 3x the lag too. Its symbol is m x the lag, and the prefix found is no prefix
    comb = None
    if 2*Li + 2 < n and r[2*Li - 2:2*Li + 3].max() > settings.waveform.COMB*peak:
        for m in range(2, 9):
            if any(abs(stu*1e-6 - m*tu)/(m*tu) < 0.01 for _, stu, _ in numerologies()):
                comb = m
                break
        else:
            comb = 0
    if comb is None and not 0.005 < tcp/tu < 0.4: # Not a prefix: a frame that repeats
        return None
    sy = []
    for name, stu, scp in numerologies():
        if comb:
            e = abs(stu*1e-6 - comb*tu)/(comb*tu)
            if e < 0.01:
                sy.append((name.split(",")[0] + f", pilots on every {_nth(comb)} subcarrier", e))
            continue
        e_tu, e_cp = abs(stu*1e-6 - tu)/tu, abs(scp*1e-6 - tcp)/tu
        if e_tu < 0.01 and e_cp < 0.012:
            sy.append((name, e_tu + e_cp))
    sy = sorted(dict(sorted(sy, key=lambda t: -t[1])).items(), key=lambda t: t[1])
    return OFDM(tu=tu, tcp=tcp, strength=peak, ratio=peak/floor, line=line, envelope=env, systems=sy,
                comb=comb if comb else None)

class Bursts:
    """`bursts`: duty (fraction of the time on), period (s, None if the switching isn't periodic), on (s a period)"""
    __slots__ = ("duty", "period", "on")
    def __init__(self, duty, period, on):
        self.duty, self.period, self.on = duty, period, on

    def __str__(self):
        per = f", every {self.period*1e3:.3f} ms ({self.on*1e3:.3f} ms on)" if self.period else ", not periodic"
        return f"bursts: on {self.duty*100:.0f}% of the time{per}"

    __repr__ = __str__

def _gate(x, Fs, smooth=2e-6, contrast=10.0):
    """The power averaged over `smooth` (32 samples at least) against the level between its floor and its top: (on, w),
    on[k] for the window x[k:k+w]; None without `contrast` between them"""
    p = np.abs(np.asarray(x))**2
    w = max(32, int(Fs*smooth)) # (at least 32 samples: in a narrow cut, a symbol's own envelope swings at 2 us)
    e = np.convolve(p, np.ones(w)/w, mode="valid")
    lo, hi = np.percentile(e, 2), np.percentile(e, 98)
    if hi < contrast*lo:
        return None
    return e > np.sqrt(lo*hi), w

def on_samples(x, Fs, smooth=2e-6, contrast=10.0):
    """The samples of x inside its bursts (a boolean mask): those every window of the smoothed power over them is on,
    so a filtered signal's dips between symbols stay in and the bursts' edges stay out. All of x when it doesn't switch"""
    g = _gate(x, Fs, smooth, contrast)
    if g is None:
        return np.ones(len(x), bool)
    on, w = g
    c = np.concatenate(([0], np.cumsum(on)))
    i = np.arange(w - 1, len(on)) # sample i is in windows i-w+1 .. i: all on
    m = np.zeros(len(x), bool)
    m[i] = c[i + 1] - c[i - w + 1] == w
    return m

def on_off(x, Fs, smooth=2e-6, contrast=10.0, min_off=0.03):
    """Whether the power switches on and off: Bursts, or None (steady, or too weak to tell). smooth: the power is averaged
    over this long, and over 32 samples at least; contrast: the on level over the off level needed (power ratio);
    min_off: the least time off. The
    period (None when the bursts are not regular enough: autocorrelation under 0.5) is found from 0.5 ms to half of
    the record"""
    g = _gate(x, Fs, smooth, contrast)
    if g is None:
        return None
    on, _w = g
    duty = float(on.mean())
    if duty > 1 - min_off:
        return None
    dec = max(1, int(Fs*10e-6)) # The pattern at 100 kS/s is enough to find a period of a millisecond or more
    o = on[:len(on)//dec*dec].reshape(-1, dec).mean(1)
    o = o - o.mean()
    fs2 = Fs/dec
    r = autocorr(o) if len(o) > 8 else np.zeros(1)
    r = r*len(r)/np.maximum(len(r) - np.arange(len(r)), 1) # Per lag over the overlap: a long lag has fewer terms to sum
    # The period: a peak past the autocorrelation's first dip (before it, the lags inside one burst, which are always
    # near 1), from 0.5 ms to half the record (two periods; at most 0.5 s: frames of a satellite TDMA network)
    lo_, hi_ = int(0.5e-3*fs2), min(len(r)//2, int(0.5*fs2))
    period = None
    if hi_ > lo_ + 2:
        d = np.diff(r[:hi_])
        dip = int(np.argmax(d > 0)) if (d > 0).any() else hi_
        start = max(lo_, dip)
        if start < hi_ - 2: # A true peak (not the range's end), the earliest within 10% of the highest (not a multiple)
            seg = r[start:hi_]
            peaks = np.flatnonzero((seg[1:-1] >= seg[:-2]) & (seg[1:-1] >= seg[2:])) + 1
            if len(peaks):
                top = seg[peaks].max()
                k = start + int(peaks[np.argmax(seg[peaks] >= 0.9*top)])
                if r[k] > 0.5:
                    period = k/fs2
    return Bursts(duty, period, duty*period if period else None)

class Chirps:
    """`rate` [Hz/s] the sweep's slope (sign: up or down), `span` [Hz] the frequency range it covers, `sweep` [s] one sweep
    (span/|rate|), `share` of the samples on the line"""
    __slots__ = ("rate", "span", "sweep", "share")
    def __init__(self, rate, span, sweep, share):
        self.rate, self.span, self.sweep, self.share = rate, span, sweep, share

    def __str__(self):
        return (f"chirps {'up' if self.rate > 0 else 'down'} at {abs(self.rate)/1e6:.3g} MHz/ms over {self.span/1e3:.4g} kHz, "
                f"a sweep {self.sweep*1e3:.4g} ms ({self.share*100:.0f}% of samples on the line)")

    __repr__ = __str__

def chirps(x, Fs, share=0.7, sweeps=4):
    """Straight-line frequency sweeps (see the module): Chirps, or None. A sweep must be shorter than a `sweeps`th of the
    record, covering 5% of the rate or more, `share` of the samples within tolerance of its slope"""
    x = np.asarray(x)
    if len(x) < 512 or np.abs(x).max() == 0:
        return None
    d1 = np.angle(x[1:]*np.conj(x[:-1])) # radians a sample
    # (averaged over m samples: the noise on one difference is large against the slope's step of a few thousandths)
    m = max(4, min(64, len(x)//2048))
    f = np.convolve(d1, np.ones(m)/m, "valid")
    step = f[m:] - f[:-m] # the frequency change over m samples
    wrap = np.abs(step) > np.pi/2 # (a sweep's end: the frequency jumps back)
    k = float(np.median(step[~wrap])/m) if (~wrap).any() else 0.0 # rad per sample^2
    if k == 0.0 or not np.isfinite(k):
        return None
    scat = 1.4826*np.median(np.abs(step[~wrap] - k*m))
    if abs(k)*m < 0.2*scat: # a slope far inside the scatter is noise (FM, 0.001 of it), not a sweep (20 dB: 1.5)
        return None
    on = np.abs(step - k*m) <= max(3*scat, 0.15*abs(k)*m)
    got = float(on.mean())
    span = float(np.percentile(f, 98) - np.percentile(f, 2))
    if got < share or span < 0.05*2*np.pi:
        return None
    sweep = span/abs(k) # samples
    if sweep > len(x)/sweeps:
        return None
    return Chirps(k*Fs*Fs/(2*np.pi), span*Fs/(2*np.pi), sweep/Fs, got)

class Waveform:
    """`classify`: tones, ofdm, chirps, bursts (each None when not), envelope (E|x|^4/E|x|^2^2)"""
    __slots__ = ("tones", "ofdm", "bursts", "envelope", "chirps")
    def __init__(self, tones=None, ofdm=None, bursts=None, envelope=None, chirps=None):
        self.tones, self.ofdm, self.bursts, self.envelope, self.chirps = tones, ofdm, bursts, envelope, chirps

    @property
    def kind(self):
        """"tones", "ofdm", "chirps", "constant envelope", or None (nothing here says what it is)"""
        if self.tones is not None:
            return "tones"
        if self.ofdm is not None:
            return "ofdm"
        if self.chirps is not None:
            return "chirps"
        if self.envelope is not None and self.envelope < 1.15:
            return "constant envelope"
        return None

    def __str__(self):
        bits = []
        if self.tones is not None:
            bits.append(str(self.tones))
        if self.ofdm is not None:
            bits.append(str(self.ofdm))
        if self.chirps is not None:
            bits.append(str(self.chirps))
        if self.kind == "constant envelope":
            bits.append(f"constant envelope (E|x|^4/E|x|^2^2 = {self.envelope:.2f}): FM, FSK or CPM, not filtered PSK")
        if self.bursts is not None:
            bits.append(str(self.bursts))
        return "; ".join(bits) if bits else f"nothing recognized (E|x|^4/E|x|^2^2 = {self.envelope:.2f})"

    __repr__ = __str__

def classify(x, Fs):
    """Tones, OFDM, bursts and the envelope of baseband samples x at Fs (see the module): a Waveform"""
    x = np.asarray(x)
    if len(x) < 256:
        return Waveform()
    t = tones(x, Fs)
    b = None if t is not None else on_off(x, Fs) # Tones beat: their envelope swings without switching off
    o = None if t is not None else ofdm(x, Fs)
    # A burst's on and off move the envelope statistic: judge it over the on part only, by the smoothed power (a
    # threshold on each sample's would drop filtered PSK's dips between symbols, and call it constant envelope)
    on = x if b is None else x[on_samples(x, Fs)]
    c = None if t is not None or o is not None else chirps(on, Fs)
    return Waveform(t, o, b, envelope(on) if len(on) > 64 else None, c)
