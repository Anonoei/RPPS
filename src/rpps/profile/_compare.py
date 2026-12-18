"""A transmission against a reference of the same signal: where the two differ (`rpps compare`)

    r = rp.profile.compare(x, ref, profile="lte/downlink", n_rb=6)
    print(r.text())

They are also compared in frequency (`r.spectrum`): the occupied bandwidth, and bands and lines in it that one has and
the other not. That needs neither alignment nor the same data.

Only the signal is compared. What a transmit or receive chain does to it is taken off first: delay, gain, phase, a
carrier offset, a sample clock offset, LO leakage. I and Q swapped is a difference, and the frames are compared with them the right way round.

The two are aligned by their correlation and scaled by one complex gain, the median of the frames' own, so frames that
are wrong don't move it (a least-squares fit over everything would leave every frame a little wrong). Frames are then
compared one by one. With a profile whose receiver has an OFDM step, a frame is that step's frame, and a frame that
differs is taken apart into the OFDM symbols and subcarriers that do."""
import numpy as np

from .. import _strings
from ..errors import ConfigError
from . import settings
from ._compare_clock import onto
from ._compare_spectrum import Spectrum

_s = _strings.of(__name__)

def _lag(x, ref, max_lag):
    """Samples `x` is late against `ref`"""
    a, b = x[:settings.compare.SEARCH], ref[:settings.compare.SEARCH]
    n = 1 << int(len(a) + len(b) - 1).bit_length()
    c = np.abs(np.fft.ifft(np.fft.fft(a, n)*np.conj(np.fft.fft(b, n))))
    lags = np.arange(-max_lag, max_lag + 1)
    v = c[lags % n]
    best = int(np.argmax(v))
    return 0 if v[max_lag] >= settings.compare.TIE*v[best] else int(lags[best])

def _carrier(x, ref, coarse, max_lag):
    """x's carrier above ref's, in cycles a sample (0 where the two are not one signal to measure it on). coarse: what
    their spectra say, to a fraction of a bin; it is measured finely from how their product turns"""
    c, B = settings.compare, 256
    best = (c.UNLIKE, None)
    for f0 in {0.0, coarse}:
        xd = x[:c.SEARCH]*np.exp(-2j*np.pi*f0*np.arange(min(len(x), c.SEARCH))) if f0 else x[:c.SEARCH]
        k = max(32768, 4*max_lag)
        lag = _lag(xd[:k], ref[:k], min(max_lag, min(len(xd), len(ref)) - 1))
        a, b = xd[max(lag, 0):], ref[max(-lag, 0):]
        n = min(len(a), len(b))//B*B
        if n < 4*B:
            continue
        a, b = a[:n].reshape(-1, B), b[:n].reshape(-1, B)
        z = (a*np.conj(b)).sum(axis=1)
        alike = np.abs(z)/np.maximum(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1), 1e-30)
        score = float(np.median(alike))
        if score > best[0]:
            best = (score, (f0, z, alike))
    if best[1] is None:
        return 0.0
    f0, z, alike = best[1]
    k = np.flatnonzero(alike > 0.5*best[0])
    pair = np.flatnonzero(np.diff(k) == 1)
    if not len(pair):
        return f0
    res = float(np.median(np.angle(z[k[pair + 1]]*np.conj(z[k[pair]]))))
    ph = np.unwrap(np.angle(z[k]*np.exp(-1j*res*k)))
    slope, at = np.polyfit(k, ph, 1)
    off = np.abs(ph - slope*k - at)
    good = off <= 5*np.median(off) + 1e-9
    if good.sum() > 2:
        slope = np.polyfit(k[good], ph[good], 1)[0]
    f = f0 + (res + slope)/(2*np.pi*B)
    return f if abs(f)*len(x) > 1e-6 else 0.0

def _turned(x, ref, turn, max_lag):
    """`turn` if x is more like ref with it taken off than as it is, else 0: a copy that has no offset is left exact"""
    if not turn:
        return 0.0
    n = min(len(x), len(ref), settings.compare.SEARCH)
    def alike(f):
        a = x[:n]*np.exp(-2j*np.pi*f*np.arange(n)) if f else x[:n]
        lag = _lag(a[:32768], ref[:32768], min(max_lag, n - 1))
        a, b = a[max(lag, 0):], ref[max(-lag, 0):n]
        m = min(len(a), len(b))//256*256
        a, b = a[:m].reshape(-1, 256), b[:m].reshape(-1, 256)
        if not len(a):
            return 0.0
        z = np.abs((a*np.conj(b)).sum(axis=1))
        return float(np.median(z/np.maximum(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1), 1e-30)))
    return turn if alike(turn) > alike(0.0) + 1e-12 else 0.0

def _ofdm(profile, params):
    """The first OFDM demodulator of a profile's receiver, or None"""
    from .profile import load
    p = load(profile, **params) if isinstance(profile, str) else profile
    for st in p.steps:
        for _, op in st.rx:
            if hasattr(op, "cp_of") and hasattr(op, "n_fft"):
                return op
    return None

def _cell_gain(x, ref, frame, op):
    """x over ref as the median of their subcarriers' ratios: most cells agree even where every frame has wrong ones"""
    N, out = op.n_fft, []
    floor = settings.compare.TOL*float(np.sqrt(np.mean(np.abs(ref)**2)))
    for f in range(0, min(len(x), settings.compare.SEARCH) - frame + 1, frame):
        at = f
        for l in range(op.frame or 1):
            cp = op.cp_of(l)
            X, R = (np.fft.fft(v[at + cp:at + cp + N])/np.sqrt(N) for v in (x, ref))
            both = np.abs(R) > 10*floor
            out.append(X[both]/R[both])
            at += cp + N
    r = np.concatenate(out) if out else np.zeros(0)
    return complex(np.median(r.real) + 1j*np.median(r.imag)) if len(r) else None

def _ranges(k):
    """Sorted integers as text: -36..-31, 4"""
    out, i = [], 0
    while i < len(k):
        j = i
        while j + 1 < len(k) and k[j + 1] == k[j] + 1:
            j += 1
        out.append(str(k[i]) if i == j else f"{k[i]}..{k[j]}")
        i = j + 1
    return ", ".join(out[:8]) + (f" and {len(out) - 8} more" if len(out) > 8 else "")

class Comparison:
    """What `compare` found. ok: every frame matches and the lengths do
    lag: samples x is late against the reference. gain: x over the reference. frame: samples a frame
    errors: each frame's largest error, as a part of the reference's rms. differ: the frames over `tol`
    spectrum: how the two differ in frequency (rpps.profile._compare_spectrum.Spectrum)"""
    def __init__(self, x, ref, lag, gain, frame, op, tol, rest, spectrum):
        self.spectrum = spectrum
        self.lag, self.gain, self.frame, self.tol, self.rest = lag, gain, frame, tol, rest
        self._x, self._ref, self._op = x, ref, op
        level = float(np.sqrt(np.mean(np.abs(ref)**2))) if len(ref) else 0.0
        self.level = level or 1.0
        err = np.abs(spectrum.in_band(x - gain*ref))/(self.level*(abs(gain) or 1.0))
        self.errors = np.array([err[i:i + frame].max() for i in range(0, len(err), frame)])
        self.differ = [int(i) for i in np.flatnonzero(self.errors > tol)]
        self.ok = not self.differ and not any(rest) and len(x) > 0 and not spectrum.conjugate

    def symbols(self, k):
        """Where frame k differs: [(OFDM symbol, [subcarriers, 0 the carrier's], subcarriers either side sends)]"""
        op = self._op
        if op is None:
            raise ValueError(_s.comparison_symbols_no_profile_with_an())
        N = op.n_fft
        x, ref = (v[k*self.frame:(k + 1)*self.frame] for v in (self._x, self._ref))
        out, at, l = [], 0, 0
        while True:
            cp = op.cp_of(l)
            if at + cp + N > len(x):
                return out
            X, R = (np.fft.fftshift(np.fft.fft(v[at + cp:at + cp + N]))/np.sqrt(N) for v in (x, ref))
            scale = self.level*(abs(self.gain) or 1.0)
            bad = np.abs(X - self.gain*R) > self.tol*scale
            if bad.any():
                sent = (np.abs(X) > self.tol*scale) | (np.abs(R) > self.tol*scale/(abs(self.gain) or 1.0))
                out.append((l, [int(i) for i in np.flatnonzero(bad) - N//2], int(sent.sum())))
            at += cp + N
            l += 1

    def text(self):
        n = len(self.errors)
        head = f"aligned at {self.lag:+d} samples, gain {abs(self.gain):.4g} at {np.degrees(np.angle(self.gain)):.1f} degrees"
        lines = [head, f"{n - len(self.differ)} of {n} frames of {self.frame} samples match" +
                 (f" (largest error {self.errors[self.errors <= self.tol].max():.1e})" if len(self.differ) < n else "")]
        for who, extra in zip(("the transmission", "the reference"), self.rest):
            if extra:
                lines.append(f"{who} has {extra} samples more than the other has for")
        for k in self.differ[:settings.compare.FRAMES]:
            line = f"frame {k} (sample {k*self.frame}): error {self.errors[k]:.3g}"
            if self._op is None:
                lines.append(line)
                continue
            found = self.symbols(k)
            lines.append(line + ("" if found else ", outside the subcarriers of its OFDM symbols (a prefix)"))
            for l, cells, sent in found[:settings.compare.SYMBOLS]:
                lines.append(f"  symbol {l}: {len(cells)} of {sent} subcarriers: {_ranges(cells)}")
            if len(found) > settings.compare.SYMBOLS:
                lines.append(f"  and {len(found) - settings.compare.SYMBOLS} more symbols")
        if len(self.differ) > settings.compare.FRAMES:
            lines.append(f"and {len(self.differ) - settings.compare.FRAMES} more frames: {_ranges(self.differ[settings.compare.FRAMES:])}")
        lines.append(self.spectrum.text())
        return "\n".join(lines)

def compare(x, ref, *, profile=None, frame=None, tol=None, max_lag=None, Fs=None, **params):
    """Where a transmission's samples `x` differ from a reference's `ref`: a `Comparison`
    profile: a profile's name (with its `params`) or a Profile, for the frame length and the OFDM symbols
    Fs: the sample rate, for frequencies in Hz (without it they are parts of the rate)
    frame: samples a frame, over the profile's. max_lag: the largest shift looked for (default: a frame)"""
    x, ref = (np.asarray(getattr(v, "data", v)).reshape(-1).astype(np.complex128) for v in (x, ref))
    tol = settings.compare.TOL if tol is None else tol
    op = None
    if profile is not None:
        op = _ofdm(profile, params)
        if op is None and frame is None:
            raise ConfigError(_s.compare_has_no_ofdm_step_that(profile=profile))
    elif params:
        raise ValueError(_s.compare_are_a_profile_s_parameters(sorted_params=sorted(params)))
    if frame is None:
        frame = sum(op.cp_of(l) + op.n_fft for l in range(op.frame or 1)) if op is not None \
            else max(1, -(-min(len(x), len(ref))//settings.compare.PIECES))
    frame = int(frame)
    if not len(x) or not len(ref):
        raise ValueError(_s.compare_has_no_samples(the_transmission_if='the transmission' if not len(x) else 'the reference'))
    spectrum = Spectrum(x, ref, Fs)
    most = min(len(x), len(ref)) - 1
    reach = min(frame if max_lag is None else int(max_lag), most)
    if spectrum.conjugate:
        x = np.conj(x)
    k = max(32768, 4*reach)
    clocked = onto(x, ref, _lag(np.abs(x[:k]), np.abs(ref[:k]), reach) if spectrum.shift else _lag(x[:k], ref[:k], reach))
    slack, valid = 0, None
    if clocked is not None and len(clocked): # (the ends it is interpolated over are not compared)
        slack = abs(len(clocked) - len(x)) + settings.compare.CLOCK_EDGE
        x = clocked
        valid = (settings.compare.CLOCK_EDGE, len(x) - settings.compare.CLOCK_EDGE) # (the ends are interpolated from too little)
    turn = _carrier(x - x.mean(), ref, spectrum.shift, reach) # (LO leakage would be noise on the measurement)
    turn = _turned(x, ref, turn, reach)
    if turn:
        x = x*np.exp(-2j*np.pi*turn*np.arange(len(x)))
    lag = _lag(x, ref, reach)
    x, ref = x[max(lag, 0):], ref[max(-lag, 0):]
    n = min(len(x), len(ref))
    rest = tuple(0 if v <= slack else v for v in (len(x) - n, len(ref) - n))
    x, ref = x[:n], ref[:n]
    gain = _cell_gain(x, ref, frame, op) if op is not None else None
    rot = np.exp(-2j*np.pi*turn*(max(lag, 0) + np.arange(n))) # (a constant on the capture, after the offset was taken off)
    if gain is None:
        gain, leak = _fit(x, ref, rot, frame)
    else:
        left = (x - gain*ref)*np.conj(rot)
        leak = _median([left[i:i + frame].mean() for i in range(0, n, frame)])
    x = x - leak*rot
    if valid is not None:
        at = max(lag, 0) + np.arange(n)
        ends = (at < valid[0]) | (at >= valid[1])
        x[ends] = (gain*ref)[ends]
    return Comparison(x, ref, lag, gain, frame, op, tol, rest, spectrum)

def _median(values):
    v = np.asarray(values)
    return complex(np.median(v.real) + 1j*np.median(v.imag)) if len(v) else 0j

def _fit(x, ref, rot, frame):
    """(x over ref, the constant x has on it besides): fitted together, as either alone takes some of the other, frame by
    frame and the median of them, so frames that are wrong move neither"""
    gains, leaks = [], []
    for i in range(0, len(x), frame):
        A = np.stack((ref[i:i + frame], rot[i:i + frame]), axis=1)
        if len(A) < 3 or not np.any(A[:, 0]):
            continue
        (g, c), *_ = np.linalg.lstsq(A, x[i:i + frame], rcond=None)
        gains.append(g)
        leaks.append(c)
    return (_median(gains), _median(leaks)) if gains else (1.0 + 0j, 0j)
