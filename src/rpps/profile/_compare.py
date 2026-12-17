"""A transmission against a reference of the same signal: where the two differ (`rpps compare`)

    r = rp.profile.compare(x, ref, profile="lte/downlink", n_rb=6)
    print(r.text())

The two are aligned by their correlation and scaled by one complex gain, the median of the frames' own, so frames that
are wrong don't move it (a least-squares fit over everything would leave every frame a little wrong). Frames are then
compared one by one. With a profile whose receiver has an OFDM step, a frame is that step's frame, and a frame that
differs is taken apart into the OFDM symbols and subcarriers that do."""
import numpy as np
from . import settings
from ..errors import ConfigError
from .. import _strings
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
    errors: each frame's largest error, as a part of the reference's rms. differ: the frames over `tol`"""
    def __init__(self, x, ref, lag, gain, frame, op, tol, rest):
        self.lag, self.gain, self.frame, self.tol, self.rest = lag, gain, frame, tol, rest
        self._x, self._ref, self._op = x, ref, op
        level = float(np.sqrt(np.mean(np.abs(ref)**2))) if len(ref) else 0.0
        self.level = level or 1.0
        err = np.abs(x - gain*ref)/(self.level*(abs(gain) or 1.0))
        self.errors = np.array([err[i:i + frame].max() for i in range(0, len(err), frame)])
        self.differ = [int(i) for i in np.flatnonzero(self.errors > tol)]
        self.ok = not self.differ and not any(rest) and len(x) > 0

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
        return "\n".join(lines)

def compare(x, ref, *, profile=None, frame=None, tol=None, max_lag=None, **params):
    """Where a transmission's samples `x` differ from a reference's `ref`: a `Comparison`
    profile: a profile's name (with its `params`) or a Profile, for the frame length and the OFDM symbols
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
    most = min(len(x), len(ref)) - 1
    lag = _lag(x, ref, min(frame if max_lag is None else int(max_lag), most))
    x, ref = x[max(lag, 0):], ref[max(-lag, 0):]
    n = min(len(x), len(ref))
    rest = (len(x) - n, len(ref) - n)
    x, ref = x[:n], ref[:n]
    if op is not None and (gain := _cell_gain(x, ref, frame, op)) is not None:
        return Comparison(x, ref, lag, gain, frame, op, tol, rest)
    gains = []
    for i in range(0, n, frame):
        r = ref[i:i + frame]
        p = np.vdot(r, r).real
        if p > 0:
            gains.append(np.vdot(r, x[i:i + frame])/p)
    gains = np.array(gains)
    gain = complex(np.median(gains.real) + 1j*np.median(gains.imag)) if len(gains) else 1.0 + 0j
    return Comparison(x, ref, lag, gain, frame, op, tol, rest)
