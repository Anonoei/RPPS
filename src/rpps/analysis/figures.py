"""What a signal looks like, as the numbers of the usual pictures of it: an eye, a persistence spectrum, a column's share of
ones, a sync word's correlation, bursts folded at their frame period. Nothing is drawn here: rpps.viz draws with
matplotlib, `rpps serve`'s Workbench in the browser

    from rpps.analysis import figures
    traces = figures.eye(x, sps=8)                                # [traces, samples of two symbols]
    ones, flips = figures.columns(bits, width=256)                # per column of bits laid out in rows
    at = figures.correlate(bits, figures.word("0x7e"))            # 1 where the word is, by place
    hops = figures.bursts(x, Fs)                                  # Bursts: in time, frequency and channel
    period = figures.frame_period(hops)                           # seconds after which the bursts repeat

Levels and thresholds are rpps.analysis.settings.figures'."""
from dataclasses import dataclass
from rpps._compat import StrEnum

import numpy as np

from .. import _config
from ..math.fft import autocorrelation as _acf
from . import settings
from .spectrum.waveform import autocorr as _autocorr
from .. import _strings
_s = _strings.of(__name__)

class Part(StrEnum):
    """The real value of complex samples a trace or an eye is of"""
    I = "I"
    Q = "Q"
    AMPLITUDE = "amplitude"
    PHASE = "phase"
    FREQUENCY = "frequency"

def _frequency(x, Fs):
    f = np.zeros(len(x))
    if len(x) > 1:
        f[1:] = np.angle(x[1:]*np.conj(x[:-1]))*(Fs/(2*np.pi))
        f[0] = f[1]
    return f

_PARTS = {Part.I: lambda x, Fs: np.real(x), Part.Q: lambda x, Fs: np.imag(x), Part.AMPLITUDE: lambda x, Fs: np.abs(x),
          Part.PHASE: lambda x, Fs: np.degrees(np.angle(x)), Part.FREQUENCY: _frequency}

def part(x, what, Fs=1.0):
    """One real value a sample of x: `what` a Part. A frequency is in Hz at sample rate Fs, a phase in degrees"""
    return np.asarray(_PARTS[Part(what)](np.asarray(x), Fs), np.float64)

def present(x, of=None):
    """Where samples x hold a signal, not only the noise before, between and after bursts: a bool a sample, from their
    power smoothed, against the noise's own level, so a weak burst counts beside a strong one. of: the samples x is a
    stretch of, to take the levels from (None: x itself, which of a stretch of noise alone says everywhere)"""
    s = _smooth(x)
    if not len(s):
        return np.zeros(0, bool)
    ref = s if of is None or not len(of) else _smooth(of)
    top = np.percentile(ref, 95)
    lit = ref[ref > settings.figures.SILENT*top] # (samples of exactly nothing say nothing of the noise)
    floor = np.percentile(lit, settings.figures.FLOOR) if len(lit) else 0.0
    if top < settings.figures.OVER*floor*settings.figures.OVER: # (no quiet stretches: it is signal throughout)
        return s > settings.figures.SILENT*top
    return s > max(settings.figures.OVER*floor, settings.figures.SILENT*top)

def _smooth(x):
    p = np.abs(np.asarray(x))**2
    w = min(settings.figures.SMOOTH, len(p))
    if not w:
        return p
    run = np.concatenate(([0], np.cumsum(p, dtype=np.float64)))
    lo = np.clip(np.arange(len(p)) - w//2, 0, len(p) - w)
    return (run[lo + w] - run[lo])/w

def eye(x, sps, what=None, symbols=2, most=None):
    """Stretches of `symbols` symbols of x laid over each other -> [traces, samples]. what: a Part; None: the frequency of
    a signal of constant envelope, else I. Stretches that are not all signal (before, between and after bursts) are
    left out, unless all of them are"""
    x = np.asarray(x)
    if not sps >= 2:
        raise ValueError(_s.an_eye_takes_2_samples_a(sps=sps))
    if not len(x):
        raise ValueError(_s.no_samples())
    if what is None:
        what = Part.FREQUENCY if np.iscomplexobj(x) and _constant(x) else Part.I
    y = part(x, what, sps)
    length = int(np.ceil(symbols*sps)) + 1
    count = int((len(y) - length)/(symbols*sps)) + 1
    if count < 1:
        raise ValueError(_s.fewer_samples_than_the_symbols_a(symbols=symbols))
    starts = np.arange(count)*symbols*sps
    off = np.concatenate(([0], np.cumsum(~present(x))))
    first = starts.astype(np.int64)
    silent = off[np.minimum(first + length, len(x))] - off[first]
    full = silent <= settings.figures.QUIET*length
    if full.any():
        starts = starts[full]
    t = starts[:settings.figures.TRACES if most is None else most, None] + np.arange(length)[None, :]
    return np.interp(t, np.arange(len(y)), y)

def _constant(x):
    p = np.abs(x)**2
    on = p[present(x)]
    return len(on) > 0 and float(np.mean(on**2)/np.mean(on)**2) < settings.figures.CONSTANT

def autocorrelation(x, lags=None):
    """How alike x is to itself `lag` items later, 0 to 1, for lag 0 up: of bits (as +-1, their mean taken off) or of
    complex samples. A frame's length, a repeated preamble or a cyclic prefix is a peak"""
    x = np.asarray(x)
    n = len(x)
    lags = min(n//2 if lags is None else int(lags), n)
    if n < 2 or lags < 2:
        raise ValueError(_s.too_little_to_correlate())
    if np.iscomplexobj(x):
        return _autocorr(x)[:lags]
    v = x.astype(np.float64)
    if x.dtype.kind in "bu":
        v = 1 - 2*v
    v = v - v.mean()
    r = _acf(v, lags)
    if r[0] <= 0: # (all the same)
        return np.ones(lags)
    return np.abs(r/r[0])*n/(n - np.arange(lags)) # (each lag over as many as overlap at it)

def settled(r):
    """The first lag from which an autocorrelation stays down at what it is like far out for a while: before it is the
    pulse's own shape and its tails, no repeat"""
    r = np.asarray(r, np.float64)
    far = r[len(r)//2:]
    if len(r) <= settings.figures.SETTLED:
        return 2
    high = np.concatenate(([0], np.cumsum(r > np.median(far) + (settings.figures.PEAK + 1)*np.std(far))))
    quiet = np.flatnonzero(high[settings.figures.SETTLED:] == high[:-settings.figures.SETTLED])
    return max(2, int(quiet[0])) if len(quiet) else 2

def peaks(y, most=5, first=2):
    """Where y is highest, away from its start and from each other: [index], the highest first"""
    y = np.asarray(y, np.float64).copy()
    y[:first] = -np.inf
    out = []
    apart = max(2, len(y)//200)
    if len(y) <= first:
        return out
    away = max(settings.figures.PEAK, np.sqrt(2*np.log(len(y))) + 1) # (of many lags, chance alone is further out)
    least = np.median(y[first:]) + away*np.std(y[first:])
    for _ in range(most):
        k = int(np.argmax(y))
        if y[k] < least:
            break
        out.append(k)
        y[max(0, k - apart):k + apart + 1] = -np.inf
    return out

def word(spec):
    """The bits of a word to look for: "0101 1100", "0x7e" (most significant bit first), or a sequence definition's name
    ("word/p25_fs")"""
    text = str(spec).strip()
    bare = text.replace(" ", "").replace("_", "")
    if bare.lower().startswith("0x"):
        try:
            return np.array([int(b) for c in bare[2:] for b in format(int(c, 16), "04b")], np.uint8)
        except ValueError:
            raise ValueError(_s.hex_digits_after_0x(text=text)) from None
    if bare and not set(bare) - {"0", "1"}:
        return np.array([int(c) for c in bare], np.uint8)
    name = text.removeprefix("sequence/")
    if name and _config.find("sequence", name) is not None:
        bits = getattr(_config.load("sequence", name), "bits", None)
        if bits is not None and not callable(bits):
            return np.asarray(bits, np.uint8).reshape(-1)
    raise ValueError(_s.bits_as_0_and_1_0x(text=text))

def correlate(x, bits):
    """How well the word `bits` matches x at each place, 0 to 1 (1: it is there, or its inverse is). x: bits, or symbols
    taken against the word as +-1"""
    x, w = np.asarray(x), 1.0 - 2.0*np.asarray(bits, np.float64)
    if len(w) < 2 or len(x) < len(w):
        raise ValueError(_s.a_word_of_2_bits_or(len_x=len(x)))
    v = 1.0 - 2.0*x if x.dtype.kind in "bu" else x
    n = 1 << int(np.ceil(np.log2(len(v) + len(w))))
    c = np.fft.ifft(np.fft.fft(v, n)*np.conj(np.fft.fft(w, n)))[:len(v) - len(w) + 1]
    energy = np.concatenate(([0], np.cumsum(np.abs(v)**2)))
    size = np.sqrt((energy[len(w):] - energy[:-len(w)])*len(w))
    return np.abs(c)/np.maximum(size, 1e-30)

def columns(bits, width):
    """Bits laid out in rows of `width`: (the share of ones in each column, the share of rows in which it differs from
    the row before). A constant field is at 0 or 1 and never changes, a counter's low bit always does, scrambled or coded
    data is at a half of both"""
    bits = np.asarray(bits, np.uint8).reshape(-1)
    width = int(width)
    rows = len(bits)//width if width > 0 else 0
    if rows < 2:
        raise ValueError(_s.fewer_than_two_rows_of_bits(width=width))
    m = bits[:rows*width].reshape(rows, width)
    return m.mean(axis=0), (m[1:] != m[:-1]).mean(axis=0)

def _nearest(x, p):
    """The index of the point of p nearest each of x, in stretches: symbols times points at once would be gigabytes"""
    out = np.empty(len(x), np.intp)
    step = max(1, settings.figures.AT_ONCE//len(p))
    for a in range(0, len(x), step):
        out[a:a + step] = np.argmin(np.abs(x[a:a + step, None] - p[None, :]), axis=1)
    return out

def evm(symbols, points):
    """How far each symbol is from the nearest of the constellation's points, in percent of its rms: the points are
    scaled to the symbols' own level"""
    x, p = np.asarray(symbols, np.complex128).ravel(), np.asarray(points, np.complex128).ravel()
    if not len(x) or not len(p):
        raise ValueError(_s.no_symbols_or_no_points_to())
    p = p*np.sqrt(np.mean(np.abs(x)**2)/max(np.mean(np.abs(p)**2), 1e-30))
    for _ in range(2): # (once more, with the gain that fits the decisions: noise is in the first level)
        near = p[_nearest(x, p)]
        p = p*(np.real(np.vdot(near, x))/max(np.real(np.vdot(near, near)), 1e-30))
    near = p[_nearest(x, p)]
    return 100*np.abs(x - near)/np.sqrt(np.mean(np.abs(p)**2))

def persistence(x, nfft=512, levels=160):
    """How often the spectrum of x passes each frequency and level: {"share": [levels, nfft] of the frames, the lowest
    level first, "lo", "hi": dB of its edges, "mean", "max": dB a bin, "frames"}"""
    x = np.asarray(x, np.complex64)
    hop = nfft//2
    frames = (len(x) - nfft)//hop + 1
    if frames < 2:
        raise ValueError(_s.fewer_samples_than_two_frames_of(nfft=nfft))
    frames = min(frames, settings.figures.FRAMES)
    at = np.arange(frames)[:, None]*hop + np.arange(nfft)[None, :]
    win = np.hanning(nfft).astype(np.float32)
    P = np.abs(np.fft.fftshift(np.fft.fft(x[at]*win, axis=1), axes=1))**2/np.sum(win**2)
    db = 10*np.log10(P + 1e-20)
    hi = float(db.max()) + 3
    lo = max(float(np.percentile(db, 2)) - 3, hi - settings.figures.RANGE)
    cell = np.clip(((db - lo)*(levels/(hi - lo))).astype(int), 0, levels - 1)
    count = np.bincount((cell*nfft + np.arange(nfft)[None, :]).ravel(), minlength=levels*nfft).reshape(levels, nfft)
    return {"share": count/frames, "lo": lo, "hi": hi, "mean": 10*np.log10(P.mean(axis=0) + 1e-20), "max": db.max(axis=0), "frames": frames}

class Law(StrEnum):
    """What is done to samples before the spectrum that shows their lines"""
    ENVELOPE = "envelope"
    SQUARED = "squared"
    FOURTH = "fourth power"

_LAWS = {Law.ENVELOPE: lambda x: np.abs(x)**2, Law.SQUARED: lambda x: x*x, Law.FOURTH: lambda x: (x*x)**2}

def lines(x, Fs, law=Law.ENVELOPE):
    """The spectrum of x after `law`, where a signal's cyclic features stand out as lines: the envelope's at the symbol
    rate, the square's at twice the carrier offset of BPSK, the fourth power's at four times that of QPSK ->
    (Hz a bin, dB, [Hz of the strongest lines])"""
    x = np.asarray(x, np.complex128)[:settings.figures.LONGEST]
    if len(x) < 256:
        raise ValueError(_s.fewer_than_256_samples())
    y = _LAWS[Law(law)](x)
    y = y - y.mean()
    n = 1 << (len(y).bit_length() - 1)
    P = np.abs(np.fft.fftshift(np.fft.fft(y[:n]*np.hanning(n))))**2
    f = np.fft.fftshift(np.fft.fftfreq(n, 1/Fs))
    db = 10*np.log10(P + 1e-30)
    look = db.copy()
    if Law(law) is Law.ENVELOPE: # (a real signal's: one side says it all, and what is near 0 is its power's own shape)
        look[f < Fs*settings.figures.NEAR_DC] = -np.inf
    look -= _floor(db) # (over what is about it: a signal's own envelope has a hump)
    found = []
    for _ in range(3):
        k = int(np.argmax(look))
        if not np.isfinite(look[k]) or look[k] < settings.figures.LINE_DB:
            break
        found.append(float(f[k]))
        look[max(0, k - n//256):k + n//256 + 1] = -np.inf
    return f, db, found

def _floor(db):
    """The median level about each bin"""
    n = len(db)
    size = max(n//settings.figures.FLOORS, 1)
    whole = n//size*size
    m = np.median(db[:whole].reshape(-1, size), axis=1)
    return np.interp(np.arange(n), np.arange(len(m))*size + (size - 1)/2, m)

def resource_grid(x, nfft, cp=None, offset=None):
    """The cells of an OFDM signal: (power [symbols, subcarriers] with the carrier at 0 in the middle, cp, offset of the
    first symbol). cp: samples of cyclic prefix (None: nfft/8); offset: where a symbol starts (None: where the prefixes
    repeat what ends their symbols best)"""
    x = np.asarray(x, np.complex64)
    nfft = int(nfft)
    cp = nfft//8 if cp is None else int(cp)
    step = nfft + cp
    if nfft < 8 or cp < 0 or len(x) < 2*step:
        raise ValueError(_s.an_fft_of_8_or_more(step=step))
    if offset is None:
        offset = 0
        if cp:
            same = x[:-nfft]*np.conj(x[nfft:])
            run = np.cumsum(np.concatenate(([0], same)))
            c = np.abs(run[cp:] - run[:-cp])
            whole = len(c)//step*step
            if whole:
                offset = int(np.argmax(c[:whole].reshape(-1, step).sum(axis=0)))
    count = min((len(x) - offset)//step, settings.figures.SYMBOLS)
    at = offset + cp + np.arange(count)[:, None]*step + np.arange(nfft)[None, :]
    return np.abs(np.fft.fftshift(np.fft.fft(x[at], axis=1), axes=1))**2, cp, int(offset)

# ---- bursts

@dataclass
class Bursts:
    """Bursts in time and frequency, one value each in t0, t1 [s], freq [Hz from the center], width [Hz], snr [dB] and
    channel (from 0, the lowest frequency); centers: a channel's frequency [Hz]; seconds: the time looked through"""
    t0: np.ndarray
    t1: np.ndarray
    freq: np.ndarray
    width: np.ndarray
    snr: np.ndarray
    channel: np.ndarray
    centers: np.ndarray
    seconds: float

    def __len__(self):
        return len(self.t0)

    def duty(self):
        """The share of the time each channel has a burst on it"""
        on = np.bincount(self.channel, weights=self.t1 - self.t0, minlength=len(self.centers))
        return on/max(self.seconds, 1e-30)

def channels(freq, width):
    """(channel of each burst, the channels' frequencies): bursts nearer each other than half a usual burst's width are
    on one channel"""
    freq = np.asarray(freq, np.float64)
    if not len(freq):
        return np.zeros(0, int), np.zeros(0)
    order = np.argsort(freq)
    new = np.concatenate(([False], np.diff(freq[order]) > max(float(np.median(width))*settings.figures.CHANNEL, 1e-9)))
    of = np.empty(len(freq), int)
    of[order] = np.cumsum(new)
    return of, np.array([np.median(freq[of == k]) for k in range(of.max() + 1)])

def bursts(x, Fs):
    """The bursts of samples x (rpps.analysis.burst.find, without what it marks as a band edge's or a strong burst's
    splatter; those it marks as at the center are kept: a signal cut out of a capture is at the center) as Bursts"""
    from .burst import find
    from .burst.inventory import CENTRE
    inv = find(np.asarray(x, np.complex64), Fs=Fs)
    inv = inv.close_gaps(settings.figures.JOIN)
    inv = inv[np.isin(inv.artifact, (0, CENTRE))]
    of, centers = channels(inv.freq, inv.width)
    return Bursts(*(np.asarray(getattr(inv, k), np.float64) for k in ("t0", "t1", "freq", "width", "snr")), of, centers, len(x)/Fs)

def frame_period(b):
    """Seconds after which Bursts `b` repeat (a TDMA frame, a hop cycle, a beacon's interval), or None: the shortest lag
    at which their starts, by channel, line up nearly as well as at any"""
    if len(b) < 4 or b.seconds <= 0:
        return None
    n = settings.figures.BINS
    dt = b.seconds/n
    act = np.zeros((len(b.centers), n))
    for c, a, z in zip(b.channel, b.t0, b.t1):
        i = min(int(a/dt), n - 1)
        act[c, i:max(i + 1, min(int(np.ceil(z/dt)), n))] = 1
    act -= act.mean(axis=1, keepdims=True)
    size = 2*n
    r = np.fft.irfft((np.abs(np.fft.rfft(act, size, axis=1))**2).sum(axis=0), size)[:n//2]
    if r[0] <= 0:
        return None
    r = r/r[0]*n/(n - np.arange(n//2))
    first = int(np.argmax(r < settings.figures.APART)) # (past the bursts' own length)
    if not first or first >= len(r) - 1:
        return None
    best = r[first:].max()
    if best < settings.figures.REPEATS:
        return None
    near = np.flatnonzero((r[first:] >= settings.figures.NEARLY*best)) + first
    k = int(near[0])
    while k + 1 < len(r) and r[k + 1] > r[k]:
        k += 1
    a, m, z = r[k - 1], r[k], r[min(k + 1, len(r) - 1)]
    bend = a - 2*m + z
    return float((k + (0.5*(a - z)/bend if bend < 0 else 0))*dt)

# ---- symbols held against their constellation

def decide(symbols, points):
    """The nearest of the constellation's points to each symbol (its index), the points scaled to the symbols' level"""
    x, p = np.asarray(symbols, np.complex128).ravel(), np.asarray(points, np.complex128).ravel()
    if not len(x) or not len(p):
        raise ValueError(_s.no_symbols_or_no_points_to())
    p = p*np.sqrt(np.mean(np.abs(x)**2)/max(np.mean(np.abs(p)**2), 1e-30))
    return _nearest(x, p)

def impulse(symbols, points, before=8, after=24):
    """The channel the symbols came through, by least squares against their own decisions: (delays in symbols, dB
    under the main path). An echo is a second peak at its delay; decisions that are mostly wrong give nothing of use"""
    x = np.asarray(symbols, np.complex128).ravel()[:settings.figures.LONGEST]
    span = before + after + 1
    if len(x) < 8*span:
        raise ValueError(_s.symbols_an_impulse_response_of_takes(len_x=len(x), span=span, span_2=8 * span))
    p = np.asarray(points, np.complex128).ravel()
    d = p[decide(x, p)]
    rows = np.lib.stride_tricks.sliding_window_view(d, span)[:, ::-1]
    h = np.linalg.lstsq(rows, x[after:after + len(rows)], rcond=None)[0]
    mag = np.abs(h)
    return np.arange(-before, after + 1) - (int(np.argmax(mag)) - before), 20*np.log10(np.maximum(mag/max(mag.max(), 1e-30), 1e-6))
