"""PFBank: the whole band cut into equal channels by a polyphase filter bank, any run of them put together again

    bank = rp.signal.PFBank(Fs, 2048)                  # 2048 channels Fs/2048 apart, each sampled at twice that
    span = bank.span(mid, width)                       # the channels a signal lies in (Hz from the center, Hz wide)
    join = bank.synthesis(span)                        # ... and what makes its samples of them
    for blk in src(65536):
        n, Y = bank.step(blk.data)                     # frame n on: (frames, 2048), once for every signal
        j, y = join.step(n, Y[:, span.columns])        # sample j on, at join.Fs, centered at span.center
    n, Y = bank.flush()                                # the end of the stream

The bank's work is the same whatever is taken from it, and a signal's synthesis (in another process if wanted) costs by its
own width. Output sample j is the stream's at input sample j x join.D: no delay, and the same however the input is cut.
Channels twice oversampled, with a prototype whose squared responses add to one, so a signal crossing channel edges comes
out flat and unaliased. Everything from `span.center` out to the signal's edges is passed, and its neighbors within
those channels with it: the receiver's own filter takes them off (`mid - span.center` is where the signal is in `y`).

FFTBank cuts channels of any width from one long transform: sharper, and one channel's work after another in one place.
This bank's transforms are short (they stay in the cache and spread over threads).
"""
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .. import _accel
from ..math.fft import fft, ifft
from . import settings
from .. import _strings
_s = _strings.of(__name__)

class Span(NamedTuple):
    """The channels a signal is made of: `count` from `first` (signed), put together by a `size`-point transform"""
    first: int
    count: int
    size: int

    @property
    def middle(self):
        """The channel the output is centered on"""
        return self.first + self.count//2

def channels_for(Fs, spacing):
    """The channel count (a power of two, 16 or more) of a bank of a stream at `Fs` whose channels are `spacing` Hz apart or
    a little less"""
    return max(16, 1 << int(np.ceil(np.log2(max(Fs/spacing, 1.0)))))

@lru_cache(maxsize=8)
def _cutoff(taps, beta):
    """The prototype's cutoff [channel spacings] at which neighbouring channels' squared responses add closest to one"""
    per, pad = 64, 64 # Points a channel period in time, and the zero padding that sets the frequency grid
    def ripple(fc):
        p = _shape(np.arange(taps*per)/per, taps, beta, fc)
        P2 = np.abs(np.fft.fft(p, taps*per*pad)/p.sum())**2
        step = taps*pad # Grid points a channel spacing
        total = sum(P2[(np.arange(step) - k*step) % len(P2)] for k in range(-2, 4))
        return np.max(np.abs(total - 1))
    lo, hi = 0.4, 0.8
    for _ in range(40):
        a, b = lo + (hi - lo)/3, hi - (hi - lo)/3
        lo, hi = (lo, b) if ripple(a) < ripple(b) else (a, hi)
    return 0.5*(lo + hi)

def _shape(t, taps, beta, fc):
    """The prototype at times t [channel periods], 0 to taps: a Kaiser-windowed sinc"""
    u = 2*np.asarray(t, dtype=np.float64)/taps - 1
    w = np.i0(beta*np.sqrt(np.clip(1 - u*u, 0, 1)))/np.i0(beta)
    return 2*fc*np.sinc(2*fc*(np.asarray(t) - taps/2))*w

def prototype(points, taps, beta):
    """The prototype sampled `points` times a channel period (the analysis: the channel count; a synthesis: its size), of
    unit area"""
    fc = _cutoff(int(taps), float(beta))
    p = _shape(np.arange(taps*points)/points, taps, beta, fc)
    return p*(points/p.sum())

def _fold(x, h, M, hop, rows):
    """The reference for `native.pfb_fold`: row r is sum_p h[p M + m] x[r hop + p M + m], m < M"""
    out = np.zeros((rows, M), np.complex64)
    for p in range(len(h)//M):
        view = np.lib.stride_tricks.sliding_window_view(x[p*M:], M)[:(rows - 1)*hop + 1:hop]
        out += view*h[p*M:(p + 1)*M]
    return out

def _overlap(v, h, first, blocks):
    """The reference for `native.pfb_overlap`: block b (N/2 samples) is sum_q h[q N/2 + s] v[b + Q - 1 - q][half + s], Q
    the half blocks of h and half N/2 where first + b is odd"""
    H = v.shape[1]//2
    Q = len(h)//H
    out = np.zeros((blocks, H), np.complex64)
    for parity in (0, 1):
        b = np.arange((parity - first) % 2, blocks, 2)
        for q in range(Q):
            out[b] += v[b + Q - 1 - q, parity*H:(parity + 1)*H]*h[q*H:(q + 1)*H]
    return out

class PFBank:
    """The analysis of a stream at `Fs` into `channels` (a power of two) channels Fs/channels apart, each sampled at twice
    that: `step(x)` -> (n, Y), frame n + r in Y[r], channel k (at k Fs/channels, those over half the rate the negative
    frequencies) in Y[:, k]. taps: the prototype's length in channel periods; beta: its window

    Frame n takes the input from sample n channels/2 on. The first frames are before the stream (n negative), which is
    zeros: so that the first output sample of a synthesis is whole."""
    def __init__(self, Fs, channels, taps=None, beta=None):
        M = int(channels)
        if M < 4 or M & (M - 1):
            raise ValueError(_s.pfbank_channels_a_power_of_two(channels=channels))
        self.Fs, self.M, self.hop = float(Fs), M, M//2
        self.taps = int(settings.pfbank.TAPS if taps is None else taps)
        self.beta = float(settings.pfbank.BETA if beta is None else beta)
        self.spacing = self.Fs/M
        self.h = (prototype(M, self.taps, self.beta)/M).astype(np.float32)
        self.reset()

    def reset(self):
        """A new stream: its sample 0 is the next given"""
        lead = 2*self.taps - 1 # Frames before the stream
        self.n = -lead         # The next frame
        self._buf = np.zeros(lead*self.hop, np.complex64)
        self.seen = 0

    def span(self, mid, width, guard=None, oversample=None):
        """The channels (Span) of a signal `width` Hz wide at `mid` Hz from the center, or None where they are too many to
        put together at less than the stream's rate. guard: pass this many times the width; oversample: samples out at
        least this many times the width"""
        s = settings.pfbank
        guard = s.GUARD if guard is None else guard
        oversample = s.OVERSAMPLE if oversample is None else oversample
        lo, hi = ((mid + e*0.5*guard*width)/self.spacing for e in (-1, 1))
        first, last = int(np.floor(lo + s.EDGE)), int(np.ceil(hi - s.EDGE))
        if last < first:
            first = last = int(np.round(mid/self.spacing))
        count = last - first + 1
        need = max(count + 2, oversample*width/self.spacing, 4)
        size = 1 << int(np.ceil(np.log2(need)))
        return Span(first, count, size) if size <= self.M//2 else None

    def columns(self, span):
        """The columns of Y a span's channels are in"""
        return (span.first + np.arange(span.count)) % self.M

    def synthesis(self, span):
        return PFSynthesis(self.Fs, self.M, span, self.taps, self.beta)

    def step(self, x, take=None):
        """(n, Y): the frames the samples complete, from frame n. take: a list of column arrays (`columns`): (n, [each
        one's (frames, columns)]), without the whole of Y ever held"""
        x = np.asarray(x, dtype=np.complex64)
        self.seen += len(x)
        return self._frames(np.concatenate((self._buf, x)), take)

    def flush(self, take=None):
        """The end of the stream: the frames up to the last sample's, zeros after it"""
        last = -(-self.seen//self.hop) - 1
        need = (last - self.n)*self.hop + self.taps*self.M
        pad = max(need - len(self._buf), 0)
        return self._frames(np.concatenate((self._buf, np.zeros(pad, np.complex64))), take, last - self.n + 1)

    def tail(self, x=(), take=None):
        """What `step(x)` and `flush` would give, as one, the stream going on as if not asked"""
        had = self._buf, self.n, self.seen
        n, a = self.step(x, take)
        _, b = self.flush(take)
        self._buf, self.n, self.seen = had
        return n, np.concatenate((a, b)) if take is None else [np.concatenate(p) for p in zip(a, b)]

    def _frames(self, buf, take, most=None):
        L, M, hop = self.taps*self.M, self.M, self.hop
        rows = (len(buf) - L)//hop + 1 if len(buf) >= L else 0
        rows = rows if most is None else min(rows, max(most, 0))
        n = self.n
        batch = min(rows, settings.pfbank.BATCH)
        Y = np.empty((rows if take is None else batch, M), np.complex64)
        out = None if take is None else [np.empty((rows, len(c)), np.complex64) for c in take]
        for a in range(0, rows, settings.pfbank.BATCH):
            r = min(settings.pfbank.BATCH, rows - a)
            part = buf[a*hop:(a + r - 1)*hop + L]
            if _accel.native is not None:
                z = _accel.native.pfb_fold(part, self.h, M, hop, r)
            else:
                z = _fold(part, self.h, M, hop, r)
            part = Y[a:a + r] if take is None else Y[:r]
            fft(z, axis=1, out=part)
            part[((n + a) % 2)^1::2, 1::2] *= -1 # Each channel's phase counts from the stream's sample 0: (-1)^(k frame)
            if take is not None:
                for into, columns in zip(out, take):
                    into[a:a + r] = part[:, columns]
        self._buf = buf[rows*hop:].copy()
        self.n += rows
        return n, Y if take is None else out

class PFSynthesis:
    """A span's channels put together: `step(n, Y)` (frames from n, the span's columns) -> (j, y): samples from j on, at
    `Fs` (the stream's over `D`), centered `center` Hz from the stream's center. Frames that do not follow the last start it
    over: its first samples then are 2 taps - 1 half blocks later"""
    def __init__(self, Fs, channels, span, taps, beta):
        self.span, self.taps = span, int(taps)
        N = span.size
        if N < 4 or N & (N - 1) or channels % N or span.count > N:
            raise ValueError(_s.pfsynthesis_of_channels(span=span, channels=channels))
        self.D = channels//N
        self.Fs = Fs/self.D
        self.center = span.middle*Fs/channels
        self.h = (0.5*prototype(N, self.taps, beta)).astype(np.float32)
        self._bins = (np.arange(span.count) - span.count//2) % N
        self._v, self._n = np.zeros((0, N), np.complex64), None

    def restart(self):
        """The next frames given start it over, whether they follow the last or not"""
        self._n = None

    def step(self, n, Y):
        N, H, Q = self.span.size, self.span.size//2, 2*self.taps
        rows = len(Y)
        if not rows:
            return 0, np.zeros(0, np.complex64)
        if self._n != n:
            self._v, self._n = np.zeros((0, N), np.complex64), n
        V = np.zeros((rows, N), np.complex64)
        V[:, self._bins] = Y
        v = np.concatenate((self._v, ifft(V, axis=1, norm="forward"))).astype(np.complex64, copy=False)
        first = n - len(self._v) + Q - 1 # The block the oldest Q rows give
        blocks = len(v) - Q + 1
        self._n = n + rows
        self._v = v[max(len(v) - (Q - 1), 0):].copy()
        if blocks <= 0:
            return 0, np.zeros(0, np.complex64)
        v = np.ascontiguousarray(v)
        out = (_accel.native.pfb_overlap(v, self.h, first, blocks) if _accel.native is not None
               else _overlap(v, self.h, first, blocks))
        return first*H, out.reshape(-1)
