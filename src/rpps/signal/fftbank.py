"""FFTBank: many channels of one capture, each at its own width and rate, from one FFT per hop

    bank = rp.signal.FFTBank(Fs, [(mid, width), ...])      # Hz from the capture's center, Hz wide
    for blk in src(16384):
        outs = bank.step(blk.data)                        # [samples at bank.Fs_out[k]] per channel, baseband
    outs = bank.flush()                                   # the rest, the end of the stream

Overlap-save on a fixed grid from the start of the stream (so the output does not depend on how the input is cut, past
float rounding):
every `hop` input samples one FFT of `n` samples (the hop and `overlap` on each side). Each channel takes only the
bins around its center, weighted by a smooth mask (flat to `guard` x width / 2, a raised-cosine skirt `transition` x
width wide), and an inverse FFT of n / D of them gives its samples decimated by D directly: D the largest power of two
that keeps `oversample` x width. The bin grid's rounding of the center is put right with a phase ramp continuous across
hops, so a channel comes out at exactly `mid`. Identifying twenty channels filters the capture once, where a
shift and decimation per channel (rp.signal.channelize) went over every sample once a channel.

A bank given its transform length (`n=`) can start with no channels and take them as the stream runs: `add(mid, width)`
(from `position` on, a width of `narrowest` or more), `remove(k)`, `tail(k)` (what the stream's end would give one).

The mask is zero phase (no delay); `n` is chosen so the skirt spans at least `min_bins` bins (its impulse response
stays inside the overlap), for the narrowest channel. `active` in `step` skips channels nobody reads any more.
"""
import numpy as np

from .. import _strings
from ..math.fft import fft_hops, ifft_bins
from . import settings

_s = _strings.of(__name__)

def _pow2_at_least(x):
    return 1 << max(0, int(np.ceil(np.log2(max(x, 1)))))

def _decimation(Fs, oversample, width):
    """The largest power of two that keeps oversample x width at Fs"""
    return max(1, 1 << int(np.floor(np.log2(max(float(Fs)/(oversample*width), 1.0)))))

class FFTBank:
    """Channels (mid, width) [Hz] of a capture at Fs: `step(x)` -> [baseband samples per channel]. Fs_out[k], D[k]"""

    def __init__(self, Fs, channels, oversample=4.0, guard=1.3, transition=0.2, min_bins=16, max_n=2**21, n=None):
        self.Fs = float(Fs)
        self.oversample, self.guard, self.transition, self.min_bins = oversample, guard, transition, min_bins
        channels = [(float(c[0]), float(c[1])) for c in channels]
        if n is None:
            if not channels:
                raise ValueError(_s.fftbank_no_channels_or_give_n())
            n = FFTBank.size(self.Fs, [w for _, w in channels], oversample, transition, min_bins, max_n)
        self.n = int(n)
        self.overlap = self.n//8
        self.hop = self.n - 2*self.overlap
        self.mid, self.width, self.D, self.Fs_out = [], [], [], []
        self.bins, self.mask, self.k0, self.res = [], [], [], []
        self.removed = set()
        self.buf = np.zeros(self.overlap, np.complex64) # The first hop's left overlap: before the stream, zeros
        self.start = -self.overlap # Absolute index of buf[0]
        self.seen = 0 # Input samples so far
        self._X = np.zeros((0, self.n), np.complex64) # The hops' transforms, held between calls (`_transforms`)
        self.out = [] # Output samples given so far, per channel
        for mid, width in channels:
            self.add(mid, width)

    @staticmethod
    def size(Fs, widths, oversample=4.0, transition=0.2, min_bins=16, max_n=2**21):
        """The transform length a bank of channels this wide [Hz] takes when not given one (`n`): the skirt over min_bins
        bins for the narrowest, and room for the largest decimation. A channel's samples depend on it: banks given the
        same n give the same samples for a channel, whatever else they hold"""
        need = max(min_bins*float(Fs)/(transition*w) for w in widths)
        return min(max_n, max(_pow2_at_least(need), 8*max(_decimation(Fs, oversample, w) for w in widths), 4096))

    def _decimation(self, width):
        """The largest power of two that keeps oversample x width"""
        return _decimation(self.Fs, self.oversample, width)

    @property
    def narrowest(self):
        """The narrowest width `n` holds (its skirt over min_bins bins)"""
        return self.min_bins*self.Fs/(self.transition*self.n)

    @property
    def position(self):
        """The input index the next output samples begin at: output j of a channel is at input j D"""
        return self.start + self.overlap

    def add(self, mid, width):
        """A channel more, from `position` on (its output j there is at input position + j D) -> its index. A width below
        `narrowest` has a skirt too sharp for the overlap"""
        D = min(self._decimation(width), self.n//8)
        m = self.n//D
        k0 = int(np.round(mid*self.n/self.Fs))
        off = np.fft.fftfreq(m)*m # 0..m/2-1, -m/2..-1: the bins around the center, in IFFT order
        f = np.fft.fftfreq(m, D/self.Fs) + (k0*self.Fs/self.n - mid) # Each bin's offset from the channel's centre
        p = 0.5*self.guard*width
        s = min(p + self.transition*width, 0.5*self.Fs/D)
        a = np.abs(f)
        w = np.where(a <= p, 1.0, np.where(a >= s, 0.0, 0.5*(1 + np.cos(np.pi*(a - p)/max(s - p, 1e-12)))))
        for into, value in ((self.mid, float(mid)), (self.width, float(width)), (self.D, D), (self.Fs_out, self.Fs/D),
                            (self.bins, ((k0 + off).astype(np.int64)) % self.n),
                            (self.mask, (w*m/self.n).astype(np.float32)), # (and the scale: n/D bins give n/D samples)
                            (self.k0, k0), (self.res, mid/self.Fs - k0/self.n), # (cycles a sample the grid leaves)
                            (self.out, max(self.position, 0)//D)): # (output j is at input j D, from the stream's start)
            into.append(value)
        return len(self.D) - 1

    def remove(self, k):
        """Channel k is not computed any more (the others keep their indices)"""
        self.removed.add(k)

    def _which(self, active):
        return [k for k in range(len(self.D)) if k not in self.removed] if active is None else list(active)

    def tail(self, k, x=()):
        """What `step(x)` and `flush` would give channel k, the stream going on as if not asked"""
        had = self.buf, self.start, self.seen, list(self.out)
        y = np.concatenate((self.step(x, active=[k])[k], self.flush([k])[k]))
        self.buf, self.start, self.seen, self.out = had
        return y

    def __len__(self):
        return len(self.D)

    def _keep(self, k):
        """(first, count) of the samples channel k keeps of a hop's inverse transform"""
        first = self.overlap//self.D[k]
        return first, (self.overlap + self.hop)//self.D[k] - first

    def _transforms(self, rows):
        """(rows, n) to transform the hops into: held up to settings.fftbank.HELD samples, as a new array that size every
        call is memory mapped anew every call"""
        if rows*self.n > settings.fftbank.HELD:
            return np.empty((rows, self.n), np.complex64)
        if rows > len(self._X):
            self._X = np.empty((rows, self.n), np.complex64)
        return self._X[:rows]

    def _hops(self, x, starts, out):
        """The hops of `x` that begin at the absolute indices `starts` (hop apart, the first at x[0]), into out
        {channel: (hops, `_keep` samples)}: one transform a hop, then each channel's bins of every hop"""
        starts = np.asarray(starts, dtype=np.int64)
        s0 = starts + self.overlap # Absolute index of the first sample each hop keeps
        X = fft_hops(x, self.n, self.hop, len(starts), out=self._transforms(len(starts)))
        for k, y in out.items():
            first, count = self._keep(k)
            # The bins were taken around k0: y is x e^(-j 2 pi k0 (i - start)/n). Make it x e^(-j 2 pi mid i / Fs): a turn that is
            # linear in the sample index, so one ramp over a hop's samples and one constant a hop
            j = np.arange(count, dtype=np.float64)
            ramp = np.exp(-2j*np.pi*((j*self.D[k]*self.res[k]) % 1.0)).astype(np.complex64)
            hop_turn = ((self.k0[k]*(starts % self.n)) % self.n)/self.n + ((s0*self.res[k]) % 1.0)
            turn = np.exp(-2j*np.pi*(hop_turn % 1.0)).astype(np.complex64)
            ifft_bins(X, self.bins[k], self.mask[k], first, ramp, turn, out=y)

    def step(self, x, active=None):
        """Samples in; [baseband samples per channel] out (empty arrays until a hop is in). active: the channels to
        compute (others give empty arrays and lose these samples)"""
        which = self._which(active)
        x = np.asarray(x, dtype=np.complex64)
        self.buf = np.concatenate((self.buf, x))
        self.seen += len(x)
        hops = (len(self.buf) - self.n)//self.hop + 1 if len(self.buf) >= self.n else 0
        got = {k: np.empty((hops, self._keep(k)[1]), np.complex64) for k in which}
        for first in range(0, hops, settings.fftbank.BATCH):
            h = min(settings.fftbank.BATCH, hops - first)
            hops_in = self.buf[first*self.hop:(first + h - 1)*self.hop + self.n]
            self._hops(hops_in, self.start + (first + np.arange(h))*self.hop, {k: y[first:first + h] for k, y in got.items()})
        if hops:
            self.buf = self.buf[hops*self.hop:]
            self.start += hops*self.hop
        return self._count({k: y.reshape(-1) for k, y in got.items()})

    def flush(self, active=None):
        """The end of the stream: the samples still held, zero padded, trimmed to the input's length"""
        which = self._which(active)
        end = self.seen
        parts = {k: [] for k in which}
        while self.start + self.overlap < end:
            seg = self.buf[:self.n]
            if len(seg) < self.n:
                seg = np.concatenate((seg, np.zeros(self.n - len(seg), np.complex64)))
            got = {k: np.empty((1, self._keep(k)[1]), np.complex64) for k in which}
            self._hops(np.ascontiguousarray(seg, np.complex64), [self.start], got)
            for k, y in got.items():
                parts[k].append(y[0])
            self.buf = self.buf[self.hop:]
            self.start += self.hop
        out = self._count({k: np.concatenate(p) for k, p in parts.items() if p})
        for k in which: # Only the outputs of samples that came in
            keep = max(0, -(-end//self.D[k]) - (self.out[k] - len(out[k])))
            self.out[k] -= len(out[k]) - min(keep, len(out[k]))
            out[k] = out[k][:keep]
        return out

    def _count(self, got):
        """{channel: samples} as the list `step` gives (empty for the others), counted as given"""
        out = [np.zeros(0, np.complex64) for _ in self.D]
        for k, y in got.items():
            out[k] = y
            self.out[k] += len(y)
        return out
