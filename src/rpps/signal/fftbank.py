"""FFTBank: many channels of one capture, each at its own width and rate, from one FFT per hop

    bank = rp.signal.FFTBank(Fs, [(mid, width), ...])      # Hz from the capture's centre, Hz wide
    for blk in src(16384):
        outs = bank.step(blk.data)                        # [samples at bank.Fs_out[k]] per channel, baseband
    outs = bank.flush()                                   # the rest, the end of the stream

Overlap-save on a fixed grid from the start of the stream (so the output does not depend on how the input is cut, past
float rounding):
every `hop` input samples one FFT of `n` samples (the hop and `overlap` on each side). Each channel takes only the
bins around its centre, weighted by a smooth mask (flat to `guard` x width / 2, a raised-cosine skirt `transition` x
width wide), and an inverse FFT of n / D of them gives its samples decimated by D directly: D the largest power of two
that keeps `oversample` x width. The bin grid's rounding of the centre is put right with a phase ramp continuous across
hops, so a channel comes out at exactly `mid`. A signal_profile over twenty channels filters the capture once, where a
shift and decimation per channel (rp.signal.channelize) went over every sample once a channel.

The mask is zero phase (no delay); `n` is chosen so the skirt spans at least `min_bins` bins (its impulse response
stays inside the overlap), for the narrowest channel. `active` in `step` skips channels nobody reads any more.

`device=True` does the transforms on the GPU of `rpps._accel.device()` (the host without one), in float32: hops are
transformed `settings.fftbank.BATCH` at a time, each channel's bins of all of them at once, and the samples come back to
the host. The output is the same either way, to float precision.
"""
import numpy as np

from .. import _accel
from . import settings

def _pow2_at_least(x):
    return 1 << max(0, int(np.ceil(np.log2(max(x, 1)))))

class FFTBank:
    """Channels (mid, width) [Hz] of a capture at Fs: `step(x)` -> [baseband samples per channel]. Fs_out[k], D[k]"""

    def __init__(self, Fs, channels, oversample=4.0, guard=1.3, transition=0.2, min_bins=16, max_n=2**21, device=False):
        self.Fs = float(Fs)
        self.gpu = _accel.device() if device else None
        self.mid = np.array([float(c[0]) for c in channels])
        self.width = np.array([float(c[1]) for c in channels])
        if len(self.mid) == 0:
            raise ValueError("FFTBank: no channels")
        # Decimation: the largest power of two that keeps oversample x width (and at least 4 output samples a hop)
        self.D = [max(1, 1 << int(np.floor(np.log2(max(self.Fs/(oversample*w), 1.0))))) for w in self.width]
        need = max(min_bins*self.Fs/(transition*w) for w in self.width)
        self.n = int(min(max_n, max(_pow2_at_least(need), 8*max(self.D), 4096)))
        self.D = [min(D, self.n//8) for D in self.D]
        self.overlap = self.n//8
        self.hop = self.n - 2*self.overlap
        self.Fs_out = [self.Fs/D for D in self.D]
        self.bins, self.mask, self.k0, self.res = [], [], [], []
        for mid, width, D in zip(self.mid, self.width, self.D):
            m = self.n//D
            k0 = int(np.round(mid*self.n/self.Fs))
            off = np.fft.fftfreq(m)*m # 0..m/2-1, -m/2..-1: the bins around the centre, in IFFT order
            self.bins.append(((k0 + off).astype(np.int64)) % self.n)
            f = np.fft.fftfreq(m, D/self.Fs) + (k0*self.Fs/self.n - mid) # Each bin's offset from the channel's centre
            p = 0.5*guard*width
            s = min(p + transition*width, 0.5*self.Fs/D)
            a = np.abs(f)
            w = np.where(a <= p, 1.0, np.where(a >= s, 0.0, 0.5*(1 + np.cos(np.pi*(a - p)/max(s - p, 1e-12)))))
            self.mask.append((w*m/self.n).astype(np.complex64)) # (and the scale: n/D bins give n/D samples)
            self.k0.append(k0)
            self.res.append(mid/self.Fs - k0/self.n) # Cycles a sample the bin grid leaves to turn back
        self.buf = np.zeros(self.overlap, np.complex64) # The first hop's left overlap: before the stream, zeros
        self.start = -self.overlap # Absolute index of buf[0]
        self.seen = 0 # Input samples so far
        self.out = [0]*len(self.D) # Output samples given so far, per channel

    def __len__(self):
        return len(self.D)

    def _hops(self, segs, starts, which):
        """{channel: (hops, samples)} of the hops `segs` (hops, n) that begin at the absolute indices `starts`: one 2-D FFT, then each
        channel's bins of every hop at once. A pure function of its arguments"""
        starts = np.asarray(starts, dtype=np.int64)
        s0 = starts + self.overlap # Absolute index of the first sample each hop keeps
        which = list(which)
        turns = []
        for k in which:
            D = self.D[k]
            first, last = self.overlap//D, (self.overlap + self.hop)//D
            # The bins were taken around k0: y is x e^(-j 2 pi k0 (i - start)/n). Make it x e^(-j 2 pi mid i / Fs): a turn that is
            # linear in the sample index, so one ramp over a hop's samples and one constant a hop
            j = np.arange(last - first, dtype=np.float64)
            ramp = np.exp(-2j*np.pi*((j*D*self.res[k]) % 1.0))
            hop_turn = ((self.k0[k]*(starts % self.n)) % self.n)/self.n + ((s0*self.res[k]) % 1.0)
            turns.append((first, last - first, ramp, np.exp(-2j*np.pi*(hop_turn % 1.0))))
        if self.gpu is not None and len(segs)*self.n >= settings.fftbank.GPU_MIN:
            ys = self.gpu.fft_channels(segs, [(self.bins[k], self.mask[k].real, *t) for k, t in zip(which, turns)])
            return dict(zip(which, ys))
        X = np.fft.fft(segs, axis=1)
        outs = {}
        for k, (first, keep, ramp, turn) in zip(which, turns):
            Y = np.fft.ifft(X[:, self.bins[k]]*self.mask[k], axis=1)[:, first:first + keep]
            outs[k] = (Y*(ramp[None, :]*turn[:, None])).astype(np.complex64)
        return outs

    def _hop(self, x, which, start=None):
        """The channels `which` of one hop (`_hops` of one): {channel: samples}"""
        start = self.start if start is None else start
        return {k: y[0] for k, y in self._hops(np.asarray(x)[None, :], [start], which).items()}

    def step(self, x, active=None):
        """Samples in; [baseband samples per channel] out (empty arrays until a hop is in). active: the channels to
        compute (others give empty arrays and lose these samples)"""
        which = range(len(self.D)) if active is None else list(active)
        x = np.asarray(x, dtype=np.complex64)
        self.buf = np.concatenate((self.buf, x))
        self.seen += len(x)
        parts = {k: [] for k in which}
        hops = (len(self.buf) - self.n)//self.hop + 1 if len(self.buf) >= self.n else 0
        for first in range(0, hops, settings.fftbank.BATCH):
            h = min(settings.fftbank.BATCH, hops - first)
            segs = np.lib.stride_tricks.sliding_window_view(self.buf, self.n)[first*self.hop:(first + h - 1)*self.hop + 1:self.hop]
            for k, y in self._hops(segs, self.start + (first + np.arange(h))*self.hop, which).items():
                parts[k].append(y.reshape(-1))
        if hops:
            self.buf = self.buf[hops*self.hop:]
            self.start += hops*self.hop
        return self._gather(parts)

    def flush(self, active=None):
        """The end of the stream: the samples still held, zero padded, trimmed to the input's length"""
        which = range(len(self.D)) if active is None else list(active)
        end = self.seen
        parts = {k: [] for k in which}
        while self.start + self.overlap < end:
            seg = self.buf[:self.n]
            if len(seg) < self.n:
                seg = np.concatenate((seg, np.zeros(self.n - len(seg), np.complex64)))
            for k, y in self._hop(seg, which).items():
                parts[k].append(y)
            self.buf = self.buf[self.hop:]
            self.start += self.hop
        out = self._gather(parts)
        for k in which: # Only the outputs of samples that came in
            keep = max(0, -(-end//self.D[k]) - (self.out[k] - len(out[k])))
            self.out[k] -= len(out[k]) - min(keep, len(out[k]))
            out[k] = out[k][:keep]
        return out

    def _gather(self, parts):
        out = [np.zeros(0, np.complex64) for _ in self.D]
        for k, p in parts.items():
            if p:
                out[k] = np.concatenate(p)
                self.out[k] += len(out[k])
        return out
