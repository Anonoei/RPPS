from types import SimpleNamespace

import numpy as np

from ... import _accel
from ...base import Stage
from .. import track
from ...math.interp import peak

class MPower(Stage):
    """Carrier frequency and phase of M-fold symmetric symbols by the M-th power, block estimation tracked across windows

        symbols = timed + rp.sync.phase.MPower(order=4, offset=np.pi)     # QPSK at 45 degrees: its points^4 are -1

    First class (rpps.sync). Windows sit at absolute stream positions, `window` seconds (at least
    `min_symbols`). The first window that shows the carrier acquires it: the FFT of y^M (zero padded) gives the
    frequency, |f| < 1/(2M) cycles per symbol, and the phase at its centre. After that each window measures the
    residual phase of y turned back by the tracked line, (angle(sum u^M) - offset) / M with u = y e^{-j phase} / |y|, and a block-rate
    loop (rpps.sync.track) carries phase and frequency on, so the correction is a line per symbol, with no staircase and no
    slips while the drift stays inside the loop. A window whose M-th power line is weaker than `gate` (its SNR: noise
    alone is about 1) is skipped; after `relock` of those in a row the carrier is acquired again from the FFT, its phase on
    the branch (of the M) nearest the line held till then, so the correction carries on without a jump. Acquiring
    wants `gate` more than the best of the FFT's N frequencies reaches on noise, sqrt(2 ln N): at an Es/N0 where the M-th
    power is lost in noise (DVB-S2 under 0 dB with M = 8) nothing is acquired and the symbols pass, for a preamble and
    pilots to take the phase. acquire: a line one window can't show is tried on the last `acquire` symbols together,
    once every that many windows (fixed positions): DVB-S2 at 8 dB under M = 8 wants about 8000. Tracking does the
    same: a window under the gate holds the line, and the last `acquire` symbols are measured together at those
    positions, so a carrier a window can't show is still tracked (each long measurement is one update; only a long one
    missing counts towards `relock`) rather than acquired again and again.

    Block based: once the loop has settled (4 windows), windows go in groups of `group` at fixed stream positions, each
    measured against the line held at its group's start, so a group is one batch of work and any block cut gives the same
    symbols. `gpu`: the measurements, the acquisitions (a batch of the windows held) and the turning back on the GPU of
    `rpps._accel.gpu()` (the host without one).

    The phase is known modulo 2 pi / M: a preamble, a differential code or a polarity search takes the rest. order: M (a
    profile may change it with the modulation, live). offset: the angle of the constellation's mean point^M (0 for BPSK,
    8PSK, and DVB-S2's pi/2-BPSK under M = 8; pi for QPSK at 45 degrees under M = 4).
    Until it acquires, symbols pass unchanged. Estimates in stream.est[name]: frequency (cycles per symbol), phase, SNR,
    latency (seconds)."""
    CONTROLS = {"order": "live"}


    def __init__(self, order=4, offset=0.0, window=1e-3, min_symbols=1024, bw=0.25, gate=3.0, relock=4, name="carrier",
                 acquire=16384, group=16, gpu=False):
        self.order, self.offset, self.window, self.min_symbols = int(order), float(offset), window, min_symbols
        self.bw, self.gate, self.relock, self.name = bw, gate, relock, name
        self.acquire, self.group, self.use_gpu = int(acquire), max(1, int(group)), bool(gpu)

    def __str__(self):
        return f"MPower({self.order})"

    def control(self, order=None):
        if order is not None:
            self.order = int(order)

    def pos_rate(self, decode):
        return 1.0

    def new_state(self, meta):
        return SimpleNamespace(buf=np.zeros(0, np.complex64), base=None, k=None, W=None, tr=track.new(), snr=0.0, snap=None, gidx=None)

    ACQUIRE = 4 # Windows the loop runs wide (bandwidth 0.6) and measures one at a time while it pulls in
    BATCH = 32 # Windows a device acquisition takes together

    @staticmethod
    def _size(n):
        """The bins of the acquisition FFT of n symbols"""
        return 4*(1 << int(np.ceil(np.log2(max(n, 2)))))

    def _found(self, st, spans, gpu, held):
        """(frequency in cycles per symbol, sum z, sum |z|) of an acquisition over each span (a, b) of stream positions"""
        M = self.order
        out = [None]*len(spans)
        if gpu is None:
            for i, (a, b) in enumerate(spans):
                z = _power(_unit(st.buf[a - st.base:b - st.base].astype(np.complex128)), M)
                N = self._size(len(z))
                k, d = peak(np.abs(np.fft.fft(z, N)), circular=True, log=False)
                f = (((k + d)/N + 0.5) % 1.0 - 0.5)/M
                s = np.sum(z*np.exp(-2j*np.pi*M*f*(np.arange(a, b) - (a + b)/2)))
                out[i] = (f, s, float(np.sum(np.abs(z))))
            return out
        sizes = {}
        for i, (a, b) in enumerate(spans):
            sizes.setdefault(self._size(b - a), []).append(i)
        for N, which in sizes.items():
            start = np.array([spans[i][0] - st.base for i in which], np.int64)
            count = np.array([spans[i][1] - spans[i][0] for i in which], np.int64)
            f = np.empty(len(which))
            for n, (k, before, at, after) in enumerate(gpu.acquire_peaks(held, start, count, M, N).astype(np.float64)):
                den = before - 2*at + after
                d = float(np.clip(0.5*(before - after)/den, -0.5, 0.5)) if den < 0 else 0.0
                f[n] = (((k + d)/N + 0.5) % 1.0 - 0.5)/M
            s, mag = gpu.power_sums(held, start, count, -f*count/2, f, M)
            for n, i in enumerate(which):
                out[i] = (float(f[n]), s[n], float(mag[n]))
        return out

    def _take(self, st, found, a, b):
        """Take an acquisition over [a, b) when its line stood out (the tracker set)"""
        M, tr = self.order, st.tr
        f, s, mag = found
        c = (a + b)/2
        st.snr = float(np.abs(s)/max(mag, 1e-30)*np.sqrt(b - a))
        # The best of N frequencies: noise alone reaches about sqrt(2 ln N) there, so acquiring wants more
        if st.snr < self.gate + np.sqrt(2*np.log(self._size(b - a))):
            return False
        ph = (np.angle(s) - self.offset)/M
        if tr.started: # Acquired again: on the 2 pi / M branch nearest the line it held (no jump a frame can't follow)
            want = track.at(tr, c)
            ph = want + track.wrap(ph - want, 2*np.pi/M)
        tr.started = False
        track.update(tr, ph, c, rate=2*np.pi*f)
        st.snap, st.gidx = None, None
        return True

    def _sums(self, st, spans, line, gpu, held):
        """(sum z, sum |z|) of each span (a, b) turned back by the line `line`"""
        phi = [track.at(line, a) for a, _ in spans]
        if gpu is not None:
            s, mag = gpu.power_sums(held, np.array([a - st.base for a, _ in spans], np.int64),
                                    np.array([b - a for a, b in spans], np.int64), np.array(phi)/(2*np.pi),
                                    np.full(len(spans), line.rate/(2*np.pi)), self.order)
            return list(zip(s, mag))
        return [_measure(st.buf[a - st.base:b - st.base], p, line.rate, self.order) for (a, b), p in zip(spans, phi)]

    def _long(self, st, b, group):
        """The start of the long measurement ending at b, None when b is not where one is made"""
        if group > 1 and ((b - 1)//st.W + 1) % group == 0 and b - st.base >= group*st.W:
            return b - group*st.W
        return None

    def _acquiring(self, st, wins, group, gpu, held, done):
        """Try to acquire on the windows of `wins` in turn, until one does: how many were used"""
        batch = []
        for a, e in wins[:1 if gpu is None else self.BATCH]:
            if e - a < 8:
                break
            batch.append((a, e))
        found = self._found(st, batch, gpu, held)
        long = {e: (self._long(st, e, group), e) for _, e in batch if self._long(st, e, group) is not None}
        longs = None
        if gpu is not None and long:
            longs = dict(zip(long, self._found(st, list(long.values()), gpu, held)))
        for n, ((a, e), f) in enumerate(zip(batch, found)):
            ok = self._take(st, f, a, e)
            if not ok and e in long:
                ok = self._take(st, self._found(st, [long[e]], gpu, held)[0] if longs is None else longs[e], *long[e])
            done(a, e)
            if ok:
                return n + 1
        return len(batch)

    def step(self, x, st, meta):
        M = self.order
        W = max(int(round(self.window*meta.Fs)), int(self.min_symbols))
        group = max(1, -(-self.acquire//W)) # windows a long acquisition takes together
        wins = [(a0, b) for a0, b, _ in track.windows(st, x, meta, W)]
        gpu = _accel.gpu() if self.use_gpu and wins else None
        held = None if gpu is None else gpu.hold(st.buf)
        lines = [] # each window's correction: (a0, b, phase at a0, rate), zeros before it acquires
        tr = st.tr

        def done(a0, b):
            lines.append((a0, b, track.at(tr, a0), tr.rate) if tr.started else (a0, b, 0.0, 0.0))

        i = 0
        while i < len(wins):
            a0, b = wins[i]
            if b - a0 < 8:
                done(a0, b)
                i += 1
                continue
            if not tr.started or tr.missed >= self.relock:
                i += self._acquiring(st, wins[i:], group, gpu, held, done)
                continue
            # A run of one group's windows, against the line held at the group's start (one at a time until settled)
            g = (a0//st.W)//self.group if tr.windows >= self.ACQUIRE else None
            if g is None or st.gidx != g or st.snap is None:
                st.snap, st.gidx = SimpleNamespace(**vars(tr)), g
            run = [wins[i]]
            while g is not None and i + len(run) < len(wins):
                a, e = wins[i + len(run)]
                if (a//st.W)//self.group != g or e - a < 8:
                    break
                run.append((a, e))
            snap = st.snap
            for (a, e), (s, mag) in zip(run, self._sums(st, run, snap, gpu, held)):
                c = (a + e)/2
                st.snr = float(np.abs(s)/max(mag, 1e-30)*np.sqrt(e - a))
                if st.snr >= self.gate:
                    self._update(st, s, snap, c, self.bw if tr.windows >= self.ACQUIRE else max(self.bw, 0.6))
                elif group > 1:
                    # Under the gate a window at a time: the line held, and measured on the last `group` windows
                    # together at fixed positions (as it acquired); only those missing count towards acquiring again
                    lo = self._long(st, e, group)
                    if lo is not None:
                        line = SimpleNamespace(**vars(tr))
                        (s, mag), = self._sums(st, [(lo, e)], line, gpu, held)
                        st.snr = float(np.abs(s)/max(mag, 1e-30)*np.sqrt(e - lo))
                        if st.snr >= self.gate:
                            self._update(st, s, line, (lo + e)/2, self.bw)
                        else:
                            track.miss(tr, c)
                else:
                    track.miss(tr, c)
                done(a, e)
                i += 1
                if tr.missed >= self.relock: # (the rest are acquired again)
                    break
        out = self._turn(st, lines, gpu, held)
        track.keep(st, (st.k - group + 1)*st.W) # (the windows a long acquisition takes with the next)
        W, tr = st.W, st.tr
        meta.stream.est[self.name] = dict(frequency=tr.rate/(2*np.pi) if tr.started else None,
                                          phase=float(tr.value % (2*np.pi/M)) if tr.started else None, snr=st.snr,
                                          windows=tr.windows, missed=tr.missed, latency=W/meta.Fs)
        return out

    def _update(self, st, s, line, c, bw):
        """The loop's update from a measurement s taken against `line`, centred at c"""
        M = self.order
        e = track.wrap((np.angle(s) - self.offset)/M, 2*np.pi/M)
        track.update(st.tr, track.at(line, c) + e, c, 2*np.pi/M, bw)

    def _turn(self, st, lines, gpu, held):
        """Every window's symbols turned back by its line"""
        if not lines:
            return np.zeros(0, np.complex64)
        if gpu is not None:
            return gpu.turn_back(held, np.array([a - st.base for a, _, _, _ in lines], np.int64),
                                 np.array([b - a for a, b, _, _ in lines], np.int64),
                                 np.array([p for _, _, p, _ in lines])/(2*np.pi),
                                 np.array([r for _, _, _, r in lines])/(2*np.pi))
        return np.concatenate([_turn_back(st.buf[a - st.base:b - st.base], p, r) if p or r else
                               st.buf[a - st.base:b - st.base].astype(np.complex64) for a, b, p, r in lines])

def _measure(seg, phi0, rate, M):
    """(sum z, sum |z|) of z = unit(seg turned back by the phase line)^M: a window's measurement (one C++ call, or numpy)"""
    if _accel.native is not None:
        return _accel.native.mth_power_sum(seg, phi0, rate, M)
    z = _power(_unit(seg*track.line_phasor(phi0, rate, len(seg))), M)
    return np.sum(z), float(np.sum(np.abs(z)))

def _turn_back(seg, phi0, rate):
    """seg turned back by the phase line, single precision"""
    if _accel.native is not None:
        return _accel.native.rotate_line(seg, phi0, rate)
    return (seg*track.line_phasor(phi0, rate, len(seg))).astype(np.complex64)

def _unit(y):
    """y with its magnitudes taken off: the phase alone goes into the M-th power (Viterbi & Viterbi with no amplitude
    weight), so a few large noise samples can't make a line, and noise alone gives |sum z| / sqrt(n) about 1"""
    return y/np.maximum(np.abs(y), 1e-30) # (a zero stays zero)

def _power(u, M):
    """u**M for an integer M, by squaring: a complex power is several times slower than the multiplications"""
    out, base = None, u
    while M:
        if M & 1:
            out = base if out is None else out*base
        M >>= 1
        if M:
            base = base*base
    return out if out is not None else np.ones_like(u)

def offset_of(constellation, order):
    """The angle of a constellation's mean point^M: what MPower takes off as `offset`"""
    pts = np.asarray(constellation.points)
    return float(np.angle(np.mean(pts**order)))
