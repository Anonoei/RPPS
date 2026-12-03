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

    The phase is known modulo 2 pi / M: a preamble, a differential code or a polarity search takes the rest. order: M (a
    profile may change it with the modulation, live). offset: the angle of the constellation's mean point^M (0 for BPSK,
    8PSK, and DVB-S2's pi/2-BPSK under M = 8; pi for QPSK at 45 degrees under M = 4).
    Until it acquires, symbols pass unchanged. Estimates in stream.est[name]: frequency (cycles per symbol), phase, SNR,
    latency (seconds)."""
    CONTROLS = {"order": "live"}


    def __init__(self, order=4, offset=0.0, window=1e-3, min_symbols=1024, bw=0.25, gate=3.0, relock=4, name="carrier",
                 acquire=16384):
        self.order, self.offset, self.window, self.min_symbols = int(order), float(offset), window, min_symbols
        self.bw, self.gate, self.relock, self.name = bw, gate, relock, name
        self.acquire = int(acquire)

    def __str__(self):
        return f"MPower({self.order})"

    def control(self, order=None):
        if order is not None:
            self.order = int(order)

    def pos_rate(self, decode):
        return 1.0

    def new_state(self, meta):
        return SimpleNamespace(buf=np.zeros(0, np.complex64), base=None, k=None, W=None, tr=track.new(), snr=0.0)

    def _acquire(self, seg, n, c):
        M = self.order
        z = _power(_unit(seg.astype(np.complex128)), M)
        N = 4*(1 << int(np.ceil(np.log2(max(len(z), 2)))))
        F = np.abs(np.fft.fft(z, N))
        i, d = peak(F, circular=True, log=False)
        f = (((i + d)/N + 0.5) % 1.0 - 0.5)/M # cycles per symbol
        s = np.sum(z*np.exp(-2j*np.pi*M*f*(n - c)))
        return f, s, z

    def _try_acquire(self, st, seg, a0, b):
        """Acquire from seg ([a0, b)): True when its line stood out (the tracker set)"""
        M, tr = self.order, st.tr
        n = np.arange(a0, b)
        c = (a0 + b)/2
        f, s, z = self._acquire(seg, n, c)
        st.snr = float(np.abs(s)/max(np.sum(np.abs(z)), 1e-30)*np.sqrt(len(seg)))
        # The best of N frequencies: noise alone reaches about sqrt(2 ln N) there, so acquiring wants more
        N = 4*(1 << int(np.ceil(np.log2(max(len(z), 2)))))
        if st.snr < self.gate + np.sqrt(2*np.log(N)):
            return False
        ph = (np.angle(s) - self.offset)/M
        if tr.started: # Acquired again: on the 2 pi / M branch nearest the line it held (no jump a frame can't follow)
            want = track.at(tr, c)
            ph = want + track.wrap(ph - want, 2*np.pi/M)
        tr.started = False
        track.update(tr, ph, c, rate=2*np.pi*f)
        return True

    def step(self, x, st, meta):
        M, out = self.order, []
        W = max(int(round(self.window*meta.Fs)), int(self.min_symbols))
        group = max(1, -(-self.acquire//W)) # windows a long acquisition takes together
        for a0, b, seg in track.windows(st, x, meta, W):
            tr = st.tr
            c = (a0 + b)/2
            if len(seg) >= 8:
                if not tr.started or tr.missed >= self.relock:
                    if (not self._try_acquire(st, seg, a0, b) and group > 1 and ((b - 1)//st.W + 1) % group == 0
                            and b - st.base >= group*st.W): # The last `group` windows together, at fixed positions
                        lo = b - group*st.W
                        self._try_acquire(st, st.buf[lo - st.base:b - st.base], lo, b)
                else:
                    s, mag = _measure(seg, track.at(tr, a0), tr.rate, M)
                    st.snr = float(np.abs(s)/max(mag, 1e-30)*np.sqrt(len(seg)))
                    if st.snr >= self.gate:
                        e = track.wrap((np.angle(s) - self.offset)/M, 2*np.pi/M)
                        bw = self.bw if tr.windows >= 4 else max(self.bw, 0.6) # Wide while it pulls in
                        track.update(tr, track.at(tr, c) + e, c, 2*np.pi/M, bw)
                    elif group > 1:
                        # Under the gate a window at a time: the line held, and measured on the last `group` windows
                        # together at fixed positions (as it acquired); only those missing count towards acquiring again
                        if ((b - 1)//st.W + 1) % group == 0 and b - st.base >= group*st.W:
                            lo = b - group*st.W
                            long = st.buf[lo - st.base:b - st.base]
                            s, mag = _measure(long, track.at(tr, lo), tr.rate, M)
                            st.snr = float(np.abs(s)/max(mag, 1e-30)*np.sqrt(len(long)))
                            if st.snr >= self.gate:
                                cl = (lo + b)/2
                                e = track.wrap((np.angle(s) - self.offset)/M, 2*np.pi/M)
                                track.update(tr, track.at(tr, cl) + e, cl, 2*np.pi/M, self.bw)
                            else:
                                track.miss(tr, c)
                    else:
                        track.miss(tr, c)
            out.append(_turn_back(seg, track.at(tr, a0), tr.rate) if tr.started else seg.astype(np.complex64))
        track.keep(st, (st.k - group + 1)*st.W) # (the windows a long acquisition takes with the next)
        W, tr = st.W, st.tr
        meta.stream.est[self.name] = dict(frequency=tr.rate/(2*np.pi) if tr.started else None,
                                          phase=float(tr.value % (2*np.pi/M)) if tr.started else None, snr=st.snr,
                                          windows=tr.windows, missed=tr.missed, latency=W/meta.Fs)
        return np.concatenate(out).astype(np.complex64) if out else np.zeros(0, np.complex64)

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
