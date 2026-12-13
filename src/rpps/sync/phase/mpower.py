from types import SimpleNamespace

import numpy as np

from ... import _accel
from ...base import Stage
from ...base.device import DeviceIn, streamed, SYMBOLS
from .. import settings, track
from ...math.interp import peak
from ...math.fft import fft
from ...base.device import gpu_only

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
    symbols.

    The phase is known modulo 2 pi / M: a preamble, a differential code or a polarity search takes the rest. order: M (a
    profile may change it with the modulation, live). offset: the angle of the constellation's mean point^M (0 for BPSK,
    8PSK, and DVB-S2's pi/2-BPSK under M = 8; pi for QPSK at 45 degrees under M = 4).
    max_frequency: the acquisition searches |f| up to it only (cycles per symbol; None: all it can tell), where the M-th
    power has other lines (offset QPSK's samples before the rails are realigned: one at the sample rate's half).
    Until it acquires, symbols pass unchanged, a window late: the window before the one that acquires is corrected by the
    line it acquires, carried back (a signal that starts late in a window, too few symbols to show the line, has its
    first symbols there). Estimates in stream.est[name]: frequency (cycles per symbol), phase, SNR,
    latency (seconds)."""
    CONTROLS = {"order": "live"}


    def __init__(self, order=4, offset=0.0, window=1e-3, min_symbols=1024, bw=0.25, gate=3.0, relock=4, name="carrier",
                 acquire=16384, group=16, max_frequency=None):
        self.order, self.offset, self.window, self.min_symbols = int(order), float(offset), window, min_symbols
        self.bw, self.gate, self.relock, self.name = bw, gate, relock, name
        self.acquire, self.group = int(acquire), max(1, int(group))
        self.max_frequency = None if max_frequency is None else float(max_frequency)

    def __str__(self):
        return f"MPower({self.order})"

    @property
    def conjugate_symmetric(self):
        """Whether conjugated symbols come out as the conjugate (up to the carrier's M-fold ambiguity): points that are
        their own conjugates as a set, an offset of a whole number of pi/M"""
        turns = self.offset*self.order/np.pi
        return abs(turns - round(turns)) < 1e-6

    def control(self, order=None):
        if order is not None:
            self.order = int(order)

    def pos_rate(self, decode):
        return 1.0

    def new_state(self, meta):
        return SimpleNamespace(buf=np.zeros(0, np.complex64), base=None, k=None, W=None, tr=track.new(), snr=0.0, snap=None, gidx=None,
                               held=None) # (a window before the carrier was acquired, waiting for the next to say)

    ACQUIRE = 4 # Windows the loop runs wide (bandwidth 0.6) and measures one at a time while it pulls in

    @staticmethod
    def _size(n):
        """The bins of the acquisition FFT of n symbols"""
        return 4*(1 << int(np.ceil(np.log2(max(n, 2)))))

    AHEAD = 64 # Windows' acquisition FFTs made together, at most

    def _found(self, st, spans):
        """[(frequency in cycles per symbol, sum z, sum |z|)] of an acquisition over each [a, b) of stream positions in
        `spans`, all of one length: their FFTs made in one batch"""
        M, n = self.order, spans[0][1] - spans[0][0]
        if _accel.native is not None and _accel.native.fft_fits(self._size(n)):
            f, s, mag = _accel.native.mth_power_peaks(
                st.buf, np.array([a - st.base for a, _ in spans], np.int64), n, M, self._size(n),
                -1.0 if self.max_frequency is None else self.max_frequency)
            return list(zip(f.tolist(), s.tolist(), mag.tolist()))
        z = _power(_unit(np.stack([st.buf[a - st.base:b - st.base] for a, b in spans]).astype(np.complex128)), M)
        N = self._size(n)
        mag = np.abs(fft(z, N, axis=-1))
        if self.max_frequency is not None: # (bins past the search: out)
            mag[:, np.abs(np.fft.fftfreq(N))/M > self.max_frequency] = 0.0
        total = np.sum(np.abs(z), axis=-1)
        out = []
        for i in range(len(spans)):
            k, d = peak(mag[i], circular=True, log=False)
            f = (((k + d)/N + 0.5) % 1.0 - 0.5)/M
            rate = 2*np.pi*M*f
            out.append((f, np.sum(z[i]*track.line_phasor(-rate*n/2, rate, n)), float(total[i]))) # (about the centre)
        return out

    def _look(self, st, ahead, wins, i, group):
        """Into `ahead` {(a, b): `_found`'s}, the acquisitions of the windows from wins[i] on, and of the long
        measurements ending in them: twice as many each time, as a carrier found early wants few"""
        spans = {} # {length: [(a, b)]}
        n = ahead["count"] = min(self.AHEAD, max(1, 2*ahead.get("count", 0)))
        for a, b in wins[i:i + n]:
            if b - a < 8:
                continue
            lo = self._long(st, b, group)
            for span in [(a, b)] + ([(lo, b)] if lo is not None else []):
                if span not in ahead:
                    spans.setdefault(span[1] - span[0], []).append(span)
        for same in spans.values():
            ahead.update(zip(same, self._found(st, same)))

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

    def _sums(self, st, spans, line):
        """(sum z, sum |z|) of each span (a, b) turned back by the line `line`"""
        return [_measure(st.buf[a - st.base:b - st.base], track.at(line, a), line.rate, self.order) for a, b in spans]

    def _long(self, st, b, group):
        """The start of the long measurement ending at b, None when b is not where one is made"""
        if group > 1 and ((b - 1)//st.W + 1) % group == 0 and b - st.base >= group*st.W:
            return b - group*st.W
        return None

    def _acquiring(self, st, ahead, wins, i, group):
        """Try to acquire on the window wins[i], then on the long measurement ending there"""
        a, b = wins[i]
        if (a, b) not in ahead:
            self._look(st, ahead, wins, i, group)
        if self._take(st, ahead[a, b], a, b):
            ahead["count"] = 0 # (tracking now: the next time it is lost, few again)
            return
        lo = self._long(st, b, group)
        if lo is not None and self._take(st, ahead[lo, b], lo, b):
            ahead["count"] = 0

    def step(self, x, st, meta):
        M = self.order
        W = max(int(round(self.window*meta.Fs)), int(self.min_symbols))
        group = max(1, -(-self.acquire//W)) # windows a long acquisition takes together
        wins = [(a0, b) for a0, b, _ in track.windows(st, x, meta, W)]
        lines = [] # each window's correction: (a0, b, phase at a0, rate), zeros before it acquires
        tr = st.tr
        ahead = {} # (the acquisitions made before their window's turn: `_look`)

        def done(a0, b):
            lines.append((a0, b, track.at(tr, a0), tr.rate) if tr.started else (a0, b, 0.0, 0.0))

        def release(by_line): # the window held before the carrier was acquired: by the line, else as it came
            if st.held is not None:
                a, e = st.held
                lines.append((a, e, track.at(tr, a), tr.rate) if by_line else (a, e, 0.0, 0.0))
                st.held = None

        i = 0
        while i < len(wins):
            a0, b = wins[i]
            if b - a0 < 8:
                release(tr.started)
                done(a0, b)
                i += 1
                continue
            if not tr.started: # Held a window until the next says: a signal that starts late in it is corrected by
                self._acquiring(st, ahead, wins, i, group) # the line the next acquires, carried back (its first symbols: a
                if tr.started:                    # frame's sync word)
                    release(True)
                    done(a0, b)
                else:
                    release(False)
                    st.held = (a0, b)
                i += 1
                continue
            if tr.missed >= self.relock:
                self._acquiring(st, ahead, wins, i, group)
                done(a0, b)
                i += 1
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
            for (a, e), (s, mag) in zip(run, self._sums(st, run, snap)):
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
                        (s, mag), = self._sums(st, [(lo, e)], line)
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
        if meta.flush:
            release(tr.started)
        out = self._turn(st, lines)
        keep = (st.k - group + 1)*st.W # (the windows a long acquisition takes with the next, and the one held)
        track.keep(st, keep if st.held is None else min(keep, st.held[0]))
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

    def _turn(self, st, lines):
        """Every window's symbols turned back by its line"""
        if not lines:
            return np.zeros(0, np.complex64)
        return np.concatenate([_turn_back(st.buf[a - st.base:b - st.base], p, r) if p or r else
                               st.buf[a - st.base:b - st.base].astype(np.complex64) for a, b, p, r in lines])

    @gpu_only
    def rows_form(self, i, rows, gpu):
        """rpps.base.rows, a GPU's"""
        if i.kind != SYMBOLS or i.real or self.group != 16 or self.max_frequency is not None:
            return None
        W = max(int(round(self.window*i.Fs)), int(self.min_symbols))
        stage = gpu.carrier_rows(rows, self.order, self.offset, W, self.gate, self.bw, self.relock, self.acquire,
                                 incap=i.cap)
        return streamed(stage, DeviceIn(SYMBOLS, stage.cap, i.Fs, 1))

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
