from types import SimpleNamespace

import numpy as np

from ... import _strings
from ...base import Stage
from .. import settings, track

_s = _strings.of(__name__)

class StaggeredCarrier(Stage):
    """Carrier phase of half-sine offset QPSK (MSK) from its staggered samples, taken off before the rails are realigned

        samples + rp.sync.phase.StaggeredCarrier(chips, sps) + rp.wave.Stagger(rail="i") + ...

    A carrier phase mixes I into Q while Q is still half a symbol late, so a loop on the aligned symbols is too late and
    the realigning (`Stagger`) loses the frame at some phases. Here, at each pulse's peak one rail is at its extreme
    and the other at zero: the samples' squares, signs alternating from one peak to the next, add up to the carrier's
    twice the angle, and the sums of the squares at the chip-pair rate's two lines, multiplied, are the carrier's
    four times the angle, whatever the sampling instants (a quarter turn of it is left). The phase is read per window of
    one preamble period (the code's symbol, 16 us for 802.15.4) at absolute stream positions, and followed window by
    window: the drift between windows is predicted by the preamble's own period (the phase of one window against the
    last), so a frequency offset up to a third of 1 / period (+-20 kHz for 802.15.4) is followed.

    What the squares can't tell is which rail is which: a quarter turn swaps them, and the realigned pairs are then
    one chip apart. A preamble of `chips` (the complex chip pairs of one period, repeating) decides: each window is
    correlated with it (cyclically, any shift of the period) under both quarter turns of a half turn, and a window
    that shows it by `gate` (of the best possible correlation) sets the turn, kept until the next one does, and for the
    two windows before it (a frame begins part way into a window): the output is held back two windows (`latency`).
    `chips` are the first symbol's chips, even on I and odd on Q, sps samples a chip pair, a half-sine pulse across it.

    Estimates in stream.est[name]: phase (rad, mod pi), turn (0 or 1 quarter turns), shown (the last window's
    correlation, 1 clean), latency (seconds).
    """
    CONTROLS = {}

    def __init__(self, chips, sps=None, name="staggered", gate=None):
        c = np.asarray(chips)
        if not np.iscomplexobj(c):
            c = np.asarray(c, float)
            if len(c) % 2:
                raise ValueError(_s.staggeredcarrier_chips_are_pairs_an_even())
            c = c[0::2] + 1j*c[1::2]
        self.chips, self.sps, self.name = c.astype(np.complex128), sps, name
        self.gate = float(settings.staggered.GATE if gate is None else gate)

    def __str__(self):
        return "StaggeredCarrier"

    def _sps(self, meta):
        sps = int(round(meta.sps if self.sps is None else self.sps))
        if sps < 2 or sps % 2:
            raise ValueError(_s.staggeredcarrier_needs_an_even_number_of(sps=sps))
        return sps

    def _template(self, sps):
        """One period of the preamble, staggered, in samples (the pulses that run past its end wrapped in at the start)"""
        L = len(self.chips)*sps
        n = np.arange(L + sps)
        def pulse(m):
            return np.where((m >= 0) & (m < sps), np.sin(np.pi*(m + 0.5)/sps), 0.0)
        T = np.zeros(len(n), np.complex128)
        for k, c in enumerate(self.chips):
            T += c.real*pulse(n - k*sps) + 1j*c.imag*pulse(n - k*sps - sps//2)
        out = T[:L].copy()
        out[:sps] += T[L:]
        return out/np.linalg.norm(out)

    LOOK = 2 # Windows a window's turn is taken from ahead

    def new_state(self, meta):
        sps = self._sps(meta)
        L = len(self.chips)*sps
        T = self._template(sps)
        z = np.zeros((0, L), np.complex64)
        return SimpleNamespace(buf=np.zeros(0, np.complex64), base=None, k=None, W=None, sps=sps, L=L,
                               TF=np.conj(np.fft.fft(T)), line=np.exp(-2j*np.pi*np.arange(L)/sps), # (the window's line)
                               last=np.zeros(L, np.complex64), prev=0.0, rate=0.0, started=False, turn=0, theta=0.0, shown=0.0,
                               Y=z, a=np.zeros(0), sl=np.zeros(0), best=np.zeros(0, int), sure=np.zeros(0, bool), lo=np.zeros(0, int),
                               hi=np.zeros(0, int)) # (the windows read and waiting for the turn of those after them)

    def pos_rate(self, decode):
        return 1.0

    def _read(self, st, Y):
        """Read the windows Y (n x L, zeros where the stream is not): (four times the phase, per window, unwrapped), the
        quarter turn that fits the preamble, whether it does by the gate, and what it shows"""
        nw, L = Y.shape
        Y = Y.astype(np.complex128)
        sq = Y**2
        ang = np.angle((sq @ st.line)*(sq @ np.conj(st.line)))
        before = np.vstack((st.last[None, :], Y[:-1]))
        C = np.sum(Y*np.conj(before), axis=1)
        periodic = np.abs(C) > settings.staggered.PERIODIC*np.linalg.norm(Y, axis=1)*np.linalg.norm(before, axis=1)
        a, slope = np.empty(nw), np.empty(nw)
        prev, rate, started = st.prev, st.rate, st.started
        for i in range(nw): # (the drift between windows, from the period's own lag where the preamble shows it, else the last)
            if periodic[i]:
                rate = float(np.angle(C[i]))
            prev = ang[i] if not started else prev + 4*rate + (ang[i] - prev - 4*rate + np.pi) % (2*np.pi) - np.pi
            started = True
            a[i], slope[i] = prev, rate
        st.prev, st.rate, st.started = prev, rate, True
        theta = a/4
        norm = np.maximum(np.linalg.norm(Y, axis=1), 1e-30)
        shown = np.empty((2, nw))
        for h in (0, 1):
            Z = Y*np.exp(-1j*(theta + h*np.pi/2))[:, None]
            C = np.fft.ifft(np.fft.fft(Z, axis=1)*st.TF, axis=1)
            shown[h] = np.abs(C.real).max(axis=1)/norm
        return theta, slope, np.argmax(shown, axis=0), shown.max(axis=0) >= self.gate, shown.max(axis=0)

    def _turns(self, st, last):
        """The turn of each of the first `last` windows waiting: the first window of itself and the LOOK after it that shows
        the preamble, else the turn of the last that did"""
        n = len(st.a)
        i = np.arange(n)
        pick = np.full(n, -1)
        for d in range(self.LOOK, -1, -1): # (the nearest wins)
            j = np.minimum(i + d, n - 1)
            pick = np.where(st.sure[j] & (i + d < n), j, pick)
        back = np.maximum.accumulate(np.where(st.sure, i, -1)) # (the last that did, up to each)
        turn = np.where(pick >= 0, st.best[np.maximum(pick, 0)], np.where(back >= 0, st.best[np.maximum(back, 0)], st.turn))
        return turn[:last]

    BATCH = 4096 # Windows read at once

    def step(self, x, st, meta):
        L = st.L
        ready = [(a0 - (a0//L)*L, b - (a0//L)*L, seg) for a0, b, seg in track.windows(st, x, meta, L)]
        if ready: # (all of the block's at once: appended one by one, the waiting arrays are copied a window each)
            Y = np.zeros((len(ready), L), np.complex64)
            for i, (lo, hi, seg) in enumerate(ready):
                Y[i, lo:hi] = seg
            read = []
            for i in range(0, len(Y), self.BATCH):
                part = Y[i:i + self.BATCH]
                read.append(self._read(st, part))
                st.last = part[-1].copy()
            theta, slope, best, sure, shown = (np.concatenate(v) for v in zip(*read))
            st.Y, st.a, st.sl = np.concatenate((st.Y, Y)), np.r_[st.a, theta], np.r_[st.sl, slope]
            st.best, st.sure = np.r_[st.best, best], np.r_[st.sure, sure]
            st.lo, st.hi = np.r_[st.lo, [r[0] for r in ready]], np.r_[st.hi, [r[1] for r in ready]]
            st.shown = float(shown[-1])
        n = len(st.a) if meta.flush else max(len(st.a) - self.LOOK, 0)
        out = np.zeros(0, np.complex64)
        if n:
            turn = self._turns(st, n)
            ang = (st.a[:n] + turn*np.pi/2)[:, None] + st.sl[:n, None]*((np.arange(L) - (L - 1)/2)/L)
            rot = st.Y[:n]*np.exp(-1j*ang)
            i = np.arange(L)
            out = rot[(i >= st.lo[:n, None]) & (i < st.hi[:n, None])].astype(np.complex64)
            st.theta, st.turn = float(st.a[n - 1]), int(turn[-1])
            st.Y, st.a, st.sl, st.best, st.sure, st.lo, st.hi = st.Y[n:], st.a[n:], st.sl[n:], st.best[n:], st.sure[n:], st.lo[n:], st.hi[n:]
        track.keep(st, st.k*st.W)
        meta.stream.est[self.name] = dict(phase=st.theta % np.pi, turn=st.turn, shown=st.shown, latency=(self.LOOK + 1)*L/meta.Fs)
        return out

class StaggeredWordCarrier(Stage):
    """Carrier of offset QPSK with no preamble of its own, from its matched-filtered samples, taken off before the rails
    are realigned

        samples + matched filter + rp.sync.phase.StaggeredWordCarrier(word) + rp.wave.Stagger(rail="i") + ...

    The square of an offset QPSK signal has two lines, the symbol rate either side of twice the carrier: found once for
    the frequency, and then multiplied window by window for four times the phase, whatever the sampling instants. The
    phase is followed across windows. The quarter turn left over swaps the rails, and `word` settles it: a unique word
    sent on both rails at once (one value a symbol, +-1) correlates on both with one sign under the right turn and with
    opposite signs under the other (`opposite`: the signal carries Q inverted, so it is the other way about). The output waits for the first word (at most settings `HOLD` symbols) and keeps the
    turn of the last word seen. A half turn (both rails inverted) is left for the frame's sync.

    Estimates in stream.est[name]: frequency (Hz), phase (rad, mod pi), turn, shown (the last word's correlation, 1 clean).
    """
    CONTROLS = {}

    def __init__(self, word, sps=None, name="staggered", gate=None, opposite=False):
        self.q = -1.0 if opposite else 1.0
        self.word = np.asarray(word, float)
        self.sps, self.name = sps, name
        self.gate = float(settings.staggered_word.GATE if gate is None else gate)

    def __str__(self):
        return "StaggeredWordCarrier"

    def new_state(self, meta):
        sps = int(round(meta.sps if self.sps is None else self.sps))
        if sps < 4 or sps % 2:
            raise ValueError(_s.staggeredwordcarrier_needs_an_even_number_of(sps=sps))
        t = np.zeros((len(self.word) - 1)*sps + 1)
        t[::sps] = self.word
        z = np.zeros(0, np.complex64)
        return SimpleNamespace(sps=sps, t=t, f=None, raw=z, pos=0, rot=z, ang=None, rate=0.0, theta=0.0,
                               seen=0, turn=None, ready=z, shown=0.0)

    def pos_rate(self, decode):
        return 1.0

    def _frequency(self, x, sps):
        """Cycles a sample of the carrier, by the pair of lines in the square"""
        n = 1 << int(np.ceil(np.log2(max(len(x), 1024))) + 1)
        S = np.fft.fftshift(np.abs(np.fft.fft(x.astype(np.complex128)**2, n)))
        d = int(round(n/sps))
        pair = np.minimum(S[:-d], S[d:]) # (both, or a lone tone would pass)
        k = int(pair.argmax())
        fine = 0.0
        if 0 < k < len(pair) - 1:
            a, b, c = pair[k - 1:k + 2]
            fine = 0.5*(a - c)/(a - 2*b + c) if a - 2*b + c else 0.0
        return ((k + fine - n/2)/n + 0.5/sps)/2

    def _track(self, st, final):
        """Derotate what a whole window and the next one's estimate allow"""
        L = settings.staggered_word.WINDOW*st.sps
        out = []
        line = np.exp(-2j*np.pi*(st.pos + np.arange(len(st.raw)))/st.sps)
        nw = len(st.raw)//L
        take = nw*L if not final else len(st.raw)
        if not take:
            return np.zeros(0, np.complex64)
        n = st.pos + np.arange(take)
        y = st.raw[:take].astype(np.complex128)*np.exp(-2j*np.pi*((st.f*n) % 1))
        edges = np.arange(0, take, L)
        sq = y**2
        z = np.add.reduceat(sq*line[:take], edges)*np.add.reduceat(sq*np.conj(line[:take]), edges)
        theta = np.empty(len(edges))
        for i, v in enumerate(z): # (four times the phase, unwrapped along the windows)
            a = float(np.angle(v))
            if st.ang is None:
                st.ang = a
            else:
                pred = st.ang + st.rate
                e = (a - pred + np.pi) % (2*np.pi) - np.pi if np.abs(v) > 0 else 0.0
                st.rate += settings.staggered_word.RATE*e
                st.ang = pred + settings.staggered_word.PHASE*e
            theta[i] = st.ang/4
        centres = edges + L/2
        ph = np.interp(np.arange(take), np.r_[centres[0] - L, centres], np.r_[theta[0] - (theta[1] - theta[0] if len(theta) > 1 else 0), theta])
        st.theta = float(theta[-1])
        st.raw, st.pos = st.raw[take:], st.pos + take
        return (y*np.exp(-1j*ph)).astype(np.complex64)

    @staticmethod
    def _correlate(x, k):
        """Sum of x[n + i] k[i] at every n the word fits, by FFT"""
        n = 1 << int(np.ceil(np.log2(len(x))))
        c = np.fft.irfft(np.fft.rfft(x, n)*np.conj(np.fft.rfft(k, n)), n)
        return c[:len(x) - len(k) + 1]

    def _turn(self, st, y):
        """The quarter turn the word says, if it shows in `y`"""
        h, k = st.sps//2, st.t
        m = len(y) - len(k) - h + 1
        if m <= 0:
            return
        best = None
        for turn in (0, 1):
            r = y.astype(np.complex128)*np.exp(-1j*turn*np.pi/2)
            ci = self._correlate(r.real, k)[:m]
            cq = self._correlate(r.imag, k)[h:h + m]
            size = self._correlate(np.abs(r.real) + np.abs(np.roll(r.imag, -h)), np.abs(k))[:m]
            c = np.abs(ci + self.q*cq)/np.maximum(size, 1e-30)
            c[size < 0.1*size.max()] = 0.0
            i = int(c.argmax())
            if best is None or c[i] > best[0]:
                best = (float(c[i]), turn)
        st.shown = best[0]
        if best[0] >= self.gate:
            st.turn = best[1]

    def step(self, x, st, meta):
        S = settings.staggered_word
        st.raw = np.concatenate((st.raw, np.asarray(x, np.complex64)))
        out = np.zeros(0, np.complex64)
        if st.f is None and (len(st.raw) >= S.ACQUIRE*st.sps or meta.flush) and len(st.raw):
            st.f = self._frequency(st.raw[:S.ACQUIRE*st.sps], st.sps)
        if st.f is not None:
            new = self._track(st, meta.flush)
            if len(new):
                span = len(st.t) + st.sps
                look = np.concatenate((st.rot[-span:], new))
                self._turn(st, look)
                st.rot = look[-span:]
                st.ready = np.concatenate((st.ready, new))
        if st.turn is not None or meta.flush or len(st.ready) > S.HOLD*st.sps:
            out = (st.ready*np.exp(-1j*(st.turn or 0)*np.pi/2)).astype(np.complex64)
            st.ready = np.zeros(0, np.complex64)
        meta.stream.est[self.name] = dict(frequency=(st.f or 0.0)*meta.Fs, phase=st.theta % np.pi, turn=st.turn or 0,
                                          shown=st.shown)
        return out
