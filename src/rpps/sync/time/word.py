"""Symbol timing and segment alignment from a known word that returns every `period` symbols (rpps.sync)"""
from types import SimpleNamespace

import numpy as np

from ... import events
from ...base import Stage
from ...errors import ConfigError
from ...math import interp
from ...math.interp import parabolic_offset
from ...signal.filters.convolve import correlate
from .. import track
from .. import settings

class WordTiming(Stage):
    """Symbol timing from a word sent at the start of every segment of `period` symbols: samples in, one symbol each out,
    the first of every segment at an output position that is a multiple of `period`

        # 8VSB: the segment sync +5 -5 -5 +5 every 832 symbols
        symbols = matched + rp.sync.time.WordTiming([5, -5, -5, 5], 832)

    First class (rpps.sync), for signals whose pulse leaves the square-law line too weak (a small roll-off, many levels,
    a vestigial sideband) but that carry a periodic word. The estimate reads the **real part** (the carrier is off:
    rpps.sync.ToneLock on a pilot), the output is the complex signal read at the instants, for an equalizer.

    Acquisition: the word's correlation over `acquire` segments, on a half-symbol grid, folded on the period in groups of
    segments and added along every clock error up to `clock` (a fraction: 200e-6); the best line gives the offset and the
    rate. Tracking: windows of `window` segments; the correlation at quarter-symbol steps around where the tracker
    expects the word, its peak from a parabola, goes to a block-rate loop (rpps.sync.track; `bw` radians a window) that
    carries offset and rate, and each symbol's instant comes from that line. A window whose peak falls under `gate` of the
    running one is skipped (the loop coasts); after `relock` such windows it acquires again, and the output goes on from
    a segment's first symbol. The word's mean is taken off, so a pilot's constant does not pull it.

    sps: samples per symbol (None: the stream's; any value, 1.2 or more, fractional too). Samples are interpolated with
    an 8-tap windowed sinc. Windows sit at segment boundaries counted from the acquisition, so the output does not depend
    on how the stream is cut. Latency: acquisition once, then a window. stream.est[name]: `ppm` (the symbol clock's, fast
    positive), `offset` (samples), `metric` (the last window's peak over the running one), `locks`, `latency`.
    """
    def __init__(self, word, period, sps=None, window=64, acquire=128, clock=200e-6, bw=0.5, gate=0.4, relock=8,
                 name="timing"):
        w = np.real(np.asarray(word)).astype(np.float64)
        self.period = int(period)
        if w.ndim != 1 or len(w) < 2 or self.period <= len(w) or window < 1 or acquire < 2*settings.word.SUB:
            raise ConfigError(f"WordTiming: a word of 2 or more symbols, shorter than the period; window 1 or more segments, "
                              f"acquire {2*settings.word.SUB} or more")
        self.word = w - w.mean()
        if not np.any(self.word):
            raise ConfigError("WordTiming: the word must not be constant")
        self.sps, self.window, self.acquire = None if sps is None else float(sps), int(window), int(acquire)
        self.clock, self.bw, self.gate, self.relock, self.name = float(clock), float(bw), float(gate), int(relock), name

    def __str__(self):
        return f"WordTiming({len(self.word)} every {self.period})"

    def new_state(self, meta):
        sps = float(self.sps or meta.sps)
        if sps < 1.2:
            raise ConfigError(f"WordTiming: at least 1.2 samples a symbol, not {sps:g}")
        return SimpleNamespace(sps=sps, buf=np.zeros(0, np.complex64), base=0, locked=False, origin=0.0, k=0,
                               tr=track.new(), amp=0.0, miss=0, locks=0, metric=0.0)

    def _correlate(self, x, t, steps, sps):
        """sum_i w[i] Re x(t[k] + (i + steps[d]) sps), (len(steps), len(t))"""
        i = np.arange(len(self.word))
        at = t[None, :, None] + (i[None, None, :] + steps[:, None, None])*sps
        v = interp.fractional(x, at.reshape(-1), settings.word.TAPS).real
        return v.reshape(at.shape) @ self.word

    def _acquire(self, st, final):
        """Try to find the word in what is held: True when locked (st.origin, the tracker); False when it was not there
        and the oldest of it went (try the rest); None when there is not enough to say"""
        sps, P = st.sps, self.period
        H = 2*P # Half symbols a segment
        want = int(np.ceil((self.acquire + 2)*P*sps)) + 2*settings.word.TAPS
        last = len(st.buf) < want               # What is held is all there will be (a flush), if it is final
        if last and not final:
            return None
        A = min(self.acquire, int((len(st.buf) - 2*settings.word.TAPS)/(P*sps)) - 2)
        A -= A % settings.word.SUB
        if A < settings.word.SUB:
            return None
        n = np.arange((A + 1)*H + 2*len(self.word))
        y = interp.fractional(st.buf, settings.word.TAPS + n*sps/2, settings.word.TAPS).real
        up = np.zeros(2*len(self.word) - 1)
        up[::2] = self.word
        c = correlate(y, up)[:A*H]
        groups = c.reshape(A//settings.word.SUB, settings.word.SUB, H).sum(axis=1)
        span = self.clock
        step = 0.5/(A*H)
        rates = np.arange(-int(np.ceil(span/step)), int(np.ceil(span/step)) + 1)*step
        mid = (np.arange(len(groups))*settings.word.SUB + (settings.word.SUB - 1)/2)*H
        best = (-np.inf, 0, 0.0, 0.0)
        for r in rates:
            total = sum(np.roll(g, -int(round(r*m))) for g, m in zip(groups, mid))
            o = int(np.argmax(total))
            if total[o] > best[0]:
                best = (float(total[o]), o, float(r), float(total[o]/max(np.std(total), 1e-30)))
        _, o, r, score = best
        if score < settings.word.FOUND:
            if last:
                return None
            cut = int(max(1, len(groups)//2)*settings.word.SUB*P*sps)
            st.buf, st.base = st.buf[cut:], st.base + cut
            return False
        # a line through each group's own peak, near the predicted one
        # Every group must show the word there too: a signal that starts part way through would give a wrong line
        at, pos, weight, shown = [], [], [], 0
        for g, m in zip(groups, mid):
            p = int(round(o + r*m))
            near = (p + np.arange(-3, 4)) % H
            q = int(np.argmax(g[near]))
            shown += g[near[q]] - np.mean(g) > settings.word.SHOWN*np.std(g)
            if 0 < q < 6:
                at.append(m)
                pos.append(p - 3 + q + parabolic_offset(*g[near[q - 1:q + 2]]))
                weight.append(max(g[near[q]], 0.0))
        if shown < len(groups) - len(groups)//8 and not last:
            cut = int(max(1, len(groups)//8)*settings.word.SUB*P*sps)
            st.buf, st.base = st.buf[cut:], st.base + cut
            return False
        if len(at) >= 2 and sum(weight) > 0:
            slope, off = np.polyfit(at, pos, 1, w=np.sqrt(weight))
        else:
            slope, off = r, float(o)
        off %= H
        st.origin = st.base + settings.word.TAPS + off*sps/2        # Sample position of segment 0's first symbol
        rate = slope*P*sps                             # Samples a segment more than nominal
        st.tr = track.new()
        track.update(st.tr, 0.0, 0.0, rate=rate)
        st.k, st.locked, st.miss = 0, True, 0
        events.report("locked", "the word", step=type(self).__name__, sample=int(st.origin))
        st.amp = best[0]/(A*2) if A else 0.0         # A segment's correlation: what tracking's windows are held against
        st.locks += 1
        return True

    def _times(self, st, u):
        """Sample positions (absolute) at u segments from the origin"""
        return st.origin + u*self.period*st.sps + track.at(st.tr, u)

    def step(self, x, st, meta):
        st.buf = np.concatenate((st.buf, np.asarray(x, np.complex64)))
        sps, P = st.sps, self.period
        reach = settings.word.TAPS + 2*sps
        out = []
        while True:
            if not st.locked:
                if self._acquire(st, meta.flush) is None:
                    break
                continue
            M = self.window
            end = st.base + len(st.buf)
            if self._times(st, st.k + M) + reach >= end:
                if not meta.flush:
                    break
                while M and self._times(st, st.k + M) - sps + 1 >= end:
                    M -= 1
                if not M:
                    break
            k = st.k + np.arange(M)
            t = self._times(st, k) - st.base
            usable = (t - reach >= 0) & (t + (len(self.word) + 1)*sps + reach < len(st.buf))
            if usable.any():
                steps = np.arange(-4, 5)/4.0
                m = self._correlate(st.buf, t[usable], steps, sps).mean(axis=1)
                q = int(np.argmax(m))
                good = m[q] > 0 and (not st.amp or m[q] > self.gate*st.amp)
                mid = st.k + (M - 1)/2
                st.metric = float(m[q]/st.amp) if st.amp else 1.0
                if good:
                    d = steps[q] + (0.25*parabolic_offset(*m[q - 1:q + 2]) if 0 < q < len(m) - 1 else 0.0)
                    track.update(st.tr, track.at(st.tr, mid) + d*sps, mid, bw=self.bw)
                    st.amp = float(m[q]) if not st.amp else 0.8*st.amp + 0.2*float(m[q])
                    st.miss = 0
                else:
                    track.miss(st.tr, mid)
                    st.miss += 1
            u = (k[:, None] + np.arange(P)[None, :]/P).reshape(-1)
            at = self._times(st, u) - st.base
            at = at[:int(np.searchsorted(at, len(st.buf) - 1 + (sps if meta.flush else 0), "right"))]
            out.append(interp.fractional_edge(st.buf, np.maximum(at, 0), settings.word.TAPS).astype(np.complex64))
            st.k += M
            cut = int(self._times(st, st.k) - st.base - reach - sps)
            cut = min(max(cut, 0), len(st.buf))
            st.buf, st.base = st.buf[cut:], st.base + cut
            if st.miss >= self.relock:
                st.locked = False
                events.report("lost", "the word", step=type(self).__name__)
        meta.op.sps = 1
        meta.op.Fs = meta.state.Fs/sps
        meta.stream.est[self.name] = dict(ppm=float(-st.tr.rate/(P*sps)*1e6), offset=float(track.at(st.tr, st.k)),
                                          metric=st.metric, locks=st.locks, locked=st.locked,
                                          latency=self.window*P*sps/meta.state.Fs)
        return np.concatenate(out) if out else np.zeros(0, np.complex64)
