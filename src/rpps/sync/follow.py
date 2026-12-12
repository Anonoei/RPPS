r"""A continuous spreading code followed: its delay and frequency tracked, so that despreading follows

    prompts = x + rp.sync.PatternTrack("pattern/gps_l1ca", freq=5000, sps=20)      # one value a code period
    chips = x + rp.sync.PatternTrack(pattern, freq=5000, output="samples")            # aligned samples, for Despread
    for ... : rp.sync.Despread...                                                     # (offset 0: it starts on a period)

The code is found by a pattern search (rpps.sync.pattern_search: its pattern repeats with a period; several patterns, such as
the codes of a family, are searched together and the strongest is followed), then tracked window by window of `window`
periods, at positions counted from the one found, so the output does not depend on how the stream is cut:

  * delay: early and late correlations `spacing` samples either side of the prompt, their amplitudes with the noise
    taken off, $\hat\epsilon = (T - \delta)(L - E)/(L + E)$ for a correlation peak of half width $T/2$ (a chip);
  * frequency: pulling in, $\tfrac12 \arg \sum_i (p_i p_{i-1}^*)^2$ over the prompts $p_i$ of successive periods
    summed over the first 30 windows (unambiguous within $\pm 1/(4 P)$ of the frequency found, P the period), then the
    turn of $\sum_i p_i^2$ from one window to the next (much quieter, within $\pm 1/(4 W)$, W the window). Squaring takes off data that turns
    prompts by 180 degrees.

Both go through `rpps.sync.track` (a rate carried, a window without a signal coasted over). The output is the samples
moved to where the tracked code starts and to 0 Hz (the oscillator's phase continuous; the carrier's phase is for a
carrier step after: rp.sync.phase.MPower), scaled to amplitude about 1. After `misses` windows without the signal it is
searched for again.

Estimates in stream.est[name]: locked, pattern, freq [Hz], delay (samples from the period grid found), rate (samples of
delay a sample), metric (prompt power over the noise's), windows, searches.
"""
from types import SimpleNamespace

import numpy as np

from .. import events
from ..base.control import anchor
from ..base.rpps import Stage
from . import track
from .pattern_search import PatternSearch, gamma_threshold
from . import settings
from ..math.fft import fft, ifft


def _cubic(x, at):
    """x at fractional positions (4-point Lagrange), zeros outside"""
    i = np.floor(at).astype(np.int64)
    u = at - i
    i = np.clip(i, 1, len(x) - 3)
    a, b, c, d = x[i - 1], x[i], x[i + 1], x[i + 2]
    return (b + 0.5*u*(c - a + u*(2*a - 5*b + 4*c - d + u*(3*(b - c) + d - a))))

def _half_width(w):
    """Samples from the peak of a waveform's autocorrelation to half its height"""
    n = len(w)
    r = np.abs(ifft(np.abs(fft(w))**2))
    r = r/r[0]
    k = int(np.argmax(r < 0.5)) if np.any(r < 0.5) else n//2
    if k <= 0:
        return 0.5
    return float(k - 1 + (r[k - 1] - 0.5)/max(r[k - 1] - r[k], 1e-12))


class PatternTrack(Stage):
    """Find a repeating code and follow its delay and frequency (see the module)

    patterns: as PatternSearch's, each with a period; freq, step, pfa: the search's (Hz)
    window: periods a tracking update takes; spacing: samples early and late of the prompt (default the code's
    correlation half width, half a chip); bw: the trackers' (rpps.sync.track); misses: windows without the signal before
    searching again
    output: "prompt" (one complex value a period, the code taken off: `sps` periods a symbol, for the steps after) or
    "samples" (the period's samples, `samples` of them a period, default as many as the period has: the first starts the
    code, for rp.symbol.Despread)
    carrier: the radio frequency [Hz] the code rate is tied to: starts the delay's rate at -freq/carrier"""
    def __init__(self, patterns, freq=0.0, step=None, pfa=1e-3, window=10, spacing=None, bw=0.25, misses=50,
                 output="prompt", samples=None, sps=2, carrier=None, name="follow"):
        self.search = PatternSearch(patterns, freq=freq, step=step, pfa=pfa, data=False, guard=None, name=name)
        periods = {p.period for p, _ in self.search.patterns.values()}
        if None in periods or len(periods) != 1:
            raise ValueError("PatternTrack: patterns that repeat, with one period")
        self.period = periods.pop()
        self.waves = {n: p.waves[p.segments[0][1]] for n, (p, _) in self.search.patterns.items()}
        if any(len(w) != self.period for w in self.waves.values()):
            raise ValueError("PatternTrack: a pattern's first segment is one period of its code")
        if output not in ("prompt", "samples"):
            raise ValueError(f"PatternTrack: output is prompt or samples, not {output!r}")
        if window < 2 or misses < 1 or sps < 1 or (spacing is not None and spacing <= 0):
            raise ValueError("PatternTrack: window 2 periods or more, misses and sps 1 or more, spacing above 0")
        self.window, self.bw, self.misses = int(window), float(bw), int(misses)
        self.spacing = None if spacing is None else float(spacing)
        self.output, self.samples = output, int(samples or self.period)
        self.sps, self.carrier, self.name = int(sps), carrier, name

    def __str__(self):
        return f"PatternTrack({', '.join(self.search.patterns)})"

    def new_state(self, meta):
        return SimpleNamespace(buf=np.zeros(0, np.complex128), base=None, k=None, code=None, started=False, prev=None, amp=0.0,
                               est={"locked": False, "windows": 0, "searches": 0})

    def step(self, x, st, meta):
        Fs = meta.Fs or 1.0
        s = self.search.searcher(Fs)
        if st.base is None:
            st.base, st.k, st.first = meta.pos, meta.pos//s.window, meta.pos
        st.buf = np.concatenate((st.buf, np.asarray(x, dtype=np.complex128)))
        out = []
        while True:
            if st.code is None:
                if not self._acquire(st, s, meta):
                    break
            elif not self._follow(st, meta, out):
                break
        keep = (st.k*s.window - s.margin) if st.code is None else int(st.d0 + st.p*self.period + st.e) - 2*self.period//8 - 8
        drop = min(max(keep - st.base, 0), len(st.buf))
        st.buf, st.base = st.buf[drop:], st.base + drop
        meta.stream.est[self.name] = dict(st.est)
        meta.op.Fs = Fs*(1 if self.output == "prompt" else self.samples)/self.period
        meta.op.sps = self.sps if self.output == "prompt" else meta.op.sps*self.samples/self.period
        return np.concatenate(out) if out else np.zeros(0, np.complex64)

    def _acquire(self, st, s, meta):
        a = st.k*s.window
        end = st.base + len(st.buf)
        reach = a + s.candidates + s.span + s.margin
        if end < reach and not (meta.flush and a + s.span <= end):
            return False
        stop = min(end, reach)
        seg = np.zeros(s.candidates + s.span + 2*s.margin, np.complex128)
        lo = max(a - s.margin, st.base)
        seg[lo - a + s.margin:stop - a + s.margin] = st.buf[lo - st.base:stop - st.base]
        found = s.scan(seg, max(st.first - a, 0), s.candidates, stop - a)
        st.est["searches"] += 1
        st.k += 1
        if found:
            h = s.refine(seg, found[0])
            w = self.waves[h["ref"].name]
            st.code = np.conj(w)/np.sum(np.abs(w)**2)
            st.half = _half_width(w)
            d0 = a + h["start"]
            if d0 < st.first + 4: # (a period starting before the samples there are to interpolate: the next)
                d0 += self.period*np.ceil((st.first + 4 - d0)/self.period)
            st.d0, st.p, st.e = float(d0), 0, 0.0
            st.delay, st.freq = track.new(), track.new()
            Fs = meta.Fs or 1.0
            rate = 0.0 if self.carrier is None else -h["freq"]*Fs/self.carrier
            track.update(st.delay, 0.0, st.d0, rate=rate)
            track.update(st.freq, h["freq"], st.d0)
            st.phase, st.at = 0.0, st.d0 # The oscillator's phase at position `at`
            st.bad, st.prev, st.pull, st.turns = 0, None, 0, 0j
            st.est.update(pattern=h["ref"].name, locked=True, freq=h["freq"]*Fs, metric=h["metric"])
            events.report("locked", h["ref"].name, step=type(self).__name__, sample=int(st.d0))
        return True

    def _correlate(self, st, starts, offsets, f):
        """Prompt correlations (periods, offsets) with the code starting at starts + offset, f cycles a sample taken off"""
        P = self.period
        n = np.arange(P)
        base = (starts[:, None] + np.asarray(offsets)[None, :]).reshape(-1) # (every code start, as a position)
        i = np.floor(base - st.base).astype(np.int64)
        if i.min() < 1 or i.max() + P + 2 > len(st.buf):
            at = starts[:, None, None] + np.asarray(offsets)[None, :, None] + n[None, None, :]
            y = _cubic(st.buf, at - st.base)
            y = y*np.exp(-1j*(st.phase + 2*np.pi*f*(at - st.at)))
            return y @ st.code
        # The code starts the same fraction of a sample after a sample at every one of its samples: the interpolation
        # is four taps (the same for the whole period), the oscillator one turn a sample times one at the start
        u = (base - st.base - i)[:, None]
        taps = (-0.5*u*(1 - u)**2, 1 - 2.5*u**2 + 1.5*u**3, 0.5*u*(1 + 4*u - 3*u**2), -0.5*u**2*(1 - u))
        w = st.code*np.exp(-2j*np.pi*f*n)
        rows = np.lib.stride_tricks.sliding_window_view(st.buf, P)
        out = np.zeros(len(base), np.complex128)
        for k in range(4):
            out += taps[k][:, 0]*(rows[i - 1 + k] @ w)
        out *= np.exp(-1j*(st.phase + 2*np.pi*f*(base - st.at)))
        return out.reshape(len(starts), -1)

    def _follow(self, st, meta, out):
        P, Fs = self.period, meta.Fs or 1.0
        end = st.base + len(st.buf)
        delta = self.spacing if self.spacing is not None else st.half
        count = self.window
        nominal = st.d0 + (st.p + np.arange(count))*P
        starts = nominal + track.at(st.delay, nominal)
        if np.any(starts + P + P//2 + 3 > end): # (the noise is measured half a period on)
            if not meta.flush:
                return False
            count = int(np.sum(starts + P + delta + 3 <= end)) # The stream's end: the periods left
            if not count:
                return False
            nominal, starts = nominal[:count], starts[:count]
        f = track.at(st.freq, nominal.mean())
        c = self._correlate(st, starts, (-delta, 0.0, delta, P//2), f)
        noise = float(np.mean(np.abs(c[:, 3])**2))
        power = np.mean(np.abs(c[:, :3])**2, axis=0)
        metric = float(power[1]/max(noise, 1e-30))
        good = metric >= gamma_threshold(count, 1e-3)
        mid = float(nominal.mean())
        if good:
            early, late = (np.sqrt(max(power[i] - noise, 0.0)) for i in (0, 2))
            width = 2*st.half
            err = float((width - delta)*(late - early)/max(late + early, 1e-30))
            track.update(st.delay, track.at(st.delay, mid) + float(np.clip(err, -delta, delta)), mid, bw=self.bw)
            if st.pull < settings.follow.PULL_IN: # Pulling in: the turn from period to period, summed over the first windows
                if count > 1:
                    st.turns += np.sum((c[1:, 1]*np.conj(c[:-1, 1]))**2)
                    st.pull += 1
                    if st.pull == settings.follow.PULL_IN:
                        track.update(st.freq, f + float(np.angle(st.turns))/(4*np.pi*P), mid, bw=0.5)
                        st.freq.rate = 0.0
            elif st.prev is not None and count == self.window:
                # Against the window before: the squared prompts' turn from its middle to this one's, each window's
                # oscillator at its own frequency (+-1/(4 windows) unambiguous)
                before, f_before = st.prev
                turn = np.sum(c[:, 1]**2)*np.conj(before)
                track.update(st.freq, 0.5*(f + f_before) + float(np.angle(turn))/(4*np.pi*count*P), mid, bw=self.bw/2)
            st.bad = 0
        else:
            track.miss(st.delay, mid)
            track.miss(st.freq, mid)
            st.bad += 1
        starts = nominal + track.at(st.delay, nominal)
        f = track.at(st.freq, mid)
        # The oscillator on from where it was, at the frequency now
        amp = float(np.sqrt(max(power[1] - noise, 0.1*noise, 1e-30)))
        if good or not st.amp:
            st.amp = amp if not st.amp else st.amp + 0.25*(amp - st.amp)
        prompts = self._correlate(st, starts, (0.0,), f)[:, 0]
        st.prev = (np.sum(prompts**2), f) if good and st.pull >= settings.follow.PULL_IN else None
        if self.output == "prompt":
            y = prompts
        else:
            step = P/self.samples*(1 + st.delay.rate)
            at = (starts[:, None] + step*np.arange(self.samples)[None, :]).reshape(-1)
            y = _cubic(st.buf, at - st.base)*np.exp(-1j*(st.phase + 2*np.pi*f*(at - st.at)))
        if st.p == 0: # The first output since the code was found: its period's place in the input, for positions after
            ratio = (1 if self.output == "prompt" else self.samples)/P
            if not st.started: # The stream's first: placed at the period it starts on, counting on from there
                st.started = True
                meta.stream.out_pos[self] = int(round(starts[0]*ratio))
            anchor(meta, self, int(round(starts[0])), sum(map(len, out)), ratio)
        out.append((y/st.amp).astype(np.complex64))
        new_at = float(st.d0 + (st.p + count)*P)
        st.phase = (st.phase + 2*np.pi*f*(new_at - st.at)) % (2*np.pi)
        st.at = new_at
        st.p += count
        st.e = float(track.at(st.delay, new_at))
        st.est.update(locked=good, freq=f*Fs, delay=st.e, rate=float(st.delay.rate), metric=metric,
                      windows=st.est["windows"] + 1)
        if st.bad >= self.misses: # Searched for again, in the samples from here on only (whatever the block cut)
            s = self.search.searcher(Fs)
            st.code = None
            st.k = -(-(int(new_at) + s.margin + 1)//s.window)
            st.first = st.k*s.window
            st.est["locked"] = False
            events.report("lost", "the pattern", step=type(self).__name__, sample=int(new_at))
        return True


class FollowTx(Stage):
    """The transmit side of a PatternTrack: each value (a period's prompt) times one period of the code, so the output is
    the code at its own rate, carrying the data a period at a time (`pattern` a rp.sequence.Pattern that repeats)

        chips = prompts + rp.sync.FollowTx(rp.sequence.load("pattern/gps_l1ca", prn=3, sps=2))   # 1 kHz in, 2.046 MS/s out

    pilot: a component with no data sent with it (rp.sync.Pilot: GPS L5's Q5, L2C's CL code), from the stream's first
    sample (a code epoch)"""
    def __init__(self, pattern, name="follow", pilot=None):
        if pattern.period is None:
            raise ValueError(f"FollowTx: {pattern.name} does not repeat")
        self.wave = np.asarray(pattern.waves[pattern.segments[0][1]], np.complex64)
        if len(self.wave) != pattern.period:
            raise ValueError("FollowTx: a pattern's first segment is one period of its code")
        self.rate, self.name, self.pilot = pattern.rate, name, pilot

    def __str__(self):
        return f"FollowTx({self.name})"

    def pos_rate(self, decode):
        return float(len(self.wave)) # (a value a code period: the samples of its code)

    def new_state(self, meta):
        return SimpleNamespace(at=0)

    def step(self, x, st, meta):
        n = len(self.wave)
        y = (np.asarray(x, np.complex64)[:, None]*self.wave[None, :]).reshape(-1)
        Fs = (meta.Fs or 1.0)*n
        if self.rate is not None and abs(Fs - self.rate) > 1e-6*self.rate:
            raise ValueError(f"FollowTx({self.name}): a value a code period is {self.rate/n:g}/s, not {meta.Fs:g}")
        meta.op.Fs, meta.op.sps = Fs, (meta.sps or 1)*n
        if self.pilot is not None:
            y = self.pilot.add(y, st.at, inplace=True)
        st.at += len(y)
        return y


class Pilot:
    """A component a transmitter sends with no data, beside the one that carries it: `code` (+-1 chips, `sps` samples
    each) over and over, each of its periods times the next of `overlay`'s chips (a Neuman-Hofman code; None: none),
    turned `turn` degrees. mode "add": summed with the data's samples (in quadrature: GPS L5's Q5, lagging by 90 degrees,
    turn -90); "alternate": in the second half of each of its chips, the data in the first (GPS L2C's CL chips between
    the CM ones). The code may be complex (a quadrature PN pair: cdma2000's pilot); `gain` its amplitude"""
    def __init__(self, code, sps, overlay=None, turn=0.0, mode="add", gain=1.0):
        code = np.asarray(code).reshape(-1)
        self.code = code.astype(np.complex64 if np.iscomplexobj(code) else np.float32)
        self.overlay = None if overlay is None else np.asarray(overlay, np.float32).reshape(-1)
        self.sps, self.mode = int(sps), mode
        self.factor = np.complex64(float(gain)*np.exp(1j*np.pi/180*float(turn)))
        if mode not in ("add", "alternate") or self.sps < 1 or (mode == "alternate" and self.sps % 2):
            raise ValueError(f"Pilot: mode is \"add\" or \"alternate\" (an even sps), not {mode!r} with sps {sps}")

    def add(self, y, at, inplace=False):
        """y, whose first sample is the stream's `at`-th, with the pilot (a piece at a time: a long y's indices are not
        all held at once). inplace: y is complex64 and the caller's own to change: the pilot is added into it, so a long
        one is never held twice"""
        n = settings.follow.PILOT_PIECE
        if len(y) <= n:
            return self._add(y, at)
        out = y if inplace else np.empty(len(y), np.complex64)
        for a in range(0, len(y), n):
            out[a:a + n] = self._add(y[a:a + n], at + a)
        return out

    def _add(self, y, at):
        i = at + np.arange(len(y))
        j = i//self.sps # (the pilot's chips)
        v = self.code[j % len(self.code)]
        if self.overlay is not None:
            v = v*self.overlay[(j//len(self.code)) % len(self.overlay)]
        v = v*self.factor
        if self.mode == "add":
            return (y + v).astype(np.complex64)
        return np.where(i % self.sps >= self.sps//2, v, y).astype(np.complex64)


class PilotTx(Stage):
    """A transmitter's pilot beside what it is given (rpps.sync.Pilot), from the stream's first item: the transmit side
    of a sync step that finds frames by it (cdma2000's and UMTS's pilots under the channels they carry)

        chips = scrambled + rp.sync.PilotTx(rp.sync.Pilot(pn, 1, gain=2.8))"""
    def __init__(self, pilot, name="pilot"):
        self.pilot, self.name = pilot, name

    def __str__(self):
        return f"PilotTx({self.name})"

    def new_state(self, meta):
        return SimpleNamespace(at=0)

    def step(self, x, st, meta):
        y = self.pilot.add(np.asarray(x, np.complex64), st.at)
        st.at += len(y)
        return y
