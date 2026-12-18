"""Run-length timing of on-off keying: the dot clock estimated from how long the line is on and off, and each run
classified in dot units

    units = envelope + rp.sync.RunTiming(unit=(0.03, 0.2))     # one value per dot unit: 1 on, 0 off
    levels = units + rp.sync.RunTimingTx(sps=400)              # a unit held for 400 samples

For keying whose elements are a few whole units long (Morse: a dot 1, a dash 3; gaps of 1, 3 and 7), sent by hand or
machine at a speed that is not known. The output is the keying redrawn on the unit grid (a dash as 1, 1, 1), which a
prefix-code table reads (`rpps.link.text`).
"""
from types import SimpleNamespace

import numpy as np

from .. import _strings
from ..base import Stage
from ..base.control import anchor
from ..base.types import Rep

_s = _strings.of(__name__)

class RunTiming(Stage):
    """Envelope (real, or complex: its magnitude) to one value per dot unit, 1.0 on and 0.0 off

    unit: (shortest, longest) dot, seconds. on, off: the lengths a run may have, in units; an off run longer than the
    longest comes out as the longest. skew: how much longer than whole units the on runs are (and the off runs shorter),
    in units, for a transmitter or detector that holds each mark on past its end. lead: units of off given before the
    first mark, for keying whose frames are found by the silence ahead of them. smooth: the moving average over the envelope, as a fraction of the shortest unit.
    window: seconds of envelope one threshold is set over (with the window before it): halfway between its low and high
    levels (the 5th and 99th percentiles), with hysteresis. A window is all off (noise) unless the samples either side of
    halfway have means `gate` pooled standard deviations apart: two levels, not one spread.
    group, history: the unit is estimated once every `group` runs, from the last `history` of them: the value that
    makes them closest (in log length) to whole allowed lengths, the longest such value when several do (all dots reads
    as dots only once a dash or a longer gap is among them), held near the last estimate.

    So the output is behind by a window and a group of runs; a flush gives the rest. Block independent: windows are at
    absolute positions and groups counted in runs. `stream.est[name]`: "unit" (seconds), "runs", "glitches" (runs
    shorter than 0.4 of the shortest unit, merged into their neighbors). Units come out at a nominal rate (the
    geometric mean of `unit`); positions follow each run's start.
    """
    def __init__(self, unit=(0.02, 0.3), on=(1, 3), off=(1, 3, 7), smooth=0.5, window=2.0, gate=4.5, group=12,
                 history=48, name="runs", skew=0.0, lead=0):
        lo, hi = float(unit[0]), float(unit[1])
        if not 0 < lo <= hi:
            raise ValueError(_s.unit_is_shortest_longest_dot_in())
        self.unit, self.on, self.off = (lo, hi), np.asarray(on, float), np.asarray(off, float)
        self.smooth, self.window, self.gate = float(smooth), float(window), float(gate)
        self.group, self.history, self.name = int(group), int(history), name
        self.skew, self.lead = float(skew), int(lead)
        if not -0.5 < self.skew < 0.5:
            raise ValueError(_s.skew_is_under_half_a_unit())

    def __str__(self):
        return f"RunTiming({self.unit[0]:g}..{self.unit[1]:g} s)"

    def takes(self, encode=True):
        return {Rep.SAMPLES}

    def new_state(self, meta):
        W = max(int(round(self.window*meta.Fs)), 16)
        M = max(int(round(self.smooth*self.unit[0]*meta.Fs)), 1)
        return SimpleNamespace(W=W, M=M, held=np.zeros(0, np.float64), tail=np.zeros(M - 1), pos=0, prev=None, level=0,
                               raw=None, run=None, done=[], seen=[], unit=None, origin=None, out=0, runs=0, glitches=0)

    def step(self, samples, st, meta):
        if st.origin is None:
            st.origin = meta.pos
        x = np.abs(np.asarray(samples)).astype(np.float64) if np.iscomplexobj(samples) else \
            np.asarray(samples, np.float64)
        st.held = np.concatenate((st.held, x))
        out = []
        while len(st.held) >= st.W:
            self._window(st, st.held[:st.W], meta.Fs, out, meta)
            st.held = st.held[st.W:]
        if meta.flush:
            if len(st.held):
                self._window(st, st.held, meta.Fs, out, meta)
                st.held = st.held[:0]
            self._finish(st, meta.Fs, out, meta)
        meta.op.Fs = 1/np.sqrt(self.unit[0]*self.unit[1])
        meta.op.sps = 1
        meta.stream.est[self.name] = dict(unit=st.unit, runs=st.runs, glitches=st.glitches)
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)

    def _window(self, st, env, Fs, out, meta):
        """A window's samples: smoothed, thresholded, cut into runs"""
        M = st.M
        padded = np.concatenate((st.tail, env))
        y = np.convolve(padded, np.ones(M)/M, "valid")
        st.tail = padded[len(padded) - (M - 1):]
        both = y if st.prev is None else np.concatenate((st.prev, y))
        st.prev = y
        lo, hi = np.percentile(both, (5, 99))
        upper = both > (lo + hi)/2
        a, b = both[~upper], both[upper]
        apart = 0.0
        if len(a) and len(b):
            spread = np.sqrt((len(a)*a.var() + len(b)*b.var())/len(both))
            apart = (b.mean() - a.mean())/max(spread, 1e-12)
        if apart < self.gate:
            state = np.zeros(len(y), np.int8)
        else:
            mark = np.where(y > lo + 0.55*(hi - lo), 1, np.where(y < lo + 0.45*(hi - lo), 0, -1))
            last = np.where(mark >= 0, np.arange(len(y)), -1)
            last = np.maximum.accumulate(last) # (no out=: numpy 2.3.0-2.3.4 leak it. tests/unit/policy/test_numpy_out.py)
            state = np.where(last >= 0, mark[np.maximum(last, 0)], st.level).astype(np.int8)
        st.level = int(state[-1])
        # Runs: the open one ([value, length, start]) goes on until the level changes
        change = np.flatnonzero(np.diff(state)) + 1
        starts = np.concatenate(([0], change))
        lengths = np.diff(np.concatenate((starts, [len(state)])))
        for a, n, v in zip(starts, lengths, state[starts]):
            if st.raw is not None and st.raw[0] == v:
                st.raw[1] += int(n)
                continue
            if st.raw is not None:
                self._closed(st, st.raw, Fs, out, meta)
            st.raw = [int(v), int(n), st.pos + int(a)]
        st.pos += len(state)

    def _closed(self, st, run, Fs, out, meta):
        """A run has ended: merged into the one before when it is a glitch"""
        if st.run is None:
            st.run = list(run)
        elif run[0] == st.run[0]:
            st.run[1] += run[1]
        elif run[1] < 0.4*self.unit[0]*Fs:
            st.run[1] += run[1]
            st.glitches += 1
        else:
            self._take(st, st.run, Fs, out, meta)
            st.run = list(run)

    def _take(self, st, run, Fs, out, meta):
        if not st.runs and not st.done and not run[0]: # (the silence before the first mark)
            return
        st.done.append(tuple(run))
        if len(st.done) >= self.group:
            self._classify(st, Fs, out, meta)

    def _finish(self, st, Fs, out, meta):
        if st.raw is not None:
            self._closed(st, st.raw, Fs, out, meta)
            st.raw = None
        if st.run is not None:
            if st.run[0]:
                self._take(st, st.run, Fs, out, meta)
                st.done.append((0, None, st.pos)) # the gap that ends the last character
            elif st.done or st.runs:
                st.done.append((0, None, st.run[2]))
            st.run = None
        if st.done:
            self._classify(st, Fs, out, meta)

    def _estimate(self, st, Fs):
        runs = st.seen[-self.history:]
        lo, hi = self.unit[0]*Fs, self.unit[1]*Fs
        grid = np.exp(np.linspace(np.log(lo), np.log(hi), 1 + int(np.ceil(np.log(hi/lo)/0.01))))
        cost = np.zeros(len(grid))
        count = np.zeros(len(grid))
        for value in (1, 0):
            n = np.array([r[1] for r in runs if r[0] == value], float)
            if not len(n):
                continue
            allowed = self.on if value else self.off
            units = np.maximum(n[:, None]/grid[None, :] - (self.skew if value else -self.skew), 1e-3)
            e = np.min(np.log(units[:, :, None]/allowed[None, None, :])**2, axis=2)
            long = np.zeros(e.shape, bool) if value else n[:, None] > grid[None, :]*allowed.max()
            cost += np.where(long, 0.0, np.minimum(e, 0.25)).sum(axis=0)
            count += (~long).sum(axis=0)
        cost = cost/np.maximum(count, 1) + np.where(count == 0, 1.0, 0.0)
        if st.unit is not None:
            cost += 0.01*np.log(grid/(st.unit*Fs))**2
        good = np.flatnonzero(cost <= cost.min() + 0.004)
        # The longest of the near-best fits, then the best within its neighbourhood
        top = grid[good[-1]]
        near = good[grid[good] >= top/1.25]
        return float(grid[near[np.argmin(cost[near])]])/Fs

    def _classify(self, st, Fs, out, meta):
        measured = [r for r in st.done if r[1] is not None]
        if measured:
            st.seen = (st.seen + measured)[-self.history:]
            st.unit = self._estimate(st, Fs)
        for value, n, start in st.done:
            allowed = self.on if value else self.off
            if n is None:
                units = int(allowed.max())
            else:
                u = n/(st.unit*Fs) - (self.skew if value else -self.skew)
                units = int(allowed[np.argmin(np.abs(np.log(allowed/max(u, 1e-9))))])
            anchor(meta, self, st.origin + start, sum(len(o) for o in out))
            if self.lead and not st.runs:
                out.append(np.zeros(self.lead))
            out.append(np.full(units, float(value)))
            st.runs += 1
        st.done = []

class RunTimingTx(Stage):
    """Unit values (1 on, 0 off, as symbols) held for `sps` samples each, edges raised-cosine over `ramp` of a unit; the
    output's sample rate is the units' rate (the data's Fs) times sps. hold: each mark is held on this fraction of a unit
    into the off unit after it (what RunTiming's `skew` reads back)"""
    def __init__(self, sps, ramp=0.2, hold=0.0):
        self.sps, self.ramp = int(sps), float(ramp)
        self.hold = int(round(float(hold)*self.sps))
        if not 0 <= self.hold < self.sps:
            raise ValueError(_s.hold_is_0_to_under_one())
        if self.sps < 1:
            raise ValueError(_s.sps_is_the_samples_of_a())

    def __str__(self):
        return f"RunTimingTx({self.sps})"

    def takes(self, encode=True):
        return {Rep.SYMBOLS}

    def new_state(self, meta):
        m = max(int(round(self.ramp*self.sps)), 1)
        w = np.sin(np.pi*(np.arange(m) + 0.5)/m)
        return SimpleNamespace(w=w/w.sum(), tail=np.zeros(m - 1), held=np.zeros(self.hold, bool))

    def step(self, samples, st, meta):
        x = np.repeat(np.abs(np.asarray(samples)) > 0.5, self.sps)
        if self.hold:
            past = np.concatenate((st.held, x))
            st.held = past[len(past) - self.hold:]
            count = np.concatenate(([0], np.cumsum(past))) # (on wherever one of the last hold+1 samples was)
            x = count[self.hold + 1:] > count[:len(x)]
        x = x.astype(np.float64)
        m = len(st.w)
        padded = np.concatenate((st.tail, x))
        if meta.flush:
            padded = np.concatenate((padded, np.zeros(m - 1)))
        y = np.convolve(padded, st.w, "valid") if len(padded) >= m else np.zeros(0)
        st.tail = padded[len(padded) - (m - 1):]
        meta.op.Fs, meta.op.sps = meta.Fs*self.sps, self.sps
        meta.delay += (m - 1)/2/(meta.Fs*self.sps)
        return y.astype(np.float32)
