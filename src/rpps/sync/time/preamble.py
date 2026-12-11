"""Symbol timing from a preamble that comes at any time: each find places the grid for what follows it (rpps.sync)"""
from types import SimpleNamespace

import numpy as np

from ...base import Stage
from ...base.control import anchor, publish
from ...errors import ConfigError
from .. import settings

class PreambleTiming(Stage):
    """Symbol timing and framing of frames sent whenever there is one, each with a preamble: samples in, one a symbol
    out from the first preamble on, the grid placed anew at every preamble found and the frame's start published

        # Mode S: 16 half-microsecond pulse positions, then pulse position bits, at 4 samples a position
        chips = magnitude + rp.sync.time.PreambleTiming([1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0], sps=4)

    For on-off keying and other real signals whose transmitters share no clock (a pulse position channel with many
    senders): no estimate carries from one frame to the next, and unlike a burst gate nothing between frames is dropped.
    The word is the preamble's symbol values (its mean is taken off). It is found where the correlation coefficient of
    the word and the samples a symbol apart reaches `gate`, at the offset within `len(word)` samples either side where
    the two match with the most energy (the middle of the offsets that match about as well: a flat pulse ties over its
    width). From there on the symbols are every `sps`-th sample, the preamble's own first,
    until the next find; before the first find nothing comes out. Each find publishes `{"frame": k}` at its position, as
    a `Delimiter` does, so a profile's later steps start their frame there: the preamble need not slice into exact bits,
    which half a symbol of timing error or a low level spoils long before the correlation does.

    hold: symbols of the longest frame. For that long after a find, only one clearly stronger moves the grid
    (settings.preamble.CAPTURE): the end of a frame and the silence after it can look like a preamble of the same level,
    and a stronger transmitter over a weaker one still takes it.

    sps: samples per symbol, an integer (None: the stream's); 4 or more places the grid within an eighth of a symbol.
    The frame's length does not matter and the clock is not tracked within it (a frame short enough that its clock error
    is a fraction of a symbol: 120 us at 50 ppm is 6 ns).
    """
    def __init__(self, word, sps=None, gate=None, hold=0, name="preamble"):
        w = np.real(np.asarray(word)).astype(np.float64)
        if w.ndim != 1 or len(w) < 2 or not np.any(w - w.mean()):
            raise ConfigError("PreambleTiming: a word of 2 or more symbols, not constant")
        self.word = w - w.mean()
        self.high = np.flatnonzero(self.word > 0)
        beside = set(self.high - 1) | set(self.high) | set(self.high + 1)
        self.quiet = [k for k in range(len(w)) if k not in beside] or np.flatnonzero(self.word < 0).tolist()
        self.sps = None if sps is None else int(sps)
        self.hold, self.name = int(hold), name
        self.gate = float(settings.preamble.GATE if gate is None else gate)

    def __str__(self):
        return f"PreambleTiming({len(self.word)})"

    def new_state(self, meta):
        sps = self.sps or meta.isps
        # buf: samples from absolute index `base`; next: the grid's next instant; done: candidates decided up to here
        return SimpleNamespace(sps=sps, buf=np.zeros(0), base=meta.pos, next=meta.pos, done=meta.pos, until=meta.pos, level=0.0, k=0)

    def _match(self, x, sps):
        """(index, coefficient, correlation) of the word with x[n], x[n + sps], ... at every n that passes the screen:
        every high symbol's sample over every quiet one's (a symbol with no high neighbour). The screen is a few
        comparisons a sample and leaves about a hundredth of noise, where the coefficient is worth working out"""
        L = len(self.word)
        n = len(x) - (L - 1)*sps
        if n <= 0:
            return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
        low = x[self.high[0]*sps:][:n]
        for k in self.high[1:]:
            low = np.minimum(low, x[k*sps:][:n])
        keep = np.ones(n, bool)
        for k in self.quiet:
            keep &= x[k*sps:][:n] < low
        at = np.flatnonzero(keep)
        v = x[at[:, None] + sps*np.arange(L)]
        corr = v @ self.word
        norm = np.sqrt(np.maximum(((v - v.mean(axis=1, keepdims=True))**2).sum(axis=1), 0)*np.dot(self.word, self.word))
        return at, np.divide(corr, norm, out=np.zeros_like(corr), where=norm > 1e-12), corr

    def step(self, samples, st, meta):
        sps, L = st.sps, len(self.word)
        guard = L # Samples either side a find is the best of
        st.buf = np.concatenate((st.buf, np.real(np.asarray(samples)).astype(np.float64)))
        end = st.base + len(st.buf)
        # Candidates whose neighbourhood is all in: the finds before `limit` are final
        limit = end if meta.flush else max(end - (L - 1)*sps - guard, st.done)
        finds = []
        if limit > st.done:
            lo = max(st.done - guard, st.base)
            at, coef, corr = self._match(st.buf[lo - st.base:], sps)
            good = coef >= self.gate
            at, corr = at[good] + lo, corr[good]
            for j in range(np.searchsorted(at, st.done), np.searchsorted(at, limit)):
                f, c = int(at[j]), float(corr[j])
                before, after = np.searchsorted(at, f - guard), np.searchsorted(at, f + guard, "right")
                if c > corr[before:j].max(initial=-np.inf) and c >= corr[j + 1:after].max(initial=-np.inf):
                    # The middle of the samples that match as well: a flat pulse ties over all of its width
                    near = at[before:after][corr[before:after] >= settings.preamble.PLATEAU*c]
                    f = int(near[np.abs(near - f) < sps].mean() + 0.5)
                    if f >= st.until or c > settings.preamble.CAPTURE*st.level:
                        finds.append(f)
                        # (two symbols short: a frame sent right after is not in the one before)
                        st.until, st.level = f + max(self.hold - 2, 0)*sps, c
            st.done = limit
        out, count = [], 0
        for f, stop in [(f, f - sps//2) for f in finds] + [(None, limit if meta.flush else limit - sps//2)]:
            at = np.arange(st.next, min(stop, end), sps)
            if st.k: # (nothing before the first find)
                out.append(st.buf[at - st.base])
                count += len(at)
            st.next += len(at)*sps
            if f is not None:
                st.next = f
                publish(meta, self, {"frame": st.k}, at=f, out=count)
                anchor(meta, self, f, count)
                st.k += 1
        meta.stream.est[self.name] = {"frames": st.k}
        keep = max(min(st.next, st.done - guard), st.base)
        st.buf, st.base = st.buf[keep - st.base:], keep
        meta.op.Fs, meta.op.sps = meta.Fs/sps, 1
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)
