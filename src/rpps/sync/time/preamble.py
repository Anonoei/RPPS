"""Symbol timing from a preamble that comes at any time: each find places the grid for what follows it (rpps.sync)"""
from types import SimpleNamespace

import numpy as np

from ... import _accel
from ...base import Stage
from ...base.control import anchor, publish
from ...errors import ConfigError
from .. import settings

# A pair's two symbols as a state: a 0 bit, a 1 bit, and silence (past a frame's end, and silent from there on)
_PAIR = np.array([[0, 1], [1, 0], [0, 0]], np.float64)

def _pair_path(cost, end):
    """The cheapest path of three states, a 0 bit, a 1 bit and silence from there to the end, over cost (K, 9) of every
    (before, this) pair of states and `end` after the last: the states (K). The C++ `pair_path` is the same loop"""
    a, b, off, back = 0.0, 0.0, np.inf, []
    for k, (c00, c01, c02, c10, c11, c12, _, _, c22) in enumerate(cost.tolist()):
        if k == 0: # (from the word, whatever the state before)
            a, b, off = c00, c01, c02
            back.append((0, 0, 0))
            continue
        i, j = b + c10 < a + c00, b + c11 < a + c01
        quiet = (a + c02, b + c12, off + c22)
        q = quiet.index(min(quiet))
        a, b, off = b + c10 if i else a + c00, b + c11 if j else a + c01, quiet[q]
        back.append((int(i), int(j), q))
    last = [a + end[0], b + end[1], off + end[2]]
    state = last.index(min(last))
    states = np.zeros(len(back), np.uint8)
    for k in range(len(back) - 1, -1, -1):
        states[k] = state
        state = back[k][state]
    return states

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

    pairs: pulse position modulation. The symbols after the word come in pairs, one of each on. With the grid on the
    pulses a pair compared tells the bit, and the samples come out as they are. But a pulse as short as the receiver's
    sample spreads into its neighbours, and half a sample off a run of equal bits reads flat, the bits told only where
    they change: so the pulse as this frame's preamble received it (a symbol either side) is fitted, and where it spills
    into them (settings.preamble.SPILL, SPILL_NOISE) the frame's symbols come out decided (1 or 0), the bits the most
    likely sequence through the fit at two instants a symbol (a Viterbi whose states are a 0, a 1, and silence from there to the end, so a
    frame shorter than `hold` ends where it does). A frame comes out when all `hold` symbols are in, or the next one is
    found. `hold` is then the longest frame, not every frame's length: after one that has been silent for a pair (under
    settings.preamble.FADE of a pulse as the preamble had them) a preamble found takes the grid however weak.

    above: of an on-off envelope: a find's pulses (the word's high symbols) are this many times the quiet level, or it is
    not one. The correlation coefficient says nothing of level, and noise takes the word's shape often enough that finds in
    it cost more than the frames. The quiet level is the receiver's floor, which stays while frames come and go: what
    settings.preamble.QUIET of a stretch of settings.preamble.AROUND symbols are under, the least over the find's stretch
    and the settings.preamble.BEHIND before it (stretches back to back from the stream's first sample).

    sps: samples per symbol, an integer (None: the stream's); 4 or more places the grid within an eighth of a symbol.
    The frame's length does not matter and the clock is not tracked within it (a frame short enough that its clock error
    is a fraction of a symbol: 120 us at 50 ppm is 6 ns).
    """
    def __init__(self, word, sps=None, gate=None, hold=0, name="preamble", pairs=False, above=None):
        w = np.real(np.asarray(word)).astype(np.float64)
        if w.ndim != 1 or len(w) < 2 or not np.any(w - w.mean()):
            raise ConfigError("PreambleTiming: a word of 2 or more symbols, not constant")
        self.mean, self.word = w.mean(), w - w.mean()
        self.high = np.flatnonzero(self.word > 0)
        beside = set(self.high - 1) | set(self.high) | set(self.high + 1)
        self.quiet = [k for k in range(len(w)) if k not in beside] or np.flatnonzero(self.word < 0).tolist()
        self.sps = None if sps is None else int(sps)
        self.hold, self.name = int(hold), name
        self.gate = float(settings.preamble.GATE if gate is None else gate)
        self.pairs = bool(pairs)
        self.above = None if above is None else float(above)
        if self.pairs:
            if self.hold < len(w) + 2:
                raise ConfigError("PreambleTiming: pairs needs hold, the word's symbols and the pairs after them")
            # Rows: the symbols 1 .. len - 2 (what is around the word aside), each a symbol either side and the level beneath
            self.rows = np.stack((w[:-2], w[1:-1], w[2:], np.ones(len(w) - 2)), axis=1)
            self.fit = np.linalg.pinv(self.rows)
            silent = np.flatnonzero((w[:-1] == 0) & (w[1:] == 0))
            self.silent = int(silent[0]) if len(silent) else len(w) # Symbols of the word before it is silent for two
            self.ones = float(w.sum())
            # (9 branches of (state before, state), 2 symbols they settle, the 3 chips a symbol holds): from a pair, or
            # (the first) from the word's end
            chips = np.concatenate((np.repeat(_PAIR, 3, axis=0), np.tile(_PAIR, (3, 1))), axis=1)
            after = chips.copy()
            after[:, :2] = w[-2:]
            self.branch = np.stack((chips[:, 0:3], chips[:, 1:4]))
            self.first = np.stack((after[:, 0:3], after[:, 1:4]))

    def __str__(self):
        return f"PreambleTiming({len(self.word)})"

    def new_state(self, meta):
        sps = self.sps or meta.isps
        # buf: samples from absolute index `base`; next: the grid's next instant; done: candidates decided up to here
        # held: finds not yet passed on (pairs); start: the find the grid is on; frame: it too, while its pairs are to decide
        return SimpleNamespace(sps=sps, buf=np.zeros(0), base=meta.pos, next=meta.pos, done=meta.pos, until=meta.pos, level=0.0, k=0,
                               held=[], frame=None, start=meta.pos, last=meta.pos, origin=meta.pos, floors=np.zeros(0), floor0=0)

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

    def _quiet(self, st, flush):
        """The quiet level of every stretch now in (a symbol's sample each), and of what is left at the end"""
        sps, S = st.sps, settings.preamble.AROUND
        have = st.floor0 + len(st.floors)
        start = st.origin + have*S*sps - st.base
        v = st.buf[start::sps]
        n = (len(st.buf) - start)//(S*sps)
        at = int(settings.preamble.QUIET*(S - 1))
        if n > 0:
            st.floors = np.concatenate((st.floors, np.partition(v[:n*S].reshape(n, S), at, axis=1)[:, at]))
        if flush:
            rest = v[max(n, 0)*S:]
            if len(rest):
                at = int(settings.preamble.QUIET*(len(rest) - 1))
                st.floors = np.append(st.floors, np.partition(rest, at)[at])

    def _stands(self, st, at):
        """Whether the word's pulses at each of `at` stand `above` times over the quiet level there"""
        if not len(at) or not len(st.floors):
            return np.ones(len(at), bool)
        behind = settings.preamble.BEHIND
        padded = np.concatenate((np.full(behind, np.inf), st.floors))
        floor = np.lib.stride_tricks.sliding_window_view(padded, behind + 1).min(axis=1)
        high = at[:, None] - st.base + st.sps*self.high
        k = (at - st.origin)//(settings.preamble.AROUND*st.sps) - st.floor0
        return st.buf[high].mean(axis=1) >= self.above*floor[k]

    @staticmethod
    def _peaks(at, corr, guard):
        """Which of the candidates match with the most energy of those within `guard` samples (the first of equals)"""
        peak = np.ones(len(at), bool)
        for k in range(1, len(at)): # (neighbours k candidates apart; `at` ascends, so none further once none is this near)
            near = at[k:] - at[:-k] <= guard
            if not near.any():
                break
            peak[k:] &= ~near | (corr[k:] > corr[:-k])
            peak[:-k] &= ~near | (corr[:-k] >= corr[k:])
        return peak

    def _length(self, st, f, n):
        """Symbols of the frame at `f`, of at most `n`: up to its first pair with neither of the two on"""
        sps, L = st.sps, len(self.word)
        K = (n - L)//2
        if K <= 0:
            return n
        at = f - st.base + sps*np.arange(n)
        x = np.zeros(n)
        x[at < len(st.buf)] = st.buf[at[at < len(st.buf)]]
        pulse = x[:L].sum()/self.ones # The word's energy over its pulses, however they were sampled
        quiet = np.flatnonzero(x[L:L + 2*K:2] + x[L + 1:L + 2*K:2] < settings.preamble.FADE*pulse)
        return L + 2*int(quiet[0]) if len(quiet) else n

    def _after(self, st, last, f):
        """Whether the find at `f` follows the frame at `last`, one shorter than the longest: from where that is silent, or
        sent right after it (its own word the silence). A word made up of that frame's last pulses and the next one's, or of
        noise, would cut its end off: so data follows the find (its first two pairs on), and one that starts before the
        silence has pulses like that frame's"""
        sps = st.sps
        n = min((f - last)//sps + self.silent + 5, self.hold) # (to the new word's first silent pair)
        length = self._length(st, last, n)
        L = len(self.word)
        if length >= n or f < last + (length - self.silent - 3)*sps or self._length(st, f, L + 4) < L + 4:
            return False
        if f >= last + length*sps:
            return True
        high = np.flatnonzero(self.word > 0)
        before = st.buf[last - st.base + sps*high].sum()/len(high)
        return st.buf[f - st.base + sps*high].min() >= settings.preamble.TOUCH*before

    def _pairs(self, st, f, n):
        """The first `n` symbols of the frame at `f`: the pairs after the word decided, from the samples held"""
        sps, L = st.sps, len(self.word)
        K = (n - L)//2
        if K <= 0:
            return None
        def taken(d):
            """The symbols -2 .. L + 2K - 1, `d` samples off the grid; past the buffer is silence"""
            at = f - st.base + d + sps*np.arange(-2, L + 2*K)
            inside = (at >= 0) & (at < len(st.buf))
            v = np.zeros(len(at))
            v[inside] = st.buf[at[inside]]
            return v
        x = [taken(0)]
        h = self.fit @ x[0][3:L + 1]
        # A grid on the pulses: a pair compared is the better detector, the fit's noise aside
        miss = x[0][3:L + 1] - self.rows @ h
        noise = np.sqrt((miss*miss).sum()/max(len(miss) - 4, 1))
        if max(abs(h[0]), abs(h[2])) < settings.preamble.SPILL*h[1] + settings.preamble.SPILL_NOISE*noise:
            return None
        if sps > 1: # Half a symbol to the side away from the neighbour the grid leans to: three taps then hold it
            x.append(taken(-(sps//2) if h[2] > h[0] else sps//2))
        x = np.stack(x)
        h = x[:, 3:L + 1] @ self.fit.T # (instants, 4): the taps a symbol before, on and after, and the level
        # The two symbols each branch settles: the last of the pair before and the first of this one, at every instant
        taps, level = h[:, :3], h[:, 3, None]
        pred = (self.branch @ taps.T + level.T).transpose(1, 2, 0).reshape(9, -1) # (9, 2*instants)
        first = (self.first @ taps.T + level.T).transpose(1, 2, 0).reshape(9, -1)
        rest = x[:, 2 + L - 1:2 + L - 1 + 2*K].reshape(len(x), K, 2).transpose(1, 0, 2).reshape(K, -1)
        # Squared distances, less what every branch has alike (the samples' own energy)
        cost = (pred*pred).sum(axis=1) - 2*rest @ pred.T
        cost[0] = (first*first).sum(axis=1) - 2*first @ rest[0]
        # The last symbol, with the one past the frame off or (a frame sent right after) on
        miss = x[:, -1] - _PAIR @ h[:, :2].T - h[:, 3] - np.array([0.0, 1.0])[:, None, None]*h[:, 2]
        end = (miss*miss - x[:, -1]**2).sum(axis=2).min(axis=0)
        states = _accel.native.pair_path(cost, end) if _accel.native is not None else _pair_path(cost, end)
        # Silence comes out as it was received: zeros would be a frame of zero bits, which a parity of zero passes
        received = x[0, 2 + L:2 + L + 2*K].reshape(K, 2)
        return np.where((states == 2)[:, None], received, _PAIR[states]).reshape(-1)

    def step(self, samples, st, meta):
        sps, L = st.sps, len(self.word)
        guard = L # Samples either side a find is the best of
        ahead = max(guard, 4*sps) if self.pairs else guard # (a find's first two pairs are looked at)
        around = 0 if self.above is None else settings.preamble.AROUND*sps
        if around: # The whole stretch of every candidate a find is compared with is in
            ahead = max(ahead, guard + around - (L - 1)*sps)
        st.buf = np.concatenate((st.buf, np.real(np.asarray(samples)).astype(np.float64)))
        end = st.base + len(st.buf)
        if around:
            self._quiet(st, meta.flush)
        # Candidates whose neighbourhood is all in: the finds before `limit` are final
        limit = end if meta.flush else max(end - (L - 1)*sps - ahead, st.done)
        finds = []
        if limit > st.done:
            lo = max(st.done - guard, st.base)
            at, coef, corr = self._match(st.buf[lo - st.base:], sps)
            good = coef >= self.gate
            at, corr = at[good] + lo, corr[good]
            if around:
                at, corr = at[at <= limit + guard], corr[at <= limit + guard] # (further ones decide nothing here)
                stands = self._stands(st, at)
                at, corr = at[stands], corr[stands]
            peaks = np.flatnonzero(self._peaks(at, corr, guard))
            for j in peaks[(at[peaks] >= st.done) & (at[peaks] < limit)]:
                f, c = int(at[j]), float(corr[j])
                before, after = np.searchsorted(at, f - guard), np.searchsorted(at, f + guard, "right")
                # The middle of the samples that match as well: a flat pulse ties over all of its width
                near = at[before:after][corr[before:after] >= settings.preamble.PLATEAU*c]
                f = int(near[np.abs(near - f) < sps].mean() + 0.5)
                over = f >= st.until or c > settings.preamble.CAPTURE*st.level
                if self.pairs and not over:
                    over = self._after(st, st.last, f)
                if over:
                    finds.append(f)
                    # (short of the whole frame, for one sent right after, found a little early, not to be in this one)
                    st.until = f + max(self.hold - (1 if self.pairs else 2), 0)*sps
                    st.level, st.last = c, f
            st.done = limit
        stop_at = limit if meta.flush else limit - sps//2
        if self.pairs:
            # A frame goes on once it can be decided: all of it in, or the next one found
            st.held += finds
            ready = len(st.held) if meta.flush else sum(1 for i, f in enumerate(st.held)
                                                       if i + 1 < len(st.held) or limit >= f + (self.hold + 1)*sps)
            finds, st.held = st.held[:ready], st.held[ready:]
        out, count = [], 0
        for f, stop in [(f, f - sps//2) for f in finds] + [(None, stop_at)]:
            ahead_of = f if f is not None or not st.held else st.held[0] # The next find, passed on now or held back
            if self.pairs and ahead_of is not None and st.k:
                # A symbol under half of one before the next find is the new frame's. With pairs one of this frame's
                # `hold` stays, or a find right after it (in noise, say) would take its last
                stop = max(ahead_of - 1, min(st.start + (self.hold - 1)*sps + 1, ahead_of + sps//2))
            at = np.arange(st.next, min(stop, end), sps)
            if st.k: # (nothing before the first find)
                y = st.buf[at - st.base]
                if st.frame is not None and len(at):
                    n = min(self.hold, len(at))
                    decided = self._pairs(st, st.frame, n)
                    if decided is not None:
                        L = len(self.word)
                        y[L:L + len(decided)] = decided
                    st.frame = None
                out.append(y)
                count += len(at)
            st.next += len(at)*sps
            if f is not None:
                st.next = f
                publish(meta, self, {"frame": st.k}, at=f, out=count)
                anchor(meta, self, f, count)
                st.k += 1
                st.frame, st.start = f if self.pairs else None, f
        meta.stream.est[self.name] = {"frames": st.k}
        keep = min(st.next, st.done - guard)
        if self.pairs: # The symbols before a frame still to be decided
            keep = min([keep] + [f - 3*sps for f in st.held]) # (two, and half of one to either side)
        if around: # The stretch not yet in, and the levels a find to come looks back on
            keep = min(keep, st.origin + (st.floor0 + len(st.floors))*around)
            old = max((st.done - guard - st.origin)//around - settings.preamble.BEHIND - st.floor0, 0)
            st.floors, st.floor0 = st.floors[old:], st.floor0 + old
        keep = max(keep, st.base)
        st.buf, st.base = st.buf[keep - st.base:], keep
        meta.op.Fs, meta.op.sps = meta.Fs/sps, 1
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)
