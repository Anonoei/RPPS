"""Equalizers: `symbols + rp.sync.equalize.BlockLS(qpsk)` solves the taps per window; with known probe symbols in a
frame layout, `ProbeDFE` and `ProbeDemap` estimate the channel from the probes and equalize or detect the data between them

| Use | Operator | Channel |
|---|---|---|
| continuous symbols, no known ones (or `blind=True`) | `BlockLS` | static or slow against a window |
| a layout's known symbols as training, optionally decision feedback | `BlockLS(layout=, feedback=)` | static or slow against a window |
| real levels read from complex symbols (vestigial sideband), frames found by their known symbols | `FrameLS` | static or slow against a block |
| probes between short data blocks: a decision-feedback equalizer computed from the channel | `ProbeDFE` (symbols -> soft symbols) | fading, if it changes little from probe to probe |
| the same probes: maximum-likelihood sequence detection (or the DFE) to LLRs | `ProbeDemap` (symbols <-> channel bits) | fading; short channels and small constellations for MLSE |

All read one description of the known symbols (`rpps.symbol.layout`). The taps, channel and decisions carry across blocks,
so any block length gives the same stream. The per-symbol adaptive equalizers (second class) are `rp.sync.loops.LMS` and
`rp.sync.loops.CMA`.

## Channel from probes

`ProbeDFE` and `ProbeDemap` model the received symbol as r[n - pre] = sum_d g[d] a[n - d] + noise: `channel` taps, `pre`
of them ahead of the symbol timing's. Each run of at least 2*channel - 1 known symbols is a **probe**: g is solved there by
least squares from the samples that only known symbols reach, and its residual gives the noise. Between two probes g is
interpolated linearly, from their middles (held before the first and after the last); `smooth=k` first replaces each
estimate by a straight line fitted through the k probes each side of it (less noise, if the channel moves slowly). A
segment (the data up to a probe) is done once that probe (and the k after it) is in, using samples up to the probe's end
only: the latency is a data block and a probe, k more with `smooth`.

What this cannot follow: a channel that changes a lot between probes (the interpolation error grows with the square of
the probe spacing times the Doppler spread, and does not fall with the signal to noise ratio: an error floor), a channel
longer than `channel` taps or than half a probe, and a frequency offset that turns far between probes (take it off
first).

Frames: the layout's frames start at the start of the stream and where a profile applies a change (`frame`). Not
repeating (`repeat=False`), a frame ends after its symbols (a burst): it is finished at once, and what follows it, up to
the next frame start, passes (`ProbeDFE`) or is dropped (`ProbeDemap`). repeat=True, frames follow one another and
probes serve the data on both sides of a frame boundary; a frame start applied where a frame was due changes nothing.
alone=True (instead of repeat): frames follow one another, each equalized from its own probes alone (the bursts of a
TDMA slot, concatenated: each has its own channel and carrier phase).
"""
from types import SimpleNamespace

import numpy as np

from .. import events
from . import settings
from ..base import Pipe, Stage, dtype
from ..base.control import anchor
from ..base.data import Mod
from ..base.rpps import FRAME, align
from ..base.types import Category, Rep
from ..signal.filters.convolve import convolve, correlate

# ---- frames: which symbols are known

def _turner(scramble):
    """What data symbols are turned by, as a function of frame positions: None, an array repeated over the frame, a
    `rp.symbol.PhaseScramble` (its turns, from the frame start), or such a function"""
    if scramble is None or callable(scramble):
        return scramble
    if hasattr(scramble, "R"): # PhaseScramble
        ps = scramble
        def turn(i):
            j = i % ps.length if ps.length else i
            r = ps.R(int(j.max()) + 1)[j] if len(j) else np.zeros(0, np.int64)
            return np.exp(1j*np.deg2rad(ps.step)*r)
        return turn
    seq = np.asarray(scramble, np.complex128)
    if seq.ndim != 1 or not len(seq):
        raise ValueError("equalize: scramble is the phasors of a frame's positions (an array, repeated), or a PhaseScramble")
    return lambda i: seq[i % len(seq)]

class _Frames:
    """A layout's frames walked symbol by symbol. The place (frame k, position i) is kept in a state object"""
    def __init__(self, layout, data, repeat, scramble):
        from ..symbol.layout import load_layout
        self.layout = load_layout(layout)
        self.data = self.layout.data if data is None else int(data)
        self.repeat = bool(repeat)
        self.turn = _turner(self.layout.scramble if scramble is None else scramble)

    def take(self, st, n):
        """The next stretch of at most n symbols, within one frame: (count, known, values, turns, the frame is over).
        count 0: past a frame that does not repeat (or no frame length yet). st: k the frame, i the symbols of it so far,
        n those of the frames before it that it follows on from (what turns are counted over)"""
        if self.data is None:
            return 0, None, None, None, False
        f = self.layout.frame(st.k, self.data)
        n = min(n, f.total - st.i)
        if n <= 0:
            return 0, None, None, None, False
        a, b = st.i, st.i + n
        turns = (np.ones(n, np.complex128) if self.turn is None
                 else np.asarray(self.turn(st.n + np.arange(a, b)), np.complex128))
        st.i = b
        over = b == f.total
        if over and self.repeat:
            st.i, st.k, st.n, over = 0, st.k + 1, st.n + f.total, False
        return n, f.known[a:b], f.values[a:b], turns, over

# ---- block least squares

class BlockLS(Stage):
    """Equalize symbols by least squares over each window, decision directed, with the taps carried from window to window

        symbols = timed + carrier + rp.sync.equalize.BlockLS(rp.symbol.load("QPSK"), taps=7)
        symbols = timed + rp.sync.equalize.BlockLS(c, taps=9, feedback=4, layout="my/probes", repeat=True)

    First class (rpps.sync): block estimation, where `loops.LMS` and `loops.CMA` adapt per symbol. Windows sit at
    absolute stream positions, `window` seconds (at least `min_symbols`). On each, the taps w (symbol spaced, centred:
    output n uses inputs n - taps//2 .. n + taps//2) solve min |X w - d|^2, d the constellation points nearest to X w,
    `iters` times; the window's solution is blended with the last (`blend` of the old: the tracking across windows), and
    that is the filter for the window. It starts as a pass-through and normalizes the power to the constellation's.
    A window that is noise only would pull the taps anywhere: `gate` is the least fraction of decisions within half the
    minimum distance for a window to update the taps. Latency: a window and taps//2 symbols (est: `latency`).

    **Known symbols** (`layout`, rpps.symbol.layout; `data` symbols a frame, `repeat` as the module says; a control
    `frame` starts one): they are the targets where they are, decisions elsewhere, and a window with enough of them
    (as many as there are taps) is first solved on them alone, so it needs no open eye; when the decisions that solution
    makes fail the gate, it is the window's. scramble: what the data symbols are turned by (an array over a frame's
    positions, or a `rp.symbol.PhaseScramble`), for the decisions.

    **Decision feedback** (`feedback` taps): output n also takes w_b . (d[n-1], .., d[n-feedback]), the known symbols or
    decisions before it, so echoes behind the main path cancel without the noise a linear filter adds; one wrong decision
    feeds the next ones (errors come in bursts). The feedback and forward taps are solved together.

    `blind=True` (without `layout` or `feedback`): a window whose decisions fail the gate (an eye the channel has closed,
    before any decision is right) is solved without decisions, by block least squares constant modulus (LS-CMA, Agee):
    `blind_iters` times, the targets are the outputs y pushed onto the constellation's modulus (R y/|y|,
    R^2 = E|a|^4/E|a|^2), and w solves min |X w - R y/|y||^2 with the same normal equations. The modulus does not see the
    phase: the taps are turned by the constellation's M-th power phase (M its rotational symmetry: 2 BPSK, 4 QPSK/QAM,
    8 8PSK) and, of the M rotations left, the one nearest the taps before, so windows blend alike. The window is then
    refined decision directed (when its decisions pass the gate within dmin/4, not dmin/2: a dense constellation's own
    spread lands within dmin/2 of a point pi/4 of the time, eye open or not); the M-fold ambiguity is left to what
    follows (a frame word, differential coding).
    est: `mode`, "decided", "blind" or "trained" (the last window's).

    **Fractionally spaced** (`sps` input samples per symbol, 2 for T/2 taps): the input is the symbols' samples `sps` to the
    symbol, output n takes `taps` of each of the `sps` phases around it (taps * sps in all, one filter over the oversampled
    signal), and one symbol comes out per `sps` samples. The same windows, decisions, known symbols and feedback; a timing
    off by a fraction of a symbol is the filter's to take out (a symbol-spaced one cannot: its aliased band has no
    phase to choose).
    """
    STREAM_FLAGS = ("_start",)
    def __init__(self, constellation, taps=7, window=1e-3, min_symbols=1024, iters=3, blend=0.5, gate=0.5, name="equalizer",
                 blind=False, blind_iters=8, layout=None, feedback=0, data=None, repeat=False, scramble=None, sps=1):
        if taps < 1 or taps % 2 == 0:
            raise ValueError("taps is an odd number")
        if sps < 1:
            raise ValueError("sps is the input samples a symbol: 1 or more")
        if feedback < 0:
            raise ValueError("feedback is a number of taps")
        if blind and (layout is not None or feedback):
            raise ValueError("BlockLS: blind is for signals with no known symbols, without feedback taps")
        self.points = np.asarray(constellation.points, dtype=np.complex128)
        self.dmin = float(constellation.min_distance)
        self.taps, self.window, self.min_symbols, self.sps = int(taps), window, min_symbols, int(sps)
        self.iters, self.blend, self.gate, self.name = int(iters), float(blend), float(gate), name
        self.blind, self.blind_iters = bool(blind), int(blind_iters)
        self.feedback = int(feedback)
        self.frames = None if layout is None else _Frames(layout, data, repeat, scramble)
        self.turn = _turner(scramble)
        self._aided = layout is not None or self.feedback > 0 or scramble is not None
        self.CONTROLS = {} if layout is None else {"frame": "live", "data": "live"}
        self._start = False
        a2 = np.mean(np.abs(self.points)**2)
        self.modulus = float(np.sqrt(np.mean(np.abs(self.points)**4)/a2))
        self.order, self.moment = phase_moment(self.points)

    def __str__(self):
        return f"BlockLS({self.taps}{f'x{self.sps}' if self.sps > 1 else ''}{f'+{self.feedback}' if self.feedback else ''})"

    def control(self, frame=None, data=None):
        if data is not None:
            self.frames.data = int(data)
        self._start = True

    def pos_rate(self, decode):
        return 1.0/self.sps

    def new_state(self, meta):
        h, C = self.taps//2, self.sps
        w = np.zeros(self.taps*C + self.feedback, np.complex128)
        w[h] = 1.0
        st = SimpleNamespace(buf=np.zeros((h, C) if C > 1 else h, np.complex128), base=meta.pos//C - h, k=None, W=None, w=w,
                             scaled=False, good=0.0, windows=0, mode=None, raw=np.zeros(0, np.complex128))
        if self._aided:
            st.known, st.value, st.turn = np.zeros(h, bool), np.zeros(h, np.complex128), np.ones(h, np.complex128)
            st.frame = SimpleNamespace(i=0, k=0, n=0)
            st.past = np.zeros(self.feedback, np.complex128) # The symbols before the window, newest first
            self._start = False
        return st

    def _decide(self, y):
        return self.points[np.argmin(np.abs(y[:, None] - self.points[None, :]), axis=1)]

    @staticmethod
    def _solve(X, R, XH, d):
        try:
            return np.linalg.solve(R, XH @ d)
        except np.linalg.LinAlgError: # (a window of zeros)
            return np.linalg.lstsq(X, d, rcond=None)[0]

    def _decided(self, X, XH, R, w, radius):
        """Decision directed least squares, `iters` times from w: (the taps, the fraction of decisions within `radius`),
        the taps None when that fails the gate"""
        good = 0.0
        for _ in range(self.iters):
            y = X @ w
            d = self._decide(y)
            good = float(np.mean(np.abs(y - d) < radius))
            if good < self.gate:
                return None, good
            w = self._solve(X, R, XH, d)
        return w, good

    def _cma(self, X, XH, R, w):
        """Least squares constant modulus from w, `blind_iters` times, turned to the constellation's phase (where the
        symbols' moment stands clear of its own noise) and to the rotation (of its symmetry) nearest w"""
        w0 = w
        for _ in range(self.blind_iters):
            y = X @ w
            w = self._solve(X, R, XH, self.modulus*y/np.maximum(np.abs(y), 1e-30))
        y = X @ w
        if self.moment != 0: # the M-th power phase: E[y^M] = E[a^M] e^{jM phi}
            z = y**self.order
            line = np.mean(z)
            # (a moment lost in the noise of the estimate gives an angle at random: 32APSK's is 6e-4 of its power)
            if abs(line) > settings.equalize.PHASE_LINE*np.std(z)/np.sqrt(len(z)):
                w = w*np.exp(-1j*np.angle(line/self.moment)/self.order)
        return self._align(w, w0)

    def _align(self, w, ref):
        """w turned by the one of its symmetry's rotations that brings it nearest `ref`"""
        if self.order < 1:
            return w
        turns = np.exp(2j*np.pi*np.arange(self.order)/self.order)
        return w*turns[np.argmax(np.real(turns*np.vdot(ref, w)))]

    # ---- with known symbols or decision feedback

    def _run(self, X, known, value, turn, past, w):
        """The filter w run over a window, symbol by symbol where it feeds back: (outputs, symbols: the known ones or the
        decisions, the fraction of decisions within dmin/2)"""
        nt = len(w) - self.feedback
        ff = X @ w[:nt]
        n, fb = len(ff), self.feedback
        if not fb:
            near = turn*self._decide(ff*np.conj(turn))
            d = np.where(known, value, near)
            y = ff
        else:
            y, d = np.empty(n, np.complex128), np.empty(n, np.complex128)
            wb, hist = w[nt:], past.copy()
            for i in range(n):
                v = ff[i] + wb @ hist
                y[i] = v
                if known[i]:
                    d[i] = value[i]
                else:
                    p = turn[i]*self.points
                    d[i] = p[np.argmin(np.abs(p - v))]
                hist[1:] = hist[:-1]
                hist[0] = d[i]
        unknown = ~known
        good = float(np.mean(np.abs(y - d)[unknown] < self.dmin/2)) if unknown.any() else 1.0
        return y, d, good

    def _regressors(self, X, d, past):
        """[X | the `feedback` symbols before each]"""
        if not self.feedback:
            return X
        full = np.concatenate((past[::-1], d))
        D = np.lib.stride_tricks.sliding_window_view(full[:-1], self.feedback)[:, ::-1]
        return np.concatenate((X, D), axis=1)

    def _aided_window(self, X, known, value, turn, st):
        """The window's taps from its known symbols, then decisions: (taps or None to keep the last, good, mode)"""
        fb, need = self.feedback, len(st.w)
        trained, w = None, st.w
        usable = known.copy()
        if fb: # A training row's feedback symbols must be known too
            before = np.concatenate((np.zeros(fb, bool), known))
            usable &= np.lib.stride_tricks.sliding_window_view(before[:-1], fb).all(axis=1)
        if int(usable.sum()) >= need:
            A = self._regressors(X, value, st.past)[usable]
            w = trained = np.linalg.lstsq(A, value[usable], rcond=None)[0]
        good = 0.0
        for it in range(self.iters):
            _, d, good = self._run(X, known, value, turn, st.past, w)
            if good < self.gate:
                return (trained, good, "trained") if trained is not None else (None, good, "decided")
            A = self._regressors(X, d, st.past)
            w = np.linalg.lstsq(A, d, rcond=None)[0]
        return w, good, "decided"

    def _extend(self, st, n):
        """What is known of the next n input symbols"""
        known, value, turn = np.zeros(n, bool), np.zeros(n, np.complex128), np.ones(n, np.complex128)
        i = 0
        while self.frames is not None and i < n:
            m, k, v, t, _ = self.frames.take(st.frame, n - i)
            if not m:
                break
            known[i:i + m], value[i:i + m], turn[i:i + m] = k, v, t
            i += m
        if self.frames is None and self.turn is not None and n: # Turns alone: from the stream's start
            turn = np.asarray(self.turn(st.frame.i + np.arange(n)), np.complex128)
            st.frame = SimpleNamespace(i=st.frame.i + n, k=0, n=0)
        st.known = np.concatenate((st.known, known))
        st.value = np.concatenate((st.value, value))
        st.turn = np.concatenate((st.turn, turn))

    def _matrix(self, buf):
        """The regressors of every output of a stretch of the buffer: (outputs, taps*sps), a symbol's taps of each phase
        the newest first"""
        view = np.lib.stride_tricks.sliding_window_view(buf, self.taps, axis=0)
        return view[..., ::-1].reshape(len(view), -1)

    def step(self, x, st, meta):
        h, C = self.taps//2, self.sps
        if C > 1: # (the samples in whole symbols: the rest waits for the next block)
            raw = np.concatenate((st.raw, np.asarray(x, np.complex128)))
            m = len(raw)//C*C
            st.raw, x = raw[m:], raw[:m].reshape(-1, C)
            meta.op.Fs, meta.op.sps = meta.Fs/C, meta.sps/C
        if st.W is None:
            st.W = max(int(round(self.window*meta.Fs/C)), int(self.min_symbols))
            st.k = meta.pos//C//st.W
        if self._aided:
            if self._start:
                self._start = False
                if not (self.frames is not None and self.frames.repeat and st.frame.i == 0): # (else due here anyway)
                    st.frame = SimpleNamespace(i=0, k=st.frame.k + (st.frame.i > 0), n=0)
            st.frame = SimpleNamespace(**vars(st.frame))
            self._extend(st, len(x))
        st.buf = np.concatenate((st.buf, np.asarray(x, dtype=np.complex128)))
        end = st.base + len(st.buf) # input positions held: [base, end)
        real = end
        W, out = st.W, []
        while True:
            a, b = st.k*W, (st.k + 1)*W
            need = b + h
            if need > end:
                if not meta.flush or a >= end - h:
                    break
                pad = need - end
                st.buf = np.concatenate((st.buf, np.zeros((pad, C) if C > 1 else pad)))
                if self._aided:
                    st.known = np.concatenate((st.known, np.zeros(pad, bool)))
                    st.value = np.concatenate((st.value, np.zeros(pad, np.complex128)))
                    st.turn = np.concatenate((st.turn, np.ones(pad, np.complex128)))
                end = need
            a0 = max(a, st.base + h)
            X = self._matrix(st.buf[a0 - h - st.base:b + h - st.base])
            if not st.scaled: # Unit power, as the constellation
                if C > 1: # (the pass-through starts at the phase with the most power: the nearest to the symbol instants)
                    pw = [np.mean(np.abs(X[:, c*self.taps + h])**2) for c in range(C)]
                    st.w[:] = 0.0
                    st.w[int(np.argmax(pw))*self.taps + h] = 1.0
                st.w = st.w/np.sqrt(max(np.mean(np.abs(X[:, int(np.argmax(st.w[:self.taps*C]))])**2), 1e-30))
                st.scaled = True
            keep = max(0, min(b, real) - a0) # (past the stream's end on a flush: padding)
            if self._aided:
                s = slice(a0 - st.base, b - st.base)
                known, value, turn = st.known[s], st.value[s], st.turn[s]
                m = keep # the padding takes no part
                w, good, st.mode = self._aided_window(X[:m], known[:m], value[:m], turn[:m], st) if m else (None, 0.0, st.mode)
            else:
                XH = X.conj().T
                R = XH @ X # The normal equations' matrix: the same for every iteration of the window, only the targets change
                if C > 1: # Loaded: a signal with little excess bandwidth leaves most of the band past the symbol rate empty, and
                    R = R + settings.equalize.LOADING*np.trace(R).real/len(R)*np.eye(len(R)) # taps there would fit noise
                # (blind: decisions only once the eye is open, within dmin/4: within dmin/2 a dense constellation's own
                # spread passes, pi/4 of every square cell)
                radius = self.dmin/4 if self.blind else self.dmin/2
                w, good = self._decided(X, XH, R, st.w, radius)
                st.mode = "decided"
                if w is None and self.blind and np.any(X[:, h]):
                    w = self._cma(X, XH, R, st.w)
                    st.mode = "blind"
                    refined, good = self._decided(X, XH, R, w, radius)
                    if refined is not None:
                        w = self._align(refined, st.w)
                    else:
                        good = float(np.mean(np.abs(X @ w - self._decide(X @ w)) < radius))
            if w is not None:
                # (a first window solved on known symbols starts from them, not from the pass-through)
                blend = 0.0 if self._aided and not st.windows else self.blend
                st.w = blend*st.w + (1 - blend)*w
                st.windows += 1
            st.good = good
            if self._aided:
                y, d, _ = self._run(X[:keep], known[:keep], value[:keep], turn[:keep], st.past, st.w)
                if self.feedback:
                    st.past = np.concatenate((d[::-1], st.past))[:self.feedback]
                out.append(y)
            else:
                out.append((X @ st.w)[:keep])
            st.k += 1
            if meta.flush and b + h >= end:
                break
        kept = min(max(st.k*W - h, st.base), end)
        cut = kept - st.base
        st.buf, st.base = st.buf[cut:], kept
        if self._aided:
            st.known, st.value, st.turn = st.known[cut:], st.value[cut:], st.turn[cut:]
        meta.stream.est[self.name] = dict(taps=st.w.copy(), good=st.good, windows=st.windows, mode=st.mode,
                                          latency=(W + h)*C/meta.Fs)
        return np.concatenate(out).astype(np.complex64) if out else np.zeros(0, np.complex64)

# ---- channel from known probes

class _Probes:
    """What `ProbeDFE` and `ProbeDemap` share: the frames walked, the probes found and the channel solved on each, and the
    segments between them handed to `_segment` once they can be (the module says when). State in a namespace, whose
    arrays are replaced, never written in place, but for `dec` (copied on each call)"""
    STREAM_FLAGS = ("_start",)
    SCOPE = FRAME
    PAST = 8 # probes before a segment's whose residuals still count toward the noise
    CONTROLS = {"frame": "live", "data": "live", "number": "live"}

    def _setup(self, layout, constellation, channel, pre, data, repeat, smooth, noise, ridge, scramble, name, alone=False):
        if channel < 1 or not 0 <= pre < channel:
            raise ValueError("equalize: `channel` taps (1 or more), `pre` of them (0 .. channel - 1) before the symbol's own")
        self.constellation = constellation
        bps = constellation.bits_per_symbol
        values = (np.arange(1 << bps)[:, None] >> np.arange(bps - 1, -1, -1)) & 1
        self.bits = values.astype(np.uint8)                                      # (M, bps): the bits of each symbol value
        self.alphabet = np.asarray(constellation.modulate(values.reshape(-1)), np.complex128) # and its point
        self.power = float(np.mean(np.abs(self.alphabet)**2))
        self.L, self.pre = int(channel), int(pre)
        self.smooth, self.noise, self.ridge, self.name = int(smooth), noise, float(ridge), name
        self.alone = bool(alone)
        if self.alone and (repeat or self.smooth):
            raise ValueError("equalize: frames `alone` (each from its own probes) neither `repeat` nor `smooth`")
        self.frames = _Frames(layout, data, repeat, scramble)
        self.need = 2*self.L - 1 # known symbols a probe holds, at least
        self.number = None
        self._start = True
        self._check()

    def _check(self):
        """A layout with no probe long enough would never give a channel"""
        f = self.frames
        if f.data is None:
            return
        known = np.concatenate([f.layout.frame(k, f.data).known for k in range(f.layout.cycle)]*(2 if f.repeat else 1))
        edges = np.flatnonzero(np.diff(np.concatenate(([0], known.view(np.int8), [0]))))
        longest = int((edges[1::2] - edges[::2]).max(initial=0))
        if longest < self.need:
            raise ValueError(f"equalize: a channel of {self.L} taps needs probes of {self.need} known symbols; layout "
                             f"{f.layout.name}'s longest run is {longest}")

    def control(self, frame=None, data=None, number=None):
        changed = data is not None and int(data) != self.frames.data
        if changed:
            self.frames.data = int(data)
            self._check()
        if number is not None:
            self.number = int(number)
        self._changed = changed or getattr(self, "_changed", False)
        self._start = True

    # state

    def _fresh(self, k):
        z = np.zeros(0, np.complex128)
        return SimpleNamespace(r=z, known=np.zeros(0, bool), value=z, turn=z, dec=z, base=0, done=0, scan=0,
                               probes=[], first=0, next=0, i=0, k=k, n=0, closed=False)

    def _start_frame(self, st):
        """At a frame start: (the state to go on with, the outputs finishing what came before)"""
        if not self._start:
            return st, []
        self._start = False
        changed, self._changed = getattr(self, "_changed", False), False
        number, self.number = self.number, None
        if st is None:
            return self._fresh(number or 0), []
        if self.frames.repeat and st.i == 0 and not st.closed and not changed and (number is None or number == st.k):
            return st, [] # A frame start where one was due
        out = [] if st.closed else self._advance(st, True)
        k = st.k + 1 if st.i or st.closed else st.k
        return self._fresh(k if number is None else number), out

    def _held(self, st):
        """(symbols, data symbols) in and not out yet"""
        a = st.done - st.base
        return len(st.r) - a, int(np.count_nonzero(~st.known[a:]))

    def _feed(self, st, x, flush):
        """New symbols in: the outputs they complete, in order"""
        out, j = [], 0
        while j < len(x):
            n, known, value, turn, over = (0, None, None, None, False) if st.closed else self.frames.take(st, len(x) - j)
            if not n:
                out.append(self._outside(st, x[j:]))
                break
            st.r = np.concatenate((st.r, x[j:j + n]))
            st.known = np.concatenate((st.known, known))
            st.value = np.concatenate((st.value, value))
            st.turn = np.concatenate((st.turn, turn))
            st.dec = np.concatenate((st.dec, value))
            j += n
            if over: # The frame is whole: finished now
                out += self._advance(st, True)
                st.closed = True
                if self.alone: # The next one follows, on its own
                    st.__dict__.update(vars(self._fresh(st.k + 1)))
        if not st.closed:
            out += self._advance(st, flush)
        return out

    # probes and segments (positions count symbols from the frame start the state began at; arrays begin at `base`)

    def _estimate(self, st, s, e):
        """The channel on the probe [s, e): least squares over the samples only known symbols reach"""
        L, b = self.L, st.base
        n = np.arange(s + L - 1, e)
        A = st.value[n[:, None] - np.arange(L) - b]
        q = st.r[n - self.pre - b]
        if self.ridge:
            A2 = np.concatenate((A, np.sqrt(self.ridge)*np.eye(L)))
            g, _, rank, _ = np.linalg.lstsq(A2, np.concatenate((q, np.zeros(L))), rcond=None)
        else:
            g, _, rank, _ = np.linalg.lstsq(A, q, rcond=None)
        res = float(np.sum(np.abs(q - A @ g)**2))
        return SimpleNamespace(s=s, e=e, c=float(np.mean(n)), g=g, res=res, dof=len(n) - int(rank),
                               power=float(np.mean(np.abs(q)**2)), fit=None)

    def _fit(self, st, j):
        """Probe j's channel, smoothed over its neighbours once and kept"""
        probes = st.probes
        p = probes[j - st.first]
        if p.fit is None:
            if not self.smooth:
                p.fit = p.g
            else:
                lo = max(j - self.smooth, st.first)
                near = probes[lo - st.first:j + self.smooth + 1 - st.first]
                t = np.array([q.c - p.c for q in near])
                G = np.array([q.g for q in near])
                w = np.array([self.smooth + 1.0 - abs(lo + i - j) for i in range(len(near))])
                if len(near) < 2:
                    p.fit = p.g
                else: # A weighted straight line through them, at this probe's middle
                    A = np.stack((np.ones(len(t)), t), axis=1)
                    Aw = A*w[:, None]
                    p.fit = np.linalg.solve(A.T @ Aw, Aw.T @ G)[0]
        return p.fit

    def _noise(self, st, j):
        """The noise variance E|n|^2 for the segment that ends at probe j: the probes' residuals around it"""
        near = st.probes[max(j - self.PAST - st.first, 0):j + self.smooth + 1 - st.first]
        floor = 1e-5*max((p.power for p in near), default=1.0) + 1e-30
        if self.noise is not None:
            return max(float(self.noise), floor)
        dof = sum(p.dof for p in near)
        return max(sum(p.res for p in near)/dof if dof else 1e-3*max(floor*1e5, 1e-30), floor)

    def _advance(self, st, final):
        """Find the probes now whole, and process the segments that can be: their outputs"""
        b, end = st.base, st.base + len(st.r)
        while st.scan < end: # Runs of known symbols, whole once a data symbol follows (or nothing will)
            ahead = np.flatnonzero(st.known[st.scan - b:])
            if not len(ahead):
                st.scan = end
                break
            s = st.scan + int(ahead[0])
            after = np.flatnonzero(~st.known[s - b:])
            if not len(after) and not final:
                st.scan = s
                break
            e = s + int(after[0]) if len(after) else end
            if e - s >= self.need:
                st.probes = st.probes + [self._estimate(st, s, e)]
            st.scan = e
        out = []
        count = st.first + len(st.probes)
        while st.next < count and (final or st.next + self.smooth < count):
            j = st.next
            B = st.probes[j - st.first]
            A = st.probes[j - 1 - st.first] if j > st.first else None
            gB = self._fit(st, j)
            gA = A.fit if A is not None else None
            N0 = self._noise(st, j)
            out.append(self._segment(st, st.done, B.e, (A.c, gA) if A is not None else None, (B.c, gB), B.s, N0))
            st.done, st.next = B.e, j + 1
        if final and st.done < end:
            if st.probes:
                last = st.probes[-1]
                gA = (last.c, self._fit(st, count - 1))
                out.append(self._segment(st, st.done, end, gA, None, None, self._noise(st, count - 1)))
            else: # No probe at all: nothing to equalize with
                out.append(self._unequalized(st, st.done, end))
            st.done = end
        drop = st.next - self.PAST - self.smooth - 2 - st.first
        if drop > 0:
            st.probes, st.first = st.probes[drop:], st.first + drop
        cut = min(st.done - 2*self.L, st.scan) - st.base # (what a later segment still looks back at)
        if cut > 0:
            st.r, st.known, st.value = st.r[cut:], st.known[cut:], st.value[cut:]
            st.turn, st.dec, st.base = st.turn[cut:], st.dec[cut:], st.base + cut
        return out

    def _channel(self, n, A, B):
        """(len(n), L): the channel at symbols n, between the probes' (middle, channel) A and B, held outside them"""
        if A is None or B is None:
            g = (B if A is None else A)[1]
            return np.broadcast_to(g, (len(n), self.L))
        w = np.clip((n - A[0])/(B[0] - A[0]), 0.0, 1.0)
        return A[1] + w[:, None]*(B[1] - A[1])

    def _dfe(self, st, lo, hi, A, B, N0):
        """The data symbols of [lo, hi) through the decision-feedback equalizer the channel gives each: (their positions,
        unbiased soft outputs, error variances). The MMSE forward filter spans `forward` samples from the symbol's first,
        the symbols before it (decided or known) and the known ones after it taken out exactly"""
        L, F, b, pre = self.L, self.forward, st.base, self.pre
        n = lo + np.flatnonzero(~st.known[lo - b:hi - b])
        T = len(n)
        if not T:
            return n, np.zeros(0, np.complex128), np.zeros(0)
        C = L - 1 + F                                    # symbols n - L + 1 .. n + F - 1
        H = np.zeros((T, F, C), np.complex128)
        Q = np.zeros((T, F), np.complex128)
        for k in range(F):
            at = n + k - pre                             # the sample of row k
            have = (at >= 0) & (at < hi)
            g = self._channel(n + k, A, B)*have[:, None]
            Q[have, k] = st.r[at[have] - b]
            for d in range(L):
                H[:, k, k - d + L - 1] = g[:, d]
        sym = n[:, None] + np.arange(-(L - 1), F)
        inside = (sym >= 0) & (sym < hi)
        idx = np.where(inside, sym - b, 0)
        known = inside & st.known[idx]
        out_of = known.copy()                            # what is subtracted: the past, and known symbols ahead
        out_of[:, :L - 1] = inside[:, :L - 1]
        out_of[:, L - 1] = False
        free = H*~out_of[:, None, :]
        R = self.power*(free @ free.conj().transpose(0, 2, 1)) + N0*np.eye(F)
        h0 = H[:, :, L - 1]
        v = np.linalg.solve(R, h0[:, :, None])[:, :, 0]
        den = np.real(np.sum(h0.conj()*v, axis=1))
        P = np.einsum("tf,tfc->tc", v.conj(), H)
        z = np.sum(v.conj()*Q, axis=1)
        ahead = out_of[:, L:]
        z = z - np.sum(P[:, L:]*np.where(ahead, st.value[idx[:, L:]], 0), axis=1)
        y = np.zeros(T, np.complex128)
        dec = st.dec
        past = P[:, :L - 1]
        for t in range(T):
            m = int(n[t])
            first = max(m - L + 1, 0)
            v_t = z[t]
            if first < m:
                v_t = v_t - past[t, first - m + L - 1:] @ dec[first - b:m - b]
            if den[t] > 1e-12:
                y[t] = v_t/den[t]
            points = st.turn[m - b]*self.alphabet
            dec[m - b] = points[np.argmin(np.abs(points - y[t]))]
        beta = np.clip(self.power*den, 1e-9, 1 - 1e-9)
        return n, y, self.power*(1 - beta)/beta

    def _report(self, st, meta, N0, channel, symbols):
        """The segment's estimates; latency: a segment (`symbols`), and `smooth` more of them, in seconds"""
        meta.stream.est.setdefault(self.name, {}).update(
            noise=float(N0), channel=np.array(channel), probes=st.first + len(st.probes),
            latency=symbols*(1 + self.smooth)/meta.Fs)

class ProbeDFE(_Probes, Stage):
    """A decision-feedback equalizer computed from the channel that known probes measure (the module says how)

        symbols = timed + carrier + rp.sync.equalize.ProbeDFE("my/probes", rp.symbol.load("QPSK"), channel=5, repeat=True)

    layout: the known symbols (rpps.symbol.layout; `data` a frame, `repeat`). constellation: what the data symbols are on,
    turned by `scramble` (an array over a frame's positions, or a `rp.symbol.PhaseScramble`) where the system scrambles
    them. channel, pre, smooth: the module's. forward: forward taps (default 2*channel - 1, at most 2*channel).
    noise: E|n|^2, instead of the probes' estimate. ridge: least squares' regularization on each probe.

    Each data symbol gets the MMSE forward filter for the channel there, with the decisions before it and the known
    symbols after it cancelled. Out: as many symbols as in, in place: the data symbols equalized (unbiased soft values,
    still turned by `scramble`), the known ones their known values (`rp.symbol.Pilots` takes them out). A frame cut short
    with no probe passes as it came. est[name]: `noise` (E|n|^2 of the input), `variance` (the mean error variance of the
    last segment's outputs), `channel` (the last probe's taps), `probes`, `variances` (that segment's, per data symbol),
    `latency`.
    """
    def __init__(self, layout, constellation, channel=5, pre=0, forward=None, data=None, repeat=False, smooth=0, noise=None,
                 ridge=0.0, scramble=None, name="equalizer", alone=False):
        self.forward = 2*int(channel) - 1 if forward is None else int(forward)
        if not 1 <= self.forward <= 2*int(channel):
            raise ValueError("ProbeDFE: 1 to 2*channel forward taps")
        self._setup(layout, constellation, channel, pre, data, repeat, smooth, noise, ridge, scramble, name, alone)

    def __str__(self):
        return f"ProbeDFE({self.L}, {self.forward})"

    def pos_rate(self, decode):
        return 1.0

    def new_state(self, meta):
        return SimpleNamespace(s=None)

    def _outside(self, st, x):
        return x

    def _unequalized(self, st, lo, hi):
        return st.r[lo - st.base:hi - st.base]

    def _segment(self, st, lo, hi, A, B, s, N0):
        n, y, var = self._dfe(st, lo, hi, A, B, N0)
        out = st.dec[lo - st.base:hi - st.base].copy()
        out[n - lo] = y
        self._report(st, self._meta, N0, (B or A)[1], hi - lo)
        if len(var):
            self._meta.stream.est[self.name].update(variance=float(np.mean(var)), variances=var)
        return out

    def step(self, x, st, meta):
        self._meta = meta
        s = None if st.s is None else _copy(st.s)
        if s is None and not self._start:
            s = self._fresh(0) # (a stream that did not start the operator's first frame)
        began = self._start
        s, out = self._start_frame(s)
        if began:
            anchor(meta, self, meta.pos, sum(map(len, out)) + self._held(s)[0])
        out += self._feed(s, np.asarray(x, np.complex128), meta.flush)
        st.s = s
        return np.concatenate(out).astype(np.complex64) if out else np.zeros(0, np.complex64)

def _copy(s):
    """A state a call may change: a copy of the namespace, and of the one array written in place"""
    return SimpleNamespace(**{**vars(s), "dec": s.dec.copy()})

class ProbeDemap(_Probes, Pipe):
    """Channel bits from symbols framed with known probes, through a fading channel: `*` frames, `/` detects

        llr = symbols / rp.sync.equalize.ProbeDemap("my/probes", rp.symbol.load("QPSK"), channel=3, repeat=True)

    Receive: the channel is measured on each probe and interpolated between them (the module says how); the data symbols'
    LLRs (log P(0)/P(1), per bit, known symbols dropped) come by

        method "mlse"   maximum-likelihood sequence estimation: the forward-backward algorithm (`rp.code.types.siso`) on
                        a trellis whose state is the past `channel` - 1 symbols, M^channel branches a symbol (at most
                        `MAX_LABELS`: QPSK 9 taps, 8PSK 6), the known symbols fixed in it: each symbol's posterior
                        given every sample of its segment (maxlog: the max-log approximation)
        method "dfe"    `ProbeDFE`'s outputs demapped, each with its own error variance (decisions feed back hard)

    Transmit: channel bits on the constellation, turned by `scramble`, with the layout's known symbols put in, frame after
    frame (so a profile needs no pilot or constellation step of its own). Other arguments as `ProbeDFE`. est[name]: `noise`,
    `channel`, `probes`, `latency`, `soft` (the last segment's soft symbols: posterior means, MLSE; equalizer outputs, DFE), `extra`
    (symbols past a frame, dropped).
    """
    CATEGORY = Category.SYNC
    MAX_LABELS = 1 << 18

    def __init__(self, layout, constellation, channel=3, pre=0, method="mlse", forward=None, data=None, repeat=False,
                 smooth=0, noise=None, ridge=0.0, scramble=None, maxlog=False, name="equalizer", alone=False):
        if method not in ("mlse", "dfe"):
            raise ValueError(f"ProbeDemap: method \"mlse\" or \"dfe\", not {method!r}")
        self.method, self.maxlog = method, bool(maxlog)
        self.forward = 2*int(channel) - 1 if forward is None else int(forward)
        if not 1 <= self.forward <= 2*int(channel):
            raise ValueError("ProbeDemap: 1 to 2*channel forward taps")
        self._setup(layout, constellation, channel, pre, data, repeat, smooth, noise, ridge, scramble, name, alone)
        M = len(self.alphabet)
        if method == "mlse":
            if M**self.L > self.MAX_LABELS:
                raise ValueError(f"ProbeDemap: {M} symbols over {self.L} taps is {M}^{self.L} branches a symbol, more "
                                 f"than {self.MAX_LABELS}: use method \"dfe\"")
            from ..code.types.trellis import Trellis
            S = M**(self.L - 1)
            self.trellis = Trellis((np.arange(S)[:, None]*M + np.arange(M)[None, :]) % S) # state: a[n-1] least significant

    def __str__(self):
        return f"ProbeDemap({self.method}, {self.L})"

    def takes(self, encode):
        return {Rep.CHANNEL} if encode else {Rep.SYMBOLS}

    def pos_rate(self, decode):
        f = self.frames
        if f.data is None:
            return 1.0
        r = f.data*self.bits.shape[1]/f.layout.frame(0, f.data).total
        return r if decode else 1/r

    def _outside(self, st, x):
        e = self._meta.stream.est.setdefault(self.name, {})
        e["extra"] = e.get("extra", 0) + len(x)
        return np.zeros(0, np.float32)

    def _unequalized(self, st, lo, hi):
        return np.zeros(int(np.count_nonzero(~st.known[lo - st.base:hi - st.base]))*self.bits.shape[1], np.float32)

    def _segment(self, st, lo, hi, A, B, s, N0):
        if self.method == "dfe":
            from ..math import demap
            n, y, var = self._dfe(st, lo, hi, A, B, N0)
            llr, soft = np.zeros(0, np.float32), y
            if len(n):
                lab = self.bits.astype(bool)
                turned = y*np.conj(st.turn[n - st.base])
                llr = demap.llr_rows(np, turned[:, None], self.alphabet, lab, demap.mask_matrix(lab),
                                     np.maximum(var, 1e-12), self.maxlog, floor=1e-12).reshape(-1)
        else:
            llr, soft = self._mlse(st, lo, hi, A, B, s, N0)
        self._report(st, self._meta, N0, (B or A)[1], hi - lo)
        self._meta.stream.est[self.name]["soft"] = soft
        return llr

    def _mlse(self, st, lo, hi, A, B, s, N0):
        """LLRs and posterior-mean symbols of the data of [lo, hi), `s` where its probe starts (None: none ends it)"""
        L, b, pre, M = self.L, st.base, self.pre, len(self.alphabet)
        data = lo + np.flatnonzero(~st.known[lo - b:(hi if s is None else s) - b])
        bps = self.bits.shape[1]
        if not len(data):
            return np.zeros(0, np.float32), np.zeros(0, np.complex128)
        # Steps are symbols: L - 1 before the segment set the state, and the samples go on while data still reaches them
        sym = np.arange(lo - L + 1, hi + pre if s is None else s + L - 1)
        T = len(sym)
        inside = (sym >= 0) & (sym < hi)
        idx = np.where(inside, sym - b, 0)
        known = inside & st.known[idx]
        turn = np.where(inside, st.turn[idx], 1.0)
        alpha = turn[:, None]*self.alphabet[None, :]                      # (T, M): what each symbol may be
        alpha[known] = st.value[idx[known]][:, None]
        prior = np.zeros((T, M))
        prior[known, 1:] = -np.inf                                        # (a known symbol: one way through)
        at = sym - pre
        have = (sym >= lo) & (at >= 0) & (at < hi)
        q = np.where(have, st.r[np.where(have, at - b, 0)], 0)
        g = self._channel(sym, A, B)
        before = np.concatenate((np.broadcast_to(self.alphabet, (L - 1, M)), alpha)) # symbols L-1 steps back
        metric = np.zeros((T, M**L))
        chunk = max(1, (1 << 21)//M**L)
        for a in range(0, T, chunk):
            t = np.arange(a, min(a + chunk, T))
            e = g[t, :1]*alpha[t]                                          # (t, M): the newest symbol the least significant
            for d in range(1, L):
                e = (e[:, None, :] + (g[t, d, None]*before[t + L - 1 - d])[:, :, None]).reshape(len(t), -1)
            metric[t] = np.abs(q[t, None] - e)**2*(-1.0/N0)*have[t, None]
        from ..code.types.trellis import siso, bit_llrs
        post = siso(self.trellis, metric[None], prior=prior[None], maxlog=self.maxlog).inputs[0]
        logp = post[data - sym[0]]
        p = np.exp(logp - logp.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return bit_llrs(logp, self.bits, self.maxlog).astype(np.float32).reshape(len(data)*bps), p @ self.alphabet

    def decode(self, data):
        ctx = dict(data.ctx)
        meta = self._meta = data.meta
        key = (self, "rx")
        st = ctx.get(key)
        st = None if st is None else _copy(st)
        if st is None and not self._start:
            st = self._fresh(0)
        began = self._start
        st, out = self._start_frame(st)
        if began:
            anchor(meta, self, meta.pos, sum(map(len, out)) + self._held(st)[1]*self.bits.shape[1])
        out += self._feed(st, np.asarray(data.data, np.complex128), data.flush)
        ctx[key] = st
        y = np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)
        return data.derive(y, Category.SYNC, dtype.LLR, Mod, ctx, rep=Rep.CHANNEL)

    def encode(self, data):
        ctx = dict(data.ctx)
        key = (self, "tx")
        st = ctx.get(key)
        if st is None or self._start:
            self._start = False
            number, self.number = self.number, None
            k = (st.k + (st.i > 0) if st is not None else 0) if number is None else number
            n = st.n if st is not None and st.i == 0 and k == st.k else 0 # (a start where a frame was due)
            st = SimpleNamespace(i=0, k=k, n=n) # i: data symbols of the frame so far
            anchor(data.meta, self, data.meta.pos, 0)
        else:
            st = SimpleNamespace(**vars(st))
        bps = self.bits.shape[1]
        bits = align(ctx, (self, "bits"), data.bits(), bps, pad=True)
        x = np.asarray(self.constellation.modulate(bits), np.complex64) if len(bits) else np.zeros(0, np.complex64)
        f_ = self.frames
        if f_.data is None:
            raise ValueError("ProbeDemap: how many data symbols a frame holds is not known (`data`)")
        out, j = [x[:0]], 0
        while j < len(x): # Frames follow one another: with repeat the turns count on through them
            f = f_.layout.frame(st.k, f_.data)
            n = min(len(x) - j, f.data - st.i)
            turn = None if f_.turn is None else (lambda at, before=st.n: f_.turn(before + at))
            out.append(f.place(st.i, x[j:j + n], turn)[1])
            st.i += n
            j += n
            if st.i == f.data:
                st.i, st.k, st.n = 0, st.k + 1, st.n + f.total if f_.repeat else 0
        ctx[key] = st
        y = np.concatenate(out).astype(np.complex64)
        return data.derive(y, Category.SYNC, dtype.SYMBOLS, Mod, ctx, rep=Rep.SYMBOLS)

# ---- real symbols from complex ones, a frame at a time

class FrameLS(Stage):
    """Find the frames of a layout among symbols and equalize each by least squares, to **real** levels

        levels = symbols + rp.sync.equalize.FrameLS("my/field", range(-7, 8, 2), taps=64, pre=24, repeat...)
        data = levels / rp.symbol.Pilots("my/field", repeat=True)       # the known symbols out

    For one-dimensional symbols read from a complex signal: a vestigial sideband (rpps.wave.VSB), whose real part carries
    the symbols and whose imaginary part their neighbours. The equalizer is **widely linear**: output n is
    Re(sum_m g[m] z[n + m - pre]) + b, so it takes both parts of the input, and the bias takes a pilot's constant off.

    **Frames** (rpps.symbol.layout; the frames of its cycle in turn) are found by their first stretch of known symbols
    (a field sync): its normalised correlation, largest over a whole frame's offsets and above `threshold`. Frames come
    out whole, the layout's first first, one after another (so `rp.symbol.Pilots(layout, repeat=True)` after it stays in
    step). Each frame's start is checked two symbols either way; after `misses` frames in a row whose start is not there,
    they are searched for again (what lies between is dropped).

    **Equalizing**: a frame is cut into `blocks`; for each, the taps solve least squares over its usable known symbols and
    `train` others against the nearest of `levels`, `iters` times, with `forget` of the last block's normal equations kept.
    The first frame found is solved on its known symbols first, so it needs no open eye. Each block's output is scaled
    by a straight line fitted to its decisions (a least-squares equalizer's gain falls short by the noise's share).
    ignore: [[at, count], ...] stretches of known symbols (frame positions) whose values are not to be trained on (reserved
    ones a transmitter may fill as it likes).

    Out: as many symbols as the frames hold, real (their known ones too). Latency: a frame. stream.est[name]: `snr` (dB:
    the levels' power over the decisions' squared error), `frames`, `lost`, `metric`, `taps`, `bias`, `latency`. Taps
    reach `pre` symbols before a symbol and `taps - pre - 1` after: echoes further out are not removed.
    """
    KNOWN = 4.0 # The weight of a known symbol against a decided one
    LEAK = 1e-5 # Diagonal loading of the normal equations (a part of their mean diagonal), toward the taps before

    def __init__(self, layout, levels, taps=64, pre=24, blocks=4, train=3000, iters=2, forget=0.2, threshold=0.35,
                 misses=3, ignore=(), data=None, name="equalizer"):
        if taps < 1 or not 0 <= pre < taps or blocks < 1 or train < taps*2 or iters < 1:
            raise ValueError("FrameLS: taps 1 or more, pre in 0 .. taps - 1, blocks and iters 1 or more, train at least "
                             "twice the taps")
        self.frames = _Frames(layout, data, True, None)
        self.levels = np.sort(np.real(np.asarray(levels, np.complex128))).astype(np.float64)
        if len(self.levels) < 2:
            raise ValueError("FrameLS: two or more levels")
        self.edges = (self.levels[1:] + self.levels[:-1])/2
        self.taps, self.pre, self.blocks, self.train = int(taps), int(pre), int(blocks), int(train)
        self.iters, self.forget, self.threshold, self.misses = int(iters), float(forget), float(threshold), int(misses)
        self.name = name
        L = self.frames.layout
        if self.frames.data is None:
            raise ValueError("FrameLS: how many data symbols a frame holds is not known (`data`)")
        self.cycle = L.cycle
        self.shapes = [] # per frame of the cycle: (total, usable known (bool), values, the preamble's start and symbols)
        for k in range(self.cycle):
            f = L.frame(k, self.frames.data)
            usable = f.known.copy()
            for at, n in ignore:
                usable[int(at):int(at) + int(n)] = False
            value = np.real(f.values).astype(np.float64)
            where = np.flatnonzero(usable)
            if not len(where):
                raise ValueError(f"FrameLS: layout {L.name} has no known symbols to find its frames by")
            a = int(where[0])
            off = np.flatnonzero(~usable[a:])
            b = a + int(off[0]) if len(off) else f.total
            word = value[a:b] - value[a:b].mean()
            if b - a < 8 or not np.any(word):
                raise ValueError(f"FrameLS: layout {L.name}'s first known stretch ({b - a} symbols) is too short to find")
            self.shapes.append((f.total, usable, value, a, word))
        if len({s[0] for s in self.shapes}) != 1:
            raise ValueError("FrameLS: the layout's frames must be of one length")
        self.total = self.shapes[0][0]

    def __str__(self):
        return f"FrameLS({self.frames.layout.name}, {self.taps})"

    def pos_rate(self, decode):
        return 1.0

    def new_state(self, meta):
        return SimpleNamespace(buf=np.zeros(0, np.complex64), locked=False, k=0, miss=0, w=None, A=None, b=None, lost=0,
                               metric=0.0, snr=None)

    def _metric(self, z, word):
        """|correlation| of z with the word, normalised, at every offset it fits"""
        c = np.abs(correlate(z, word))
        e = np.concatenate(([0.0], np.cumsum(np.abs(z).astype(np.float64)**2)))
        energy = e[len(word):] - e[:-len(word)]
        return c/np.sqrt(np.maximum(energy*np.sum(word*word), 1e-30))

    def _acquire(self, st, final):
        F = self.total
        need = F + max(s[3] + len(s[4]) for s in self.shapes)
        # (held far enough to start at whichever frame of the cycle is next)
        if len(st.buf) < need + (self.cycle - 1)*F and not (final and len(st.buf) >= F):
            return False
        best = (0.0, 0, 0)
        for v, (_, _, _, a, word) in enumerate(self.shapes):
            m = self._metric(st.buf[a:min(len(st.buf), need)], word)[:F]
            o = int(np.argmax(m))
            if m[o] > best[0]:
                best = (float(m[o]), o, v)
        metric, o, v = best
        st.metric = metric
        if metric < self.threshold:
            st.buf = st.buf[min(F, len(st.buf)):]
            return len(st.buf) >= need
        st.buf = st.buf[o + ((st.k - v) % self.cycle)*F:] # The frame whose turn it is
        st.locked, st.miss = True, 0
        return True

    def _rows(self, ext, rows):
        X = np.lib.stride_tricks.sliding_window_view(ext, self.taps)[rows]
        return np.concatenate((X.real, -X.imag, np.ones((len(rows), 1), np.float32)), axis=1)

    def _solve(self, st, A, b):
        """The taps from the normal equations. A signal on part of the band (a vestigial sideband's complex symbols fill
        little more than half) leaves directions the equations hardly fix: the loading keeps those where they were"""
        n = len(b)
        load = self.LEAK*np.trace(A)/n
        st.w = np.linalg.solve(A + load*np.eye(n), b + load*st.w)

    def _filter(self, st, ext, a, b):
        L = self.taps
        g = (st.w[:L] + 1j*st.w[L:2*L]).astype(np.complex64)
        return convolve(ext[a:b + L - 1], g[::-1], "valid").real.astype(np.float64) + st.w[2*L]

    def _decide(self, y):
        return self.levels[np.searchsorted(self.edges, y)]

    def _equalize(self, st, ext, shape):
        F, usable, value = shape[:3]
        if st.w is None: # On the known symbols alone first
            rows = np.flatnonzero(usable)
            X = self._rows(ext, rows).astype(np.float64)
            st.w = np.linalg.lstsq(X, value[rows], rcond=1e-4)[0]
        out = np.empty(F)
        edges = np.linspace(0, F, self.blocks + 1).astype(int)
        err, count = 0.0, 0
        for a, b in zip(edges[:-1], edges[1:]):
            known = a + np.flatnonzero(usable[a:b])
            other = a + np.flatnonzero(~usable[a:b])
            if len(other) > self.train:
                other = other[np.linspace(0, len(other) - 1, self.train).astype(int)]
            rows = np.concatenate((known, other))
            X = self._rows(ext, rows)                     # float32: a Gram matrix in half the time
            weight = np.concatenate((np.full(len(known), self.KNOWN), np.ones(len(other)))).astype(np.float32)
            XW = (X*weight[:, None]).T
            A = (XW @ X).astype(np.float64)               # (the rows stay: only the decisions change between iterations)
            for _ in range(self.iters):
                y = X @ st.w.astype(np.float32)
                target = np.concatenate((value[known], self._decide(y[len(known):]))).astype(np.float32)
                c = (XW @ target).astype(np.float64)
                if st.A is None:
                    self._solve(st, A, c)
                else:
                    self._solve(st, A + self.forget*st.A, c + self.forget*st.b)
            st.A, st.b = A, c
            y = self._filter(st, ext, a, b)
            pick = y[other - a]
            d = self._decide(pick)
            if len(pick):
                dm = d - d.mean()
                gain = float(np.dot(dm, pick - pick.mean())/max(np.dot(dm, dm), 1e-30))
                if 0.5 < gain < 1.5:
                    offset = pick.mean() - gain*d.mean()
                    y = (y - offset)/gain
                e = y[other - a] - self._decide(y[other - a])
                err, count = err + float(np.dot(e, e)), count + len(e)
            out[a:b] = y
        if count and err > 0:
            st.snr = float(10*np.log10(np.mean(self.levels**2)/(err/count)))
        return out

    def step(self, x, st, meta):
        st.buf = np.concatenate((st.buf, np.asarray(x, np.complex64)))
        F, L, pre = self.total, self.taps, self.pre
        out = []
        while True:
            if not st.locked:
                if not self._acquire(st, meta.flush):
                    break
                if not st.locked:
                    continue
                st.lead = np.zeros(0, np.complex64) # The symbols before the frame, as far as held
            tail = L - pre + 2
            if len(st.buf) < F + tail and not (meta.flush and len(st.buf) >= F):
                break
            shape = self.shapes[st.k % self.cycle]
            a, word = shape[3], shape[4]
            lo = max(a - 2, -len(st.lead))
            around = np.concatenate((st.lead, st.buf))[len(st.lead) + lo:len(st.lead) + a + 2 + len(word)]
            m = self._metric(around, word)
            o = int(np.argmax(m))
            st.metric = float(m[o])
            shift = 0
            if m[o] >= 0.6*self.threshold:
                st.miss, shift = 0, o + lo - a
            else:
                st.miss += 1
                if st.miss >= self.misses:
                    st.locked, st.w, st.A = False, None, None
                    st.lost += 1
                    events.report("lost", "the training word", step=type(self).__name__)
                    continue
            held = np.concatenate((st.lead, st.buf))
            s = len(st.lead) + shift
            ext = np.zeros(F + L - 1, np.complex64)
            i0, i1 = max(s - pre, 0), min(s - pre + len(ext), len(held))
            ext[i0 - (s - pre):i1 - (s - pre)] = held[i0:i1]
            out.append(self._equalize(st, ext, shape))
            st.k += 1
            end = s + F
            st.lead = held[max(end - pre - 2, 0):end]
            st.buf = held[end:]
        meta.stream.est[self.name] = dict(
            snr=st.snr, frames=st.k, lost=st.lost, metric=st.metric, locked=st.locked, latency=F/meta.Fs,
            taps=None if st.w is None else st.w[:L] + 1j*st.w[L:2*L], bias=None if st.w is None else float(st.w[2*L]))
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)

def phase_moment(points, most=12):
    """(M, E[a^M]) for the smallest M whose moment E[a^M] is not zero: what the phase is read from (2 BPSK, 4 QPSK and
    square QAM, 8 8PSK); (0, 0) when none up to `most` (a constellation with no phase to read). Not the rotational
    symmetry (`rp.sync.acquire.symmetry`), which some APSK sets differ in"""
    p = np.asarray(points, dtype=np.complex128)
    scale = np.mean(np.abs(p))
    for m in range(1, most + 1):
        mom = np.mean(p**m)
        if abs(mom) > 1e-6*scale**m:
            return m, complex(mom)
    return 0, 0j
