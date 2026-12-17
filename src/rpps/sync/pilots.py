from types import SimpleNamespace

import numpy as np

from .. import _strings
from ..base import Stage
from ..base.control import anchor
from ..base.rpps import FRAME
from ..math.interp import parabolic_offset
from . import settings

_s = _strings.of(__name__)

_SHARED = {} # (n_fft, span's middle and width, noise) -> (solved neighbourhoods, filters kept)

class _Wiener:
    """The channel on target carriers from its observations on others: each from the `neighbors` nearest, by the
    minimum mean square error weights for echoes spread evenly over `span` samples and observations `snr` above noise.
    turn: (active carriers, their factors): what carriers are sent turned by (a map's "turn"), off while smoothing"""
    def __init__(self, n_fft, span, snr, neighbors, turn=None):
        self.N, self.neighbors = n_fft, int(neighbors)
        self.turn = turn
        self.mid, self.wide = (span[0] + span[1])/2, max(span[1] - span[0], 1e-3)
        self.noise = 10**(-snr/10)
        # what it solved follows from its settings alone: every estimator of the same settings shares it (a chain made again
        # for a hypothesis or a control starts warm)
        if len(_SHARED) >= settings.pilots.SHARED:
            _SHARED.clear() # (those holding an entry keep it)
        self._solved, self._kept = _SHARED.setdefault((self.N, self.mid, self.wide, self.noise), ({}, {}))

    def __deepcopy__(self, memo):
        return self # (what it remembers follows from its settings: copies share it)

    def _corr(self, d):
        return np.exp(-2j*np.pi*d*self.mid/self.N)*np.sinc(d*self.wide/self.N)

    def filter(self, observed, targets):
        """(indices into the observations (T, M), weights (T, M)) for sorted observed carriers"""
        key = (observed.tobytes(), targets.tobytes())
        hit = self._kept.get(key)
        if hit is None:
            M = min(self.neighbors, len(observed))
            first = np.clip(np.searchsorted(observed, targets) - M//2, 0, len(observed) - M)
            idx = first[:, None] + np.arange(M)[None, :]
            rel = observed[idx] - targets[:, None]
            w = np.empty((len(targets), M), np.complex64)
            for i, r in enumerate(rel): # (few distinct neighbourhoods: pilots are regular)
                k = r.tobytes()
                v = self._solved.get(k)
                if v is None:
                    if len(self._solved) > 50000:
                        self._solved.clear()
                    R = self._corr(r[:, None] - r[None, :]) + self.noise*np.eye(M)
                    v = np.linalg.solve(R.T, self._corr(-r))
                    # Exact for an echo in the middle of the span (the least squares weights alone shrink toward 0
                    # where the observations are few)
                    at_mid = v @ np.exp(-2j*np.pi*r*self.mid/self.N)
                    v = self._solved[k] = (v/at_mid if abs(at_mid) > 0.25 else v).astype(np.complex64)
                w[i] = v
            if len(self._kept) >= 256:
                self._kept.clear()
            hit = self._kept[key] = (idx, w)
        return hit

    def __call__(self, observed, values, targets):
        """values (..., observed) -> (..., targets)"""
        idx, w = self.filter(observed, targets)
        v = np.asarray(values).astype(np.complex64, copy=False)
        at = factors = None
        if self.turn is not None:
            at, factors = self.turn
            v = v*np.conj(factors[np.searchsorted(at, observed)])
        out = v.take(idx[:, 0], axis=-1)*w[:, 0]
        for j in range(1, idx.shape[1]): # (a neighbor at a time: no (rows, targets, neighbors) array)
            out += v.take(idx[:, j], axis=-1)*w[:, j]
        if self.turn is not None:
            out *= factors[np.searchsorted(at, targets)]
        return out


def turn_of(m):
    """What `_Wiener` takes of a resource map's "turn" """
    return None if m.turn is None else (m.active, m.turn.astype(np.complex64))

class PilotEqualizer(Stage):
    """Equalize OFDM carriers from the known cells of a resource map: n_fft carrier values per OFDM symbol in, the same
    with the channel removed, and each carrier's reliability |H|^2 as its weight (Data.weights), which the demapper uses

        grid = samples + rp.wave.OFDMRx(**m.timing()) + rp.sync.PilotEqualizer(m)
        llrs = grid / rp.symbol.Carriers(m) / constellation

    Block estimation, in one of two ways, by what the map holds (`rpps.symbol.resource`):

    **Training** (a map with training cells: a preamble). The channel is taken from the training symbols (those in a row
    averaged), smoothed across carriers, and held until training comes again; symbols ahead of it wait. In every symbol
    after it, the pilot cells give the common phase and the phase's slope across the carriers (a residual carrier offset,
    a sample clock), tracked from symbol to symbol and taken off.

    **Pilots only** (scattered and continual pilots, or pilots in every symbol). First each symbol's common phase and
    slope against the symbol before, from the pilots both hold (continual pilots), are taken off. Then on every carrier
    that holds pilots the channel is interpolated linearly in time between them, and across carriers from those. A
    symbol is given once the symbols its interpolation needs have come: `delay` symbols (the longest gap between a
    carrier's pilots, less one).

    Across carriers (both ways) the channel is the minimum mean square error estimate from the `neighbors` nearest
    observations, for echoes spread evenly over `span` = (earliest, latest) samples about the start the FFT window assumes
    (default: -prefix/4 to the prefix, narrowed to what the pilots' spacing resolves) at `snr` dB of the observations over
    their noise. A multipath channel inside that, a constant phase, and a timing a few samples off come off.

    Symbol 0 is the first the stage sees: frame sync starts the stream on a frame's first symbol.
    Estimates in stream.est[name]: symbols done, the last symbol's phase (rad) and slope (rad a carrier), power (mean
    |H|^2).

    Carriers the map marks "raw" go out as received (their phase and slope taken off), weight 1: differentially
    modulated carriers without pilots near enough to say their channel.

    map: a resource map (`rp.symbol.load_map`), its name or dict, or an `rp.symbol.Carriers` (its map)"""
    WEIGHTS = True
    CHUNK = 64 # Symbols interpolated at a time

    def __init__(self, map, span=None, snr=25.0, neighbors=16, name="equalizer", **params):
        from ..symbol.resource import load_map
        m = self.map = load_map(getattr(map, "map", map), **params)
        self.name = name
        self.training = m.has_training()
        T = m.cycle_end
        seen = [m.active[m.symbol(l).pilots] for l in range(T)]
        if not any(len(s) for s in seen):
            raise ValueError(_s.pilotequalizer_holds_no_pilot_or_training(m_name=m.name))
        self.carriers = np.unique(np.concatenate(seen)) # (every carrier that is ever known)
        if span is None:
            union = np.unique(np.concatenate([m.active[m.symbol(l).training] for l in range(T)])) if self.training else self.carriers
            gap = float(np.median(np.diff(union))) if len(union) > 1 else float(m.n_fft)
            width = min(1.25*m.cp, 0.65*m.n_fft/gap) # (twice oversampled, near enough: sharper fits are unstable)
            early = -min(m.cp/4, width/4)
            span = (early, early + width)
        self.span = (float(span[0]), float(span[1]))
        self.wiener = _Wiener(m.n_fft, self.span, snr, neighbors, turn_of(m))
        self.delay = 0
        if not self.training:
            start = 0 if m.frame else m.head
            n = m.frame*m.frames if m.frame else m.period
            where = {}
            for l in range(n):
                for k in m.active[m.symbol(start + l).pilots]:
                    where.setdefault(int(k), []).append(l)
            self.delay = max(max(np.diff(v + [v[0] + n]).max() for v in where.values()) - 1, 0)
            self.delay = int(self.delay)
        self._column = np.full(len(m.active), -1) # active index -> index into self.carriers
        self._column[np.searchsorted(m.active, self.carriers)] = np.arange(len(self.carriers))

    def __str__(self):
        return f"PilotEqualizer({self.map.name})"

    def new_state(self, meta):
        return SimpleNamespace(rest=np.zeros(0, np.complex64), l=0, next=0, held=[], sum=None, power=None, H=None,
                               phase=0.0, slope=0.0, prev=None, obs={}, rows={})

    # ---- phase and slope

    @staticmethod
    def _fit(r, k):
        """(common phase, slope a carrier) of the phasors r seen at carriers k"""
        total = r.sum()
        if not len(r) or total == 0:
            return 0.0, 0.0
        a = float(np.angle(total))
        if len(r) < 2:
            return a, 0.0
        w = np.abs(r)
        th = np.angle(r*np.exp(-1j*a))
        S = w.sum()
        if S <= 0:
            return a, 0.0
        kc = k - (w @ k)/S
        den = w @ (kc*kc)
        b = float((w @ (kc*th))/den) if den > 0 else 0.0
        return a + float((w @ th)/S - b*(w @ k)/S), b

    # ---- training

    def _train(self, st, y, l, out, weights):
        m = self.map
        c = m.symbol(l)
        if len(c.training):
            if st.sum is None:
                st.sum, st.power = np.zeros(len(m.active), np.complex128), np.zeros(len(m.active))
            t = c.training
            st.sum[t] += y[t]*np.conj(c.values[t])
            st.power[t] += np.abs(c.values[t])**2
            st.held.append((l, y, True))
            return
        if st.sum is not None:
            self._channel(st, out, weights)
        if st.H is None:
            st.held.append((l, y, False))
        else:
            self._equalize(st, y, l, out, weights, False)

    def _channel(self, st, out, weights):
        """The training in hand becomes the channel, and the symbols that waited for it go out"""
        have = st.power > 0
        raw = st.sum[have]/st.power[have]
        st.H = self.wiener(self.map.active[have], raw, self.map.active)
        st.sum = st.power = None
        st.phase = st.slope = 0.0
        held, st.held = st.held, []
        for l, y, training in held:
            self._equalize(st, y, l, out, weights, training)

    def _equalize(self, st, y, l, out, weights, training):
        m = self.map
        c = m.symbol(l)
        if st.H is None: # No training ever came: nothing known of the channel
            out.append(np.zeros(len(y), np.complex128))
            weights.append(np.zeros(len(y)))
            return
        H = st.H
        p = c.pilots
        if len(p) and not training:
            k = m.active[p]
            r = y[p]*np.conj(H[p]*c.values[p])*np.exp(-1j*(st.phase + st.slope*k))
            a, b = self._fit(r, k)
            st.phase, st.slope = float(np.angle(np.exp(1j*(st.phase + a)))), st.slope + b
        turn = 0.0 if training else st.phase + st.slope*m.active
        H = np.where(m.raw, 1.0, np.where(np.abs(H) < 1e-9, 1e-9, H))
        out.append(y*np.exp(-1j*turn)/H)
        weights.append(np.abs(H)**2)

    # ---- pilots only

    def _take(self, st, y, l):
        """A symbol in: its phase and slope against the one before taken off, its pilots' channel values kept"""
        m = self.map
        c = m.symbol(l)
        p = c.pilots
        k = m.active[p]
        h = y[p]*np.conj(c.values[p])/np.abs(c.values[p])**2
        if st.prev is not None and len(p):
            pk, ph = st.prev
            _, a, b = np.intersect1d(k, pk, assume_unique=True, return_indices=True)
            if len(a):
                turn = h[a]*np.conj(ph[b])*np.exp(-1j*(st.phase + st.slope*k[a]))
                da, db = self._fit(turn, k[a])
                st.phase, st.slope = float(np.angle(np.exp(1j*(st.phase + da)))), st.slope + db
        rot = np.exp(-1j*(st.phase + st.slope*m.active))
        y = y*rot
        h = h*rot[p]
        if len(p):
            st.prev = (k, h)
        obs = np.full(len(self.carriers), np.nan, np.complex128)
        obs[self._column[p]] = h
        st.obs[l], st.rows[l] = obs, y

    def _interpolate(self, st, first, count, out, weights):
        m, D = self.map, self.delay
        U = len(self.carriers)
        ls = range(first, first + count)
        nan = np.full(U, np.nan, np.complex128)
        T = np.array([st.obs.get(l, nan) for l in range(first - D, first + count + D)])
        before, after = np.full((count, U), np.nan, np.complex128), np.full((count, U), np.nan, np.complex128)
        db, da = np.zeros((count, U)), np.zeros((count, U))
        for d in range(D + 1):
            for near, dist, at in ((before, db, D - d), (after, da, D + d)):
                x = T[at:at + count]
                new = np.isnan(near) & ~np.isnan(x)
                near[new], dist[new] = x[new], d
        lone_b, lone_a = np.isnan(after), np.isnan(before)
        t = db/np.maximum(db + da, 1)
        H = before + (after - before)*t
        H = np.where(lone_b, before, np.where(lone_a, after, H))
        have = ~np.isnan(H)
        full = np.zeros((count, len(m.active)), np.complex128)
        # Rows with the same carriers observed go together
        if (have == have[0]).all():
            masks, which = have[:1], np.zeros(count, np.int64)
        else:
            masks, which = np.unique(have, axis=0, return_inverse=True)
            which = which.reshape(-1)
        for j, mask in enumerate(masks):
            rows = np.flatnonzero(which == j)
            if mask.any():
                full[rows] = self.wiener(self.carriers[mask], H[np.ix_(rows, np.flatnonzero(mask))], m.active)
        full = np.where(np.abs(full) < 1e-9, 1e-9, full)
        full[:, m.raw] = 1.0
        for i, l in enumerate(ls):
            out.append(st.rows.pop(l)/full[i])
            weights.append(np.abs(full[i])**2)
        for l in [l for l in st.obs if l < first + count - D]:
            del st.obs[l]

    def step(self, samples, st, meta):
        m = self.map
        n = m.n_fft
        x = np.concatenate((st.rest, np.asarray(samples, np.complex64)))
        count = len(x)//n
        st.rest = x[count*n:]
        grid = x[:count*n].reshape(count, n)[:, m.bins].astype(np.complex128)
        out, weights = [], []
        if self.training:
            for y in grid:
                self._train(st, y, st.l, out, weights)
                st.l += 1
            if meta.flush:
                if st.sum is not None:
                    self._channel(st, out, weights)
                held, st.held = st.held, []
                for l, y, training in held:
                    self._equalize(st, y, l, out, weights, training)
        else:
            for y in grid:
                self._take(st, y, st.l)
                st.l += 1
            ready = st.l if meta.flush else st.l - self.delay
            while st.next < ready:
                k = min(self.CHUNK, ready - st.next)
                self._interpolate(st, st.next, k, out, weights)
                st.next += k
        res = np.zeros((len(out), n), np.complex64)
        w = np.zeros((len(out), n), np.float32)
        if out:
            res[:, m.bins] = np.array(out)
            w[:, m.bins] = np.array(weights)
            meta.stream.est[self.name] = {"symbols": st.l, "phase": st.phase, "slope": st.slope,
                                          "power": float(np.mean(weights[-1]))}
        meta.weights = w.reshape(-1)
        return res.reshape(-1)

class PilotPhase(Stage):
    """Carrier phase over each frame from its known symbols: a line through the phases they measure, taken off the frame

        payload = symbols + rp.sync.PilotPhase("dvbs2/pilots", data=360*90)

    Block estimation per frame, data-aided: the phase of each of the layout's blocks of known symbols
    (rpps.symbol.layout: the mean of the symbols times the conjugate values) at its center, unwrapped in order, and a
    least-squares line through them (and through `lead`: a position before the payload where the phase is known to be 0,
    the frame's preamble once a frame sync took its phase off). A frame is held until it is whole. `left`: a frequency
    (cycles a symbol) known to be on the frame still, taken off from `lead` first
    (a control: FrameSync's `cfo_left`, the part of a tracked frequency its preambles, far apart, could not place),
    so the blocks' phases are unwrapped about it. Without pilots, or before a profile says how many data symbols a frame
    has (`data`, unless the layout does), the symbols pass unchanged (`left` too: with nothing to check it by, it is not
    taken off). Frames start where a profile applies a change (rpps.profile.control), or at the start of the stream;
    repeat: they follow one another, the layout's in turn.
    search (cycles a symbol): the line by maximum likelihood instead, far under the noise, where one block's phase is too
    weak to unwrap: the frequency within +-search whose correlation over all the known symbols together is largest, and
    its phase (`lead` is not used).
    Estimates in stream.est[name]: the last frame's phase line (phase at the start, per symbol).
    """
    STREAM_FLAGS = ("_start",)
    CONTROLS = {"frame": "live", "data": "live", "pilots": "live", "left": "live", "number": "live", "layout": "live"}
    SCOPE = FRAME
    PER_ROW = ("left",) # differs frame by frame: a parallel region's batch takes it row by row

    def __init__(self, layout, data=None, pilots=True, lead=None, name="pilots", left=0.0, repeat=False, search=None):
        from ..symbol.layout import load_layout
        self.layout = load_layout(layout)
        self.data = self.layout.data if data is None else int(data)
        self.pilots, self.lead, self.name = bool(pilots), lead, name
        self.left, self.repeat = float(left), bool(repeat)
        self.search = None if search is None else float(search)
        if self.search is not None and not 0 < self.search < 0.5:
            raise ValueError(_s.pilotphase_search_in_0_0(name=name))
        self.number = None
        self._start = True

    def __str__(self):
        return f"PilotPhase({self.name})"

    def control(self, frame=None, data=None, pilots=None, left=None, number=None, layout=None):
        if layout is not None:
            from ..symbol.layout import load_layout
            self.layout = load_layout(layout)
        if data is not None:
            self.data = int(data)
        if pilots is not None:
            self.pilots = bool(pilots)
        if left is not None:
            self.left = float(left)
        if number is not None:
            self.number = int(number)
        self._start = True

    def pos_rate(self, decode):
        return 1.0

    def kernel(self, params, how):
        """The batch carrier fit, for the frame `params` set (without one, or without pilots, the symbols pass). Not for
        frames that repeat or differ in turn"""
        from .kernels import PilotLine
        if self.repeat or self.search is not None or (self.layout.cycle > 1 and self.pilots):
            return None
        if params:
            self.control(**params)
        if self.data is None or not self.pilots:
            return PilotLine((), 0, self.lead, self.name) # the symbols pass
        f = self.layout.frame(0, self.data)
        return PilotLine(f.blocks, f.total, self.lead, self.name, self.left)

    def new_state(self, meta):
        return SimpleNamespace(held=np.zeros(0, np.complex128), i=0, k=-1)

    def _ml(self, y, blocks):
        """`search`: (frequency, phase at the frame's start) in radians, by the largest coherent sum over the blocks"""
        pos = np.array([s + (len(v) - 1)/2 for s, v in blocks])
        z = np.array([np.sum(y[s:s + len(v)]*np.conj(v)) for s, v in blocks])
        span = max(float(pos.max() - pos.min()), 1.0)
        step = np.pi/(4*span) # (an eighth of the correlation's width)
        m = int(np.ceil(2*np.pi*self.search/step))
        w = step*np.arange(-m, m + 1)
        F = np.abs(np.exp(-1j*np.outer(w, pos)) @ z)
        j = int(np.clip(np.argmax(F), 1, len(F) - 2))
        l, c, r = F[j - 1:j + 2]
        best = w[j] + step*float(parabolic_offset(l, c, r, peak_only=True, clip=1))
        return float(best), float(np.angle(np.exp(-1j*best*pos) @ z))

    def _fit(self, y, blocks):
        if self.search is not None and blocks:
            rate, phase = self._ml(y, blocks)
            return y*np.exp(-1j*(phase + rate*np.arange(len(y)))), (phase, rate)
        w = 2*np.pi*self.left
        if w and blocks:
            y = y*np.exp(-1j*w*(np.arange(len(y)) - (self.lead or 0.0)))
        pos = [s + len(v)/2 for s, v in blocks]
        ph = [float(np.angle(np.mean(y[s:s + len(v)]*np.conj(v)))) for s, v in blocks]
        if self.lead is not None:
            pos, ph = [float(self.lead)] + pos, [0.0] + ph
        if not ph:
            return y, (0.0, 0.0)
        ph = np.unwrap(ph)
        line = np.polyfit(pos, ph, 1) if len(ph) > 1 else np.array([0.0, ph[0]])
        if w and blocks: # (reported as one line from the frame's start: `left` and the fit)
            y = y*np.exp(-1j*np.polyval(line, np.arange(len(y))))
            return y, (float(line[1] - w*(self.lead or 0.0)), float(line[0] + w))
        return y*np.exp(-1j*np.polyval(line, np.arange(len(y)))), (float(line[1]), float(line[0]))

    def step(self, x, st, meta):
        out = []
        if self._start:
            self._start = False
            if len(st.held): # A frame cut short: out as it came
                out.append(st.held)
            anchor(meta, self, meta.pos, len(st.held))
            st.held, st.i = np.zeros(0, np.complex128), 0
            st.k = st.k + 1 if self.number is None else self.number
            self.number = None
        x = np.asarray(x, dtype=np.complex128)
        if self.data is None or not self.pilots:
            out.append(x)
        else:
            while True:
                f = self.layout.frame(st.k, self.data)
                need = f.total - st.i
                if need > 0:
                    st.held = np.concatenate((st.held, x[:need]))
                    st.i += min(len(x), need)
                    if st.i >= f.total:
                        y, line = self._fit(st.held, f.blocks)
                        out.append(y)
                        st.held = np.zeros(0, np.complex128)
                        meta.stream.est[self.name] = {"phase": line[0], "rate": line[1]}
                    elif meta.flush:
                        out.append(st.held)
                        st.held = np.zeros(0, np.complex128)
                x = x[max(need, 0):]
                if not self.repeat or st.i < f.total:
                    break
                st.i, st.k = 0, st.k + 1
                if not len(x):
                    break
            if len(x): # Past the frame: out unchanged (the pilot remover drops it)
                out.append(x)
                st.i += len(x)
        return np.concatenate(out).astype(np.complex64) if out else np.zeros(0, np.complex64)
