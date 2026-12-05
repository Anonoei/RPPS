"""Multi-antenna synchronization: each transmit port's channel from orthogonal known symbols, and the linear detectors
that take it off (rpps.base, Several channels)"""
from types import SimpleNamespace

import numpy as np

from ..base import Stage
from ..errors import ConfigError, StreamError
from .pilots import PilotEqualizer, _Wiener, turn_of
from . import settings

def _two(samples):
    """A block as (n, channels), and whether it came 1-D"""
    x = np.asarray(samples, np.complex64)
    return (x[:, None], True) if x.ndim == 1 else (x, False)

def _inverse(G):
    """Inverses of Hermitian positive definite (n, L, L): the 2 x 2 written out, several times faster"""
    if G.shape[1] != 2:
        return np.linalg.inv(G)
    a, b, c, d = G[:, 0, 0].real, G[:, 0, 1], G[:, 1, 0], G[:, 1, 1].real
    det = a*d - (b.real**2 + b.imag**2)
    A = np.empty_like(G)
    A[:, 0, 0], A[:, 0, 1], A[:, 1, 0], A[:, 1, 1] = d, -b, -c, a
    return A/np.maximum(det, 1e-300)[:, None, None]

class PortEstimator(Stage):
    """The channel from every transmit port to every receive antenna, from the known cells of one resource map per port:
    OFDM carrier values (n, R) in (n_fft per symbol; 1-D: one antenna), the same values out with the channel beside
    them, Data.csi (n, R, P). Nothing is equalized: `rp.sync.SpatialEqualizer` or a detector of rpps.symbol follows,
    after `rp.symbol.Carriers` has picked the data cells

        grid = rx + rp.PerChannel(rp.wave.OFDMRx(**m.timing())) + rp.sync.PortEstimator(maps)      # maps: one per port
        layers = grid / rp.symbol.Carriers(maps[0]) + rp.sync.SpatialEqualizer("mmse", noise=n0)
        syms = layers / rp.symbol.Layers("round_robin")

    The maps (`rp.symbol.load_map(name, port=p)`, one definition with a "port" parameter, or a list) share the time
    structure and the data cells; a port's known cells are the other ports' null cells (time or frequency orthogonal), or
    shared cells whose values are orthogonal over the training symbols (a cover code). On every carrier the observations
    are solved by least squares for the ports that send there; ports that the observations cannot tell apart there are
    left to their neighbours. Across carriers each port's channel is the minimum mean square error estimate for echoes
    over `span` samples at `snr` dB (as `rp.sync.PilotEqualizer`).

    Block estimation, by what the maps hold:

    **Training** (training cells): the training symbols in a row give the channel, held until training comes again;
    symbols ahead of the first wait for it (before any: the channel is 0, which a detector erases). In the symbols after,
    the pilot cells give the common phase and its slope across the carriers (one oscillator and clock for all antennas),
    which turn the channel.

    **Pilots only:** windows of `block` symbols (default: the pilots' period), each solved by itself and placed at its
    centre; a symbol's channel is interpolated between the windows around it, so a window is given once the next is in
    (`interpolate=False`: each window's own symbols have its channel).
    No phase is followed: a carrier offset must be small over a window.

    Symbol 0 is the first the stage sees. Estimates in stream.est[name]: symbols, phase, slope."""
    CSI = True

    def __init__(self, maps, span=None, snr=25.0, neighbors=16, block=None, name="ports", interpolate=True, **params):
        from ..symbol.resource import load_map
        if isinstance(maps, (str, dict)):
            raise ConfigError("PortEstimator: a list of resource maps, one per transmit port")
        self.maps = tuple(load_map(m, **params) for m in maps)
        m = self.map = self.maps[0]
        self.P, self.name = len(self.maps), name
        T = m.cycle_end
        for o in self.maps[1:]:
            if (o.n_fft, o.cycle_end) != (m.n_fft, T) or not np.array_equal(o.active, m.active) or any(
                    not np.array_equal(o.symbol(l).data, m.symbol(l).data) for l in range(T)):
                raise ConfigError("PortEstimator: the ports' maps share the carriers, the time structure and the data cells")
        for p, o in enumerate(self.maps):
            if not any(len(o.symbol(l).pilots) for l in range(T)):
                raise ConfigError(f"PortEstimator: port {p}'s map holds no pilot or training cells")
        self.training = any(o.has_training() for o in self.maps)
        if span is None:
            known = [m.active[o.symbol(l).training if self.training else o.symbol(l).pilots] for o in self.maps[:1] for l in range(T)]
            union = np.unique(np.concatenate(known))
            gap = float(np.median(np.diff(union))) if len(union) > 1 else float(m.n_fft)
            width = min(1.25*m.cp, 0.65*m.n_fft/gap)
            early = -min(m.cp/4, width/4)
            span = (early, early + width)
        self.span = (float(span[0]), float(span[1]))
        self.wiener = _Wiener(m.n_fft, self.span, snr, neighbors, turn_of(m))
        self.block = int(block) if block else max(o.pattern_period() for o in self.maps)
        self.interpolate = bool(interpolate)
        self._kept = {} # (places in the maps' cycle -> `_known`)
        self._where = {} # (places -> `_sends`)

    def __str__(self):
        return f"PortEstimator({self.map.name}, {self.P} ports)"

    def new_state(self, meta):
        return SimpleNamespace(rest=None, l=0, held=[], sums=None, H=None, phase=0.0, slope=0.0, win=[], prev=None, w=0)

    # ---- one symbol's known cells, and least squares

    def _sent(self, l):
        """(P, active carriers): what each port is known to send in symbol l (0 where it sends nothing known)"""
        return np.stack([o.symbol(l).values for o in self.maps])

    def _training(self, l):
        return any(len(o.symbol(l).training) for o in self.maps)

    def _add(self, sums, y, l):
        """Symbol l (active carriers, R) into the normal equations of every carrier"""
        x = self._sent(l).T # (K, P)
        if sums is None:
            K, R = len(x), y.shape[1]
            sums = (np.zeros((K, self.P, self.P), np.complex128), np.zeros((K, self.P, R), np.complex128))
        sums[0][...] += np.conj(x)[:, :, None]*x[:, None, :]
        sums[1][...] += np.conj(x)[:, :, None]*y[:, None, :]
        return sums

    def _solve(self, sums, old=None):
        """The channel (active carriers, R, P) from the normal equations; old: for a port nothing says anything of"""
        G, b = sums
        K, P, R = b.shape
        sends = np.real(np.einsum("kpp->kp", G)) > 0
        raw = np.zeros((K, P, R), np.complex128)
        solved = np.zeros((K, P), bool)
        codes = sends.astype(np.int64) @ (1 << np.arange(P)) # (the ports each carrier hears, one number)
        for code in np.unique(codes):
            ports = np.flatnonzero((code >> np.arange(P)) & 1)
            if not len(ports):
                continue
            at = np.flatnonzero(codes == code)
            if len(ports) == 1: # (one port: the carriers' own least squares)
                g = G[at, ports[0], ports[0]].real
                keep = g > 0
                at, g = at[keep], g[keep]
                raw[at, ports[0]] = b[at, ports[0]]/g[:, None]
                solved[at, ports[0]] = True
                continue
            A = G[np.ix_(at, ports, ports)]
            ev = np.linalg.eigvalsh(A)
            at, A = at[ev[:, 0] > settings.spatial.RANK*ev[:, -1]], A[ev[:, 0] > settings.spatial.RANK*ev[:, -1]]
            if len(at):
                raw[np.ix_(at, ports)] = np.linalg.solve(A, b[np.ix_(at, ports)])
                solved[np.ix_(at, ports)] = True
        H = np.zeros((K, R, P), np.complex128) if old is None else old.copy()
        active = self.map.active
        for p in range(P):
            have = solved[:, p]
            if have.any():
                H[:, :, p] = self.wiener(active[have], raw[have, p].T, active).T
        return H

    # ---- training

    def _train(self, st, y, l, out):
        if self._training(l):
            st.sums = self._add(st.sums, y[self.map.bins], l)
            st.held.append((l, y, True))
            return
        if st.sums is not None:
            self._channel(st, out)
        if st.H is None:
            st.held.append((l, y, False))
        else:
            self._follow(st, y, l, out)

    def _channel(self, st, out):
        st.H = self._solve(st.sums, st.H)
        st.sums = None
        st.phase = st.slope = 0.0
        held, st.held = st.held, []
        for l, y, training in held:
            if training:
                out.append((y, st.H))
            else:
                self._follow(st, y, l, out)

    def _follow(self, st, y, l, out):
        if st.H is None:
            out.append((y, None))
            return
        m = self.map
        x = self._sent(l)
        p = np.flatnonzero((x != 0).any(axis=0))
        if len(p):
            k = m.active[p]
            expect = np.einsum("krp,pk->kr", st.H[p], x[:, p])
            r = np.sum(y[m.bins[p]]*np.conj(expect), axis=1)*np.exp(-1j*(st.phase + st.slope*k))
            a, b = PilotEqualizer._fit(r, k)
            st.phase, st.slope = float(np.angle(np.exp(1j*(st.phase + a)))), st.slope + b
        turn = np.exp(1j*(st.phase + st.slope*m.active))
        out.append((y, st.H*turn[:, None, None]))

    # ---- pilots only

    def _window(self, st, last, out):
        """The window in hand solved: the one before it, whose neighbours are both known now, goes out"""
        sums = None
        for l, y in st.win:
            if any(len(o.symbol(l).pilots) for o in self.maps): # (a symbol with no known cell adds nothing)
                sums = self._add(sums, y[self.map.bins], l)
        if sums is None and st.win: # (no known cell in the window: what the one before had, or nothing)
            H = np.zeros((len(self.map.active), st.win[0][1].shape[1], self.P), np.complex128) if st.prev is None else st.prev[1]
            new = (st.win, H)
        else:
            new = (st.win, self._solve(sums, None if st.prev is None else st.prev[1])) if st.win else None
        st.win = []
        if not self.interpolate: # (no neighbour is waited for: a window goes out as it is solved, so a restart loses none)
            if new is not None:
                out.extend((y, new[1]) for _, y in new[0])
                st.H, st.prev = new[1], new
            return
        if st.prev is not None:
            symbols, H = st.prev
            before = H if st.H is None else st.H
            after = H if new is None else new[1]
            n = self.block
            for j, (l, y) in enumerate(symbols):
                t = (j - (n - 1)/2)/n
                out.append((y, H if not self.interpolate else H + t*(H - before) if t < 0 else H + t*(after - H)))
            st.H = H
        st.prev = new
        if last and st.prev is not None:
            self._window(st, True, out)

    def _known(self, places):
        """For a window of symbols at these places of the maps' cycle: which of them hold known cells, what each port sends
        in those (symbols, P, K) and their normal matrices (None, None when none does). The same every cycle: kept"""
        got = self._kept.get(places)
        if got is None:
            at = [i for i, l in enumerate(places) if any(len(o.symbol(l).pilots) for o in self.maps)]
            x = G = None
            if at:
                x = np.stack([self._sent(places[i]) for i in at])
                G = np.einsum("lpk,lqk->kpq", np.conj(x), x)
            if len(self._kept) >= 1024:
                self._kept.clear()
            got = self._kept[places] = (at, x, G)
        return got

    def _sends(self, places, x):
        """[(symbol, port, carriers)] where the first of a group of windows' known cells are, kept for its places in the
        maps' cycle with those of any window of the same normal matrices (the same cells: |x| agrees)"""
        got = self._where.get(places)
        if got is None:
            if len(self._where) >= 1024:
                self._where.clear()
            used = (x != 0).any(axis=0) # (symbols, P, K)
            got = self._where[places] = [(l, p, np.flatnonzero(used[l, p])) for l in range(used.shape[0])
                                         for p in range(self.P) if used[l, p].any()]
        return got

    def _together(self, places, x, y, G, old=None):
        """The channels (W, active carriers, R, P) of W windows of one set of normal matrices G, in one solve: the windows
        stacked as further antennas. x (W, symbols, P, K): what was sent, y (W, symbols, K, R): what came; places: the
        first window's; old: the channel before, for a port nothing says anything of"""
        W, R = len(y), y.shape[-1]
        # sum_l conj(x[w, l, p, k]) y[w, l, k, r], over the known cells alone: a port sends in few of them
        rhs = np.zeros((len(G), self.P, W, R), np.complex128)
        for l, p, k in self._sends(places, x):
            rhs[k, p] += np.conj(x[:, l, p, k] if k.ndim == 0 else x[:, l, p][:, k]).T[:, :, None] \
                * y[:, l][:, k].transpose(1, 0, 2)
        H = self._solve((G, rhs.reshape(len(G), self.P, W*R)), None if old is None else np.tile(old, (1, W, 1)))
        return np.moveaxis(H.reshape(len(H), W, R, self.P), 1, 0)

    def estimate(self, grid, first):
        """Whole windows at once, each by itself (pilots only, not interpolated): grid (W, block, n_fft, R), the symbols of
        each, first: its first symbol's number. The channels (W, active carriers, R, P), one for all of a window's symbols:
        what `step` gives each of them on the map's bins"""
        if self.training or self.interpolate:
            raise ConfigError("PortEstimator.estimate: windows of pilots by themselves (interpolate=False)")
        W, block, _, R = grid.shape
        if block != self.block:
            raise ValueError(f"PortEstimator.estimate: windows of {self.block} symbols, not {block}")
        T = self.map.cycle_end
        bins = np.asarray(self.map.bins)
        phase, which = np.unique(np.asarray(first) % T, return_inverse=True)
        groups = {} # normal matrices -> [(windows, their place in the cycle)]
        for i, l in enumerate(phase.tolist()):
            places = tuple((l + j) % T for j in range(block))
            at, x, G = self._known(places)
            if x is None:
                raise ValueError(f"PortEstimator.estimate: no known cell in the window at symbol {l}")
            groups.setdefault(G.tobytes(), []).append((np.flatnonzero(which == i), places, at, x, G))
        H = np.zeros((W, len(self.map.active), R, self.P), np.complex64)
        for group in groups.values():
            rows = np.concatenate([g[0] for g in group])
            x = np.concatenate([np.broadcast_to(g[3], (len(g[0]), *g[3].shape)) for g in group])
            y = np.concatenate([grid[g[0][:, None, None], np.asarray(g[2])[None, :, None], bins[None, None, :]]
                                for g in group])
            H[rows] = self._together(group[0][1], x, y, group[0][4])
        return H

    def _windows(self, st, wins, out):
        """Whole windows [[(l, symbol)]] that hold their own (not interpolated), those whose known cells carry the same
        power together: one set of normal matrices, so one solve with the windows stacked as further antennas"""
        bins = self.map.bins
        known = []
        for w in wins:
            at, x, G = self._known(tuple(l % self.map.cycle_end for l, _ in w))
            known.append(None if x is None else (x, np.stack([w[i][1] for i in at])[:, bins], G,
                                                 tuple(l % self.map.cycle_end for l, _ in w)))
        i = 0
        while i < len(wins):
            j = i + 1
            if known[i] is None: # (what the one before had, or nothing)
                R = wins[i][0][1].shape[1]
                H = np.zeros((len(self.map.active), R, self.P), np.complex128) if st.prev is None else st.prev[1]
                solved = [H]
            else:
                G = known[i][2]
                while j < len(wins) and known[j] is not None and np.array_equal(known[j][2], G):
                    j += 1
                x = np.stack([k[0] for k in known[i:j]]) # (W, symbols, P, K)
                y = np.stack([k[1] for k in known[i:j]]) # (W, symbols, K, R)
                old = None if st.prev is None else st.prev[1]
                solved = list(self._together(known[i][3], x, y, G, old))
            for w, H in zip(wins[i:j], solved):
                out.extend((s, H) for _, s in w)
                st.H, st.prev = H, (w, H)
            i = j

    def step(self, samples, st, meta):
        n = self.map.n_fft
        x, flat = _two(samples)
        if st.rest is not None:
            x = np.concatenate((st.rest, x))
        count = len(x)//n
        st.rest = x[count*n:]
        R = x.shape[1]
        out, wins = [], []
        for y in x[:count*n].reshape(count, n, R):
            if self.training:
                self._train(st, y, st.l, out)
            else:
                st.win.append((st.l, y))
                if len(st.win) == self.block:
                    if self.interpolate:
                        self._window(st, False, out)
                    else:
                        wins.append(st.win)
                        st.win = []
            st.l += 1
        if wins:
            self._windows(st, wins, out)
        if meta.flush:
            if self.training:
                if st.sums is not None:
                    self._channel(st, out)
                held, st.held = st.held, []
                for l, y, _ in held:
                    out.append((y, None))
            else:
                self._window(st, True, out)
        y = np.zeros((len(out)*n, R), np.complex64)
        H = np.zeros((len(out)*n, R, self.P), np.complex64)
        if out:
            y[:] = np.concatenate([row for row, _ in out])
            i = 0
            while i < len(out): # the symbols that share an estimate (a window that holds its own) at once
                h, j = out[i][1], i + 1
                while j < len(out) and out[j][1] is h:
                    j += 1
                if h is not None:
                    H.reshape(len(out), n, R, self.P)[i:j, self.map.bins] = h
                i = j
        if out:
            meta.stream.est[self.name] = {"symbols": st.l, "phase": st.phase, "slope": st.slope}
        meta.csi = H
        return y[:, 0] if flat else y

class PortSubset(Stage):
    """The first `ports` of a channel estimate (Data.csi), for a code of fewer ports than it was made for"""
    BATCH = "moves" # (rpps.profile.batch)
    CSI = True
    CONTROLS = {"ports": "live"} # a cell's port count a header says

    def __init__(self, ports):
        self.ports = int(ports)
        if self.ports < 1:
            raise ConfigError("PortSubset: one port or more")

    def control(self, ports=None):
        if ports is not None:
            if int(ports) < 1:
                raise ConfigError("PortSubset: one port or more")
            self.ports = int(ports)

    def batch_form(self):
        """For rpps.profile.batch: what of it decides the shape of what it gives"""
        return self.ports

    def __str__(self):
        return f"PortSubset({self.ports})"

    def step(self, x, st, meta):
        if meta.csi is not None:
            if meta.csi.shape[-1] < self.ports:
                raise ConfigError(f"PortSubset: {self.ports} ports of an estimate for {meta.csi.shape[-1]}")
            meta.csi = meta.csi[..., :self.ports]
        return x


class PortTraining(Stage):
    """The channel from each transmit port to each receive antenna over frames of single-carrier symbols, from one
    known-symbol layout per port (rpps.symbol.layout): symbols (n, R) in (1-D: one antenna), the same out with the
    channel beside them, Data.csi (n, R, P). For a channel flat over the signal's band and still over a frame

        L = [rp.symbol.Layout([rp.symbol.Run(0, a)], data=480), rp.symbol.Layout([rp.symbol.Run(0, b)], data=480)]
        data = (rx + rp.sync.PortTraining(L)) / rp.symbol.Pilots(L[0], repeat=True)
        layers = data + rp.sync.SpatialEqualizer("zf")

    The ports' layouts mark the same positions as known, and what they hold there is independent between ports: one
    silent while another trains (value 0), or orthogonal sequences. Per frame, least squares over all its known symbols;
    the whole frame is held until it is in. Frames follow one another from the stream's first symbol (a frame sync starts
    the stream there). A flushed partial frame uses the known symbols it has, if they tell the ports apart, else a channel
    of 0. data: data symbols a frame, if the layouts don't say. Estimates in stream.est[name]: frames."""
    CSI = True

    def __init__(self, layouts, data=None, name="port_training"):
        from ..symbol.layout import load_layout
        self.layouts = tuple(load_layout(l) for l in layouts)
        self.data, self.name, self.P = data, name, len(self.layouts)
        self.frame(0)

    def __str__(self):
        return f"PortTraining({self.P} ports)"

    def frame(self, k):
        """(known positions, the ports' values there (known, P)) of frame k"""
        frames = [l.frame(k, self.data) for l in self.layouts]
        if any(f.total != frames[0].total or not np.array_equal(f.known, frames[0].known) for f in frames):
            raise ConfigError("PortTraining: the ports' layouts mark the same positions as known")
        at = np.flatnonzero(frames[0].known)
        X = np.stack([f.values[at] for f in frames], axis=1)
        if np.linalg.matrix_rank(X) < self.P:
            raise ConfigError("PortTraining: the ports' known symbols don't tell them apart")
        return frames[0].total, at, X

    def new_state(self, meta):
        return SimpleNamespace(held=None, k=0)

    def step(self, samples, st, meta):
        x, flat = _two(samples)
        if st.held is not None:
            x = np.concatenate((st.held, x))
        R = x.shape[1]
        out, H, i = [x[:0]], [np.zeros((0, R, self.P), np.complex64)], 0
        while i < len(x):
            total, at, X = self.frame(st.k)
            if len(x) - i < total and not meta.flush:
                break
            y = x[i:i + total]
            have = at < len(y)
            h = np.zeros((R, self.P), np.complex64)
            if np.linalg.matrix_rank(X[have]) == self.P:
                h = np.linalg.lstsq(X[have], y[at[have]], rcond=None)[0].T.astype(np.complex64)
            out.append(y)
            H.append(np.broadcast_to(h, (len(y), R, self.P)))
            i += len(y)
            st.k += 1
        st.held = x[i:]
        meta.stream.est[self.name] = {"frames": st.k}
        meta.csi = np.concatenate(H)
        y = np.concatenate(out)
        return y[:, 0] if flat else y

class SpatialEqualizer(Stage):
    """Linear detection with the channel known (Data.csi, (n, R, L)): received (n, R) -> the L layers (n, L), 1-D for
    one, each symbol with its reliability (Data.weights: the receive noise variance over the weight is its noise)

        layers = rx + rp.sync.SpatialEqualizer("mmse", noise=n0)

    method:
        "mrc"   maximum ratio combining, one layer: h^H y / |h|^2, weight |h|^2
        "zf"    zero forcing (H^H H)^-1 H^H y; weight 1 / [(H^H H)^-1]_ll. Needs R >= L; diversity order R - L + 1
        "mmse"  (H^H H + noise I)^-1 H^H y, each layer scaled to be unbiased; its weight counts the other layers' leakage
                in the noise

    noise: E|n|^2 on one receive antenna, for unit-power layers (mmse needs it). An item whose channel can't be inverted
    gets a weight near 0: erased. Symbols come out the transmitted ones plus noise, for `rp.symbol.Layers` and the
    constellation's demapper."""
    CSI = True
    WEIGHTS = True
    METHODS = ("mrc", "zf", "mmse")

    def __init__(self, method="mmse", noise=None):
        if method not in self.METHODS:
            raise ValueError(f"SpatialEqualizer: method is one of {self.METHODS}, not {method!r}")
        if method == "mmse" and (noise is None or noise <= 0):
            raise ValueError("SpatialEqualizer: mmse needs the noise variance (noise > 0)")
        self.method, self.noise = method, None if noise is None else float(noise)

    def __str__(self):
        return f"SpatialEqualizer({self.method})"

    def step(self, samples, st, meta):
        x, _ = _two(samples)
        H = meta.csi
        meta.csi = None # (taken off)
        if H is None:
            if len(x):
                raise StreamError(f"{self}: needs the channel of each item, Data.csi (rp.sync.PortEstimator, PortTraining)")
            meta.weights = None
            return x[:0, 0]
        if H.ndim != 3 or H.shape[:2] != x.shape:
            raise StreamError(f"{self}: the channel is (n, {x.shape[1]} receive, layers), not {H.shape} for {x.shape}")
        L = H.shape[2]
        if self.method == "mrc" and L != 1:
            raise StreamError(f"{self}: one layer, the channel has {L} (use zf or mmse)")
        if self.method != "mmse" and L > x.shape[1]:
            raise StreamError(f"{self}: {L} layers need as many receive channels, not {x.shape[1]}")
        H = H.astype(np.complex128)
        Hh = np.conj(H).swapaxes(1, 2)
        z = (Hh @ x[:, :, None])[:, :, 0]
        G = Hh @ H
        load = self.noise if self.method == "mmse" else 0.0
        G[:, np.arange(L), np.arange(L)] += load
        if L == 1:
            A = 1/np.maximum(G.real, 1e-30)
        else:
            trace = np.einsum("nll->n", G).real
            G[:, np.arange(L), np.arange(L)] += (1e-10*trace + 1e-30)[:, None] # (a singular channel: weights near 0)
            A = _inverse(G)
        s = (A @ z[:, :, None])[:, :, 0] if L > 1 else A[:, :, 0]*z
        diag = np.maximum(np.einsum("nll->nl", A).real, 1e-30)
        if self.method == "mmse":
            bias = np.clip(1 - load*diag, 0.0, 1.0)
            s = s/np.maximum(bias, 1e-12)
            w = bias/diag
        else:
            w = 1/diag
        if L == 1:
            s, w = s[:, 0], w[:, 0]
        meta.weights = w.astype(np.float32)
        return s.astype(np.complex64)
