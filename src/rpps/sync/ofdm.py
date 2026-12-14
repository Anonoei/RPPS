"""OFDM synchronization: symbol timing and fractional carrier frequency from the cyclic prefix (van de Beek, Sandell &
Borjesson 1997; `CPSync`), the whole-carrier offset and the pilot pattern's phase from a resource map's known cells
(`PilotAlign`), frames found by a known symbol (`OFDMFrameSync`; in a whole capture, over identities and carrier
offsets: `find_symbol`) or by a word sent on some carriers (`OFDMWordSync`)"""
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from ..base import Stage
from ..base.control import anchor
from . import track
from ..math.fft import fft, ifft


class CPSync(Stage):
    """OFDM symbols found by their cyclic prefix: samples in, the same samples out from the start of a symbol (its prefix),
    whole symbols of n_fft + n_cp, with the fractional carrier frequency offset taken off. wave.OFDMRx follows it

        carriers = samples + rp.sync.CPSync(64, 16) + rp.wave.OFDMRx(64, 16)

    First class (rpps.sync): block estimation over windows at absolute stream positions, `window` seconds
    (at least `min_symbols` OFDM symbols). In a window, the correlation of every sample with the one n_fft later, summed over
    a prefix's length and folded over the window's symbols, peaks where the prefixes start: gamma(t) = sum r[k] r*[k + N]
    over the prefix at t. The ML metric |gamma(t)| - rho * energy(t)/2 (rho = snr/(snr + 1)) takes the timing; the angle of
    gamma there is the carrier frequency, -angle/(2 pi) of a subcarrier spacing (|offset| under half a spacing: an integer
    offset is for the pilots or a preamble). Both are tracked across windows (rpps.sync.track): timing modulo a symbol, so a
    clock some ppm off is followed, the output keeping whole symbols by dropping or repeating one prefix sample when the
    tracked start moves by one; the frequency taken off is a phase line evaluated per sample. A window whose peak is weaker
    than `gate` (|gamma| against the prefix's energy: 1 for a clean signal, about 1/sqrt(symbols) on noise) is skipped and the
    loops coast: the gate is on the metric against what noise gives (|gamma| / energy times sqrt(symbols * prefix): about 1
    on noise, and its peak over the L candidate starts about sqrt(2 ln L)), so it holds for any window length.
    Estimates in stream.est[name]: timing (samples into a symbol), cfo (subcarrier spacings), metric, latency.
    """
    CONTROLS = {}
    ACQUIRE = 4 # Windows the loops run wide while they pull in

    def __init__(self, n_fft=64, n_cp=16, window=1e-3, min_symbols=16, snr=10.0, bw=0.25, gate=4.0, name="ofdm"):
        self.N, self.cp = int(n_fft), int(n_cp)
        self.window, self.min_symbols, self.rho = window, int(min_symbols), snr/(snr + 1.0)
        self.bw, self.gate, self.name = bw, gate, name

    def __str__(self):
        return f"CPSync({self.N}, {self.cp})"

    def new_state(self, meta):
        return SimpleNamespace(buf=np.zeros(0, np.complex64), base=None, k=None, W=None, t=track.new(), f=track.new(),
                               next=None, phase=0.0, metric=0.0)

    def _estimate(self, seg, a0):
        """(timing modulo L at absolute position a0's frame, frequency in subcarrier spacings, metric) of a window"""
        N, cp = self.N, self.cp
        L = N + cp
        x = seg.astype(np.complex128)
        c = x[:-N]*np.conj(x[N:]) # r[k] r*[k + N]
        e = 0.5*(np.abs(x[:-N])**2 + np.abs(x[N:])**2)
        cs, es = np.concatenate(([0], np.cumsum(c))), np.concatenate(([0], np.cumsum(e)))
        g, en = cs[cp:] - cs[:-cp], es[cp:] - es[:-cp] # sums over a prefix's length, from every start
        n = len(g)//L
        if n < 1:
            return None
        G, E = g[:n*L].reshape(n, L).sum(axis=0), en[:n*L].reshape(n, L).sum(axis=0) # folded over the window's symbols
        m = np.abs(G) - self.rho*E
        th = int(np.argmax(m))
        metric = float(np.abs(G[th])/max(E[th], 1e-30))
        z = metric*np.sqrt(n*cp) - np.sqrt(2*np.log(L)) # over what noise's best candidate reaches
        return (a0 + th) % L, float(-np.angle(G[th])/(2*np.pi)), metric, z

    def step(self, x, st, meta):
        N, cp = self.N, self.cp
        L = N + cp
        W = max(int(round(self.window*meta.Fs)), self.min_symbols*L)
        out = []
        for a0, b, seg in track.windows(st, x, meta, W):
            c = (a0 + b)/2
            est = self._estimate(seg, a0) if len(seg) >= 2*L else None
            if est is not None:
                th, eps, st.metric, z = est
                if z >= self.gate:
                    bw = self.bw if st.t.windows >= self.ACQUIRE else max(self.bw, 0.6)
                    track.update(st.t, th, c, L, bw)
                    track.update(st.f, eps, c, 1.0, bw)
                else:
                    track.miss(st.t, c)
                    track.miss(st.f, c)
            if st.t.started:
                out.append(self._symbols(st, b, L))
        keep = st.k*st.W if st.next is None else min(st.k*st.W, st.next - 1) # (the next symbol may start a sample earlier)
        track.keep(st, keep)
        meta.stream.est[self.name] = dict(timing=st.t.value % L if st.t.started else None,
                                          cfo=float(track.at(st.f, st.base)) if st.f.started else None,
                                          metric=st.metric, latency=st.W/meta.Fs)
        return np.concatenate(out).astype(np.complex64) if out else np.zeros(0, np.complex64)

    def _symbols(self, st, upto, L):
        """Whole symbols whose start is before `upto` and whose samples are all held, frequency taken off"""
        end = st.base + len(st.buf)
        if st.next is None: # The first symbol start at or after what is held
            th = track.at(st.t, st.base) % L
            st.next = st.base + int(round((th - st.base) % L))
        out = []
        while st.next < upto and st.next + L <= end:
            th = track.at(st.t, st.next) % L # Where the tracked timing puts this symbol's start (modulo a symbol)
            d = (th - st.next) % L
            d = d - L if d > L/2 else d
            # The clock moved by a sample: start one later or earlier (inside the prefix: nothing lost), not before
            # the stream's first sample
            if abs(d) >= 1 and st.next + int(np.sign(d)) >= st.base:
                st.next += int(np.sign(d))
                if st.next + L > end:
                    break
            f = track.at(st.f, st.next)/self.N # cycles a sample
            ph = st.phase + 2*np.pi*f*np.arange(L) # the phase taken off goes on from symbol to symbol (no jump)
            out.append(st.buf[st.next - st.base:st.next - st.base + L]*np.exp(-1j*ph))
            st.phase = float((st.phase + 2*np.pi*f*L) % (2*np.pi))
            st.next += L
        return np.concatenate(out) if out else np.zeros(0, np.complex64)


def cp_modes(x, modes, symbols=32):
    """Which OFDM mode a block of samples is in, by its cyclic prefix: modes [(n_fft, n_cp), ...] tried over `symbols`
    symbols of each (fewer when the block is short). Gives (the best mode, {mode: metric}), the metric `CPSync`'s: the
    prefixes' correlation over what noise reaches (above about 3: found)

        (n_fft, n_cp), scores = rp.sync.cp_modes(samples, [(2048, 64), (2048, 128), (8192, 256)])"""
    x = np.asarray(x)
    scores = {}
    for n_fft, n_cp in modes:
        stage = CPSync(n_fft, n_cp, min_symbols=symbols)
        seg = x[:symbols*(n_fft + n_cp) + n_fft]
        est = stage._estimate(seg, 0) if len(seg) >= 2*(n_fft + n_cp) else None
        scores[(n_fft, n_cp)] = 0.0 if est is None else float(est[3])
    if not scores:
        raise ValueError("cp_modes: no mode to try")
    return max(scores, key=scores.get), scores


class SymbolHit(NamedTuple):
    """`find_symbol`'s: params (the identities it was found with), offset (Hz: where the map's centre is, from the
    capture's), start (s: where the symbol's prefix starts, in the first `period` when folded), score (its correlation
    peak over the median one)"""
    params: dict
    offset: float
    start: float
    score: float

def find_symbol(x, Fs, map, spacing, offsets, ids=None, period=None, symbol=None, **params):
    """Where a resource map's known symbol is in a capture, and with which identities: a cell search. LTE's primary
    sync, every 5 ms, which of three:

        hits = rp.sync.find_symbol(x, Fs, "lte/sync", 15e3, offsets, ids={"n_id2": range(3)}, period=5e-3,
                                   part="primary")

    x at Fs [Hz] (over the map's rate, n_fft x `spacing` [Hz]); map: a definition's name (rp.symbol.load_map), params
    its parameters; ids: {parameter: values}, every combination tried; offsets [Hz]: where the map's centre may be,
    from x's (a grid finer than a subcarrier's quarter: a symbol's correlation falls off over a fraction of one).
    symbol: the symbol of the map looked for (default: `OFDMFrameSync`'s, the one with the most known cells).
    The capture is transformed once; at each offset its map-wide band is cut out at the map's rate, and the symbol's
    waveform correlated at every start, against the samples' own energy there (a burst's edge does not stand out).
    period [s]: how often the symbol comes, the correlation folded (averaged) on it, so each repetition adds; none: the
    whole capture at once. Returns [SymbolHit] best first, one for each (identities, offset). Noise gives a score of
    about 3 to 5 folded over a few periods (the peak of many draws over their median), more unfolded"""
    from itertools import product
    from ..symbol.resource import load_map
    x = np.asarray(x, np.complex128)
    n, Fs = len(x), float(Fs)
    ids = dict(ids or {})
    combos = [dict(zip(ids, v)) for v in product(*ids.values())] or [{}]
    refs = []
    for c in combos:
        m = load_map(map, **params, **c)
        l = symbol if symbol is not None else max(range(m.frame or 1),
                                                    key=lambda j: (len(m.symbol(j).training), len(m.symbol(j).pilots), -j))
        refs.append((c, m.waveform(l).astype(np.complex128)))
    N = load_map(map, **params, **combos[0]).n_fft
    rate = N*float(spacing)
    if rate > Fs:
        raise ValueError(f"find_symbol: x at {Fs:g} S/s is under the map's {rate:g}")
    M = int(round(n*rate/Fs))
    F = M*Fs/n # (the rate cut to: the map's within a part in M)
    X = fft(x)
    off = (np.fft.fftfreq(M)*M).astype(np.int64)
    L = max(len(r) for _, r in refs)
    size = 1 << int(np.ceil(np.log2(M + L)))
    R = [np.conj(fft(r, size)) for _, r in refs]
    P = int(round(period*F)) if period else 0
    out = []
    for f0 in np.asarray(offsets, float):
        k0 = int(round(f0*n/Fs))
        y = ifft(X[(k0 + off) % n])*(M/n)
        y *= np.exp(-2j*np.pi*(f0 - k0*Fs/n)/F*np.arange(M))
        Y = fft(y, size)
        e = np.cumsum(np.r_[0.0, np.abs(y)**2])
        for (c, r), Rk in zip(refs, R):
            Lr = len(r)
            if M < Lr + 1:
                continue
            q = np.abs(ifft(Y*Rk)[:M - Lr + 1])**2/np.maximum(e[Lr:] - e[:-Lr], 1e-30)
            if P and len(q) >= 2*P:
                q = q[:len(q)//P*P].reshape(-1, P).mean(axis=0)
            k = int(np.argmax(q))
            out.append(SymbolHit(c, float(f0), k/F, float(q[k]/max(np.median(q), 1e-30))))
    return sorted(out, key=lambda h: -h.score)

class PilotAlign(Stage):
    """The carrier offset of whole subcarriers, and which symbol of the pilot pattern comes first, from a resource map's
    pilot cells: n_fft carrier values per OFDM symbol in (after `CPSync`, which takes the fraction of a subcarrier, and
    `rp.wave.OFDMRx`), the same out with the carriers moved to their bins, from a symbol of pattern phase 0 on

        grid = samples + rp.sync.CPSync(2048, 64) + rp.wave.OFDMRx(2048, 64) + rp.sync.PilotAlign("dvbt/2k", shifts=20)

    Over the first `window` symbols, every shift of -`shifts` .. `shifts` subcarriers and every phase of the pattern
    (`ResourceMap.pattern_period`) is scored: the pilot cells a symbol and a later one both hold (one symbol later, and a
    pattern period later), each cell's pair times what was sent conjugated, add in phase at the right shift and phase
    whatever the channel. The score is those sums' power beyond what their terms would add out of phase; the metric is
    it over what it would be all in phase (1 clean, about 0 on noise), accepted from `gate`; else the next window is
    tried. Once found it is kept for the stream. The phase the offset turns each
    symbol by (its prefix's share) is taken off.

    Estimates in stream.est[name]: shift (subcarriers), phase (symbols into the pattern of the first received), metric.

    map: a resource map, or its name (`rpps.symbol.resource`)"""
    CONTROLS = {}

    def __init__(self, map, shifts=16, window=None, gate=0.3, name="pilot_align", **params):
        from ..symbol.resource import load_map
        m = self.map = load_map(map, **params)
        self.shifts, self.gate, self.name = int(shifts), float(gate), name
        self.period = m.pattern_period()
        self.window = int(window) if window else max(2*self.period + 2, 8)
        if self.window <= self.period:
            raise ValueError(f"PilotAlign: a window of more than the pattern's {self.period} symbols")
        self.lags = sorted({1, self.period})

    def __str__(self):
        return f"PilotAlign({self.map.name})"

    def new_state(self, meta):
        return SimpleNamespace(buf=np.zeros(0, np.complex64), pos=None, found=None, n=0, est={})

    def search(self, grid):
        """(shift, phase, metric) of the best candidate over a grid (symbols, n_fft)"""
        m, S, q = self.map, self.shifts, self.period
        N, W = m.n_fft, len(grid)
        shifts = np.arange(-S, S + 1)
        total = np.zeros((len(shifts), q))
        size = np.zeros((len(shifts), q))
        for p in range(q):
            for lag in self.lags:
                for l in range(W - lag):
                    a, b = m.symbol(p + l), m.symbol(p + l + lag)
                    _, i, j = np.intersect1d(a.pilots, b.pilots, assume_unique=True, return_indices=True)
                    if not len(i):
                        continue
                    cells = a.pilots[i]
                    known = np.conj(b.values[cells]*np.conj(a.values[cells]))
                    at = (m.active[cells][None, :] + shifts[:, None]) % N
                    z = grid[l + lag][at]*np.conj(grid[l][at])*known[None, :]
                    own = np.sum(np.abs(z)**2, axis=1) # what terms of random phases would add up to
                    total[:, p] += np.abs(z.sum(axis=1))**2 - own
                    size[:, p] += np.abs(z).sum(axis=1)**2 - own
        i, p = np.unravel_index(int(np.argmax(total)), total.shape)
        return int(shifts[i]), int(p), float(total[i, p]/max(size[i, p], 1e-30))

    def step(self, x, st, meta):
        m = self.map
        N = m.n_fft
        if st.pos is None:
            st.pos = meta.pos
        buf = np.concatenate((st.buf, np.asarray(x, np.complex64)))
        count = len(buf)//N
        grid, st.buf = buf[:count*N].reshape(count, N), buf[count*N:]
        if st.found is None:
            while len(grid) >= self.window or (meta.flush and len(grid) > self.period):
                shift, phase, metric = self.search(grid[:self.window])
                st.est = {"shift": shift, "phase": phase, "metric": metric}
                if metric >= self.gate:
                    skip = (-phase) % self.period
                    st.found = shift
                    st.n += skip
                    grid = grid[skip:]
                    st.est["found"] = True
                    anchor(meta, self, st.pos + st.n*N, 0)
                    break
                step = max(self.window//2, 1) # (half a window on: a signal starting late in this one is found in the
                st.n += step                  # next with its first symbols, not after them)
                grid = grid[step:]
            meta.stream.est[self.name] = dict(st.est)
            if st.found is None: # Held until a whole window is in
                st.buf = np.concatenate((grid.reshape(-1), st.buf))
                return np.zeros(0, np.complex64)
        if not len(grid):
            return np.zeros(0, np.complex64)
        s = st.found
        turn = np.exp(-2j*np.pi*s*m.cp*((st.n + np.arange(len(grid))) % N)/N)
        st.n += len(grid)
        return (np.roll(grid, -s, axis=1)*turn[:, None]).reshape(-1).astype(np.complex64)


class OFDMWordSync(Stage):
    """OFDM frames found by a word sent differentially in time on some carriers (a signalling channel's synchronizing
    word): carrier values, n_fft per OFDM symbol, in; the same out from the first symbol of a frame

        frames = grid + rp.sync.OFDMWordSync("isdbt/mode1", ["0011010111101110", "1100101000010001"], args=...)

    The carriers are the map's data cells (all of them say the same bit). A symbol's bit is the sign of the sum of each
    carrier's value times its value the symbol before conjugated (a bit 1 turns the phase by 180 degrees), normalized to
    -1 .. 1, so the channel cancels; no equalizer is needed. `words`: the word of each frame in turn (a repeating
    superframe), its first bit the change into symbol `at` of the frame. A frame start is looked for in each `frame`
    symbols of the stream in turn: the start whose frames, as many as there are words, best correlate with the words
    in order (from any of them), accepted from `gate` (1: clean; about 0 on noise). Output starts there (`start`
    "any"), or at the first frame of words[0] at or after it ("first": a superframe), and the lock is held for the
    stream. `where`: an expression the first frame read must also satisfy, over `b`, the bits (0 / 1, b[i] the change into
    symbol i) of `span` frames from it, and `values` (the frame number a signalling word carries, to start a longer
    frame): from the start found, the next ones that begin with the same word are tried until it holds. Block cuts do not
    change the output.
    Estimates in stream.est[name]: found, start (symbols into the stream), metric."""
    CONTROLS = {}

    def __init__(self, map, words, at=1, frame=None, gate=0.6, start="any", name="ofdm_word", where=None, span=1,
                 values=None, **params):
        from ..symbol.resource import load_map
        if start not in ("any", "first"):
            raise ValueError(f"OFDMWordSync: start is \"any\" or \"first\", not {start!r}")
        if where is not None and start != "first":
            raise ValueError("OFDMWordSync: `where` is tried on frames of words[0]: start \"first\"")
        self.start = start
        self.where, self.span, self.values = where, int(span), dict(values or {})
        m = self.map = load_map(map, **params)
        self.frame = int(frame or m.frame or 0)
        self.words = [1.0 - 2.0*np.array([int(b) for b in w]) for w in words]
        self.at, self.gate, self.name = int(at), float(gate), name
        used = [m.symbol(l).data for l in range(m.cycle_end)]
        self.bins = m.bins[np.unique(np.concatenate(used))]
        L = len(self.words[0]) if self.words else 0
        if not L or any(len(w) != L for w in self.words) or not len(self.bins) or self.at < 1 or self.frame < self.at + L:
            raise ValueError("OFDMWordSync: words of one length, in a frame from symbol 1 on, and data cells to carry them")

    def __str__(self):
        return f"OFDMWordSync({self.map.name})"

    def new_state(self, meta):
        return SimpleNamespace(buf=np.zeros(0, np.complex64), bits=np.zeros(0), last=None, pos=None, first=0, wait=None,
                               checked=False, found=False, est={"found": False})

    def _bits(self, grid, st):
        """Each symbol's change from the one before, -1 .. 1 (the stream's first: 0)"""
        y = grid[:, self.bins]
        before = np.concatenate((y[:1]*0 if st.last is None else st.last[None], y[:-1]))
        st.last = y[-1].copy()
        z = y*np.conj(before)
        return np.real(z.sum(axis=1))/np.maximum(np.abs(z).sum(axis=1), 1e-30)

    def _search(self, bits):
        """(start, metric) of the best of the first `frame` starts"""
        L, F, n = len(self.words[0]), self.frame, len(self.words)
        views = np.lib.stride_tricks.sliding_window_view(bits[self.at:], L)
        c = np.stack([views @ w/L for w in self.words]) # [word, start]
        score = np.stack([sum(c[(j + k) % n, k*F:k*F + F] for k in range(n))/n for j in range(n)]) # [first word, start]
        j, s = np.unravel_index(int(np.argmax(score)), score.shape)
        return int(s + (((-j) % n)*F if self.start == "first" else 0)), float(score[j, s])

    def _holds(self, soft):
        from .. import _config
        return bool(_config.evaluate(self.where, {**self.values, "b": [int(v < 0) for v in soft]}, f"{self.name} where"))

    def step(self, x, st, meta):
        N = self.map.n_fft
        if st.pos is None:
            st.pos = meta.pos
        new = np.asarray(x, np.complex64)
        st.buf = np.concatenate((st.buf, new))
        if not st.found:
            have = len(st.buf)//N
            if have > len(st.bits):
                grid = st.buf[len(st.bits)*N:have*N].reshape(-1, N)
                st.bits = np.concatenate((st.bits, self._bits(grid, st)))
            F = self.frame
            need = len(self.words)*F + self.at + len(self.words[0]) - 1 # symbols the first F starts read
            while st.wait is None and len(st.bits) >= need:
                start, metric = self._search(st.bits[:need])
                st.est = {"found": False, "metric": metric}
                if metric >= self.gate:
                    st.wait = start
                    st.est = {"found": True, "start": st.first + start, "metric": metric}
                else:
                    st.bits, st.buf, st.first = st.bits[F:], st.buf[F*N:], st.first + F
            while st.wait is not None and self.where is not None and not st.checked and len(st.bits) >= st.wait + self.span*F:
                if self._holds(st.bits[st.wait:st.wait + self.span*F]):
                    st.checked = True
                    st.est["start"] = st.first + st.wait
                else:
                    st.wait += len(self.words)*F
            if st.wait is not None and (self.where is None or st.checked) and len(st.buf) >= st.wait*N:
                st.buf, st.found = st.buf[st.wait*N:], True
                anchor(meta, self, st.pos + (st.first + st.wait)*N, 0)
        meta.stream.est[self.name] = dict(st.est)
        if not st.found:
            return np.zeros(0, np.complex64)
        n = len(st.buf)//N*N
        out, st.buf = st.buf[:n], st.buf[n:]
        return out


class OFDMFrameSync(Stage):
    """OFDM frames found by a symbol known whole (a phase reference or training symbol of the resource map): samples in,
    whole frames out, from each frame's first sample, with the carrier offset (whole subcarriers and the fraction) taken
    off. `rp.wave.OFDMRx` with the map's timing follows it

        m = rp.symbol.load_map("dab/mode1")
        grid = samples + rp.sync.OFDMFrameSync(m) + rp.wave.OFDMRx(**m.timing(), back=32)

    Searching, a frame's length of samples gives the offset's fraction of a subcarrier (the prefixes' correlation), then
    the reference's waveform is correlated at every start and every offset of -`shifts` .. `shifts` subcarriers: the best,
    its first path (the earliest start within a prefix of the best at half its metric or more), accepted from `gate`
    (the normalized correlation: 1 clean, about 0.7 at 0 dB). Following, each frame's reference is looked for `track`
    samples either side of where the last frame says (a sample clock's drift moves the frame), and the prefixes of the
    frame give the frequency's change, followed with gain `bw`. After `misses` frames in a row without the reference,
    it searches again. All of it from absolute positions: the output does not depend on how the stream is cut.

    symbol: the reference symbol's index in the frame (default: the first with training cells, else the first with the most
    pilots). Estimates in stream.est[name]: found, start (the last frame's first sample), cfo (subcarriers), metric.
    """
    CONTROLS = {}

    def __init__(self, map, symbol=None, shifts=16, gate=0.3, track=32, bw=0.3, misses=3, name="ofdm_frame", **params):
        from ..symbol.resource import load_map
        m = self.map = load_map(map, **params)
        if not m.frame:
            raise ValueError(f"OFDMFrameSync: {m.name} has no frames (a burst's preamble is rp.sync.Preamble's)")
        if symbol is None:
            symbol = max(range(m.frame), key=lambda l: (len(m.symbol(l).training), len(m.symbol(l).pilots), -l))
        if not len(m.symbol(symbol).pilots):
            raise ValueError(f"OFDMFrameSync: symbol {symbol} of {m.name} holds nothing known")
        self.symbol = int(symbol)
        self.ref = m.waveform(self.symbol).astype(np.complex128)
        self.at = m.offset(self.symbol)
        self.F = m.frame_samples
        self.shifts, self.gate, self.track, self.bw, self.misses = int(shifts), float(gate), int(track), float(bw), int(misses)
        self.name = name
        # The samples of a frame that repeat n_fft later: its prefixes
        self.prefix = np.concatenate([m.offset(l) + np.arange(m.cp_of(l)) for l in range(m.frame)
                                      if len(m.symbol(l).data) or len(m.symbol(l).pilots)])

    def __str__(self):
        return f"OFDMFrameSync({self.map.name})"

    def new_state(self, meta):
        return SimpleNamespace(buf=np.zeros(0, np.complex64), base=None, next=None, f=0.0, phase=0.0, missed=0,
                               est={"found": False})

    def _correlate(self, y, ref):
        """|normalized correlation| of the reference at every start in y"""
        L = len(ref)
        n = 1 << int(np.ceil(np.log2(len(y))))
        c = ifft(fft(y, n)*np.conj(fft(ref, n)))[:len(y) - L + 1]
        e = np.cumsum(np.r_[0.0, np.abs(y)**2])
        return np.abs(c)/np.sqrt(np.maximum(e[L:] - e[:-L], 1e-30)*np.sum(np.abs(ref)**2))

    def _first(self, r, i):
        """The earliest start within a prefix before the best, i, at half its metric or more"""
        a = max(i - self.map.cp_of(self.symbol), 0)
        return a + int(np.argmax(r[a:i + 1] >= 0.5*r[i]))

    def _search(self, seg):
        """(frame start in seg, offset in subcarriers, metric) or None"""
        N, F, L = self.map.n_fft, self.F, len(self.ref)
        x = seg[:F + L].astype(np.complex128)
        eps = -np.angle(np.sum(x[:-N]*np.conj(x[N:])))/(2*np.pi)
        y = x*np.exp(-2j*np.pi*eps*np.arange(len(x))/N)
        best = None
        t = np.arange(L)
        for s in range(-self.shifts, self.shifts + 1):
            r = self._correlate(y, self.ref*np.exp(2j*np.pi*s*t/N))
            i = int(np.argmax(r))
            if best is None or r[i] > best[0]:
                best = (float(r[i]), s, i, r)
        metric, s, i, r = best
        if metric < self.gate:
            return None
        start = self._first(r, i) - self.at
        return start % F if start < -self.track else max(start, 0), float(s + eps), metric

    def step(self, x, st, meta):
        N, F, L = self.map.n_fft, self.F, len(self.ref)
        if st.base is None:
            st.base = meta.pos
        st.buf = np.concatenate((st.buf, np.asarray(x, np.complex64)))
        out, n_out = [], 0
        while True:
            have = len(st.buf)
            if st.next is None: # Searching, from the buffer's start
                if not (have >= F + L or (meta.flush and have >= F)):
                    break
                hit = self._search(st.buf)
                if hit is None:
                    st.est = {"found": False}
                    drop = min(F, have)
                    st.buf, st.base = st.buf[drop:], st.base + drop
                    continue
                start, f, metric = hit
                st.next, st.f, st.missed = st.base + start, f, 0
                st.est = {"found": True, "start": st.next, "cfo": f, "metric": metric}
                anchor(meta, self, st.next, n_out)
            at = st.next - st.base
            if not (have >= at + F + self.track or (meta.flush and have >= at + F)):
                break
            # The reference where the last frame says, give or take
            a = max(at + self.at - self.track, 0)
            seg = st.buf[a:at + self.at + L + self.track].astype(np.complex128)
            r = self._correlate(seg*np.exp(-2j*np.pi*st.f*np.arange(len(seg))/N), self.ref)
            i = int(np.argmax(r))
            if r[i] >= self.gate:
                move = a + self._first(r, i) - self.at - at
                if at + move >= 0 and at + move + F <= have:
                    at += move
                st.missed = 0
                frame = st.buf[at:at + F].astype(np.complex128)
                p = self.prefix
                c = np.sum(frame[p]*np.conj(frame[p + N]))
                if c != 0:
                    err = (-np.angle(c)/(2*np.pi) - st.f + 0.5) % 1 - 0.5
                    st.f += self.bw*err
                st.est = {"found": True, "start": st.base + at, "cfo": st.f, "metric": float(r[i])}
            else:
                st.missed += 1
                if st.missed >= self.misses:
                    st.next, st.est = None, {"found": False}
                    st.buf, st.base = st.buf[at:], st.base + at
                    continue
                frame = st.buf[at:at + F].astype(np.complex128)
            w = 2*np.pi*st.f/N
            out.append(frame*np.exp(-1j*(st.phase + w*np.arange(F))))
            n_out += F
            st.phase = float((st.phase + w*F) % (2*np.pi))
            st.next = st.base + at + F
            drop = max(st.next - st.base - self.track, 0) # (what the next frame may reach back to)
            st.buf, st.base = st.buf[drop:], st.base + drop
        meta.stream.est[self.name] = dict(st.est)
        return np.concatenate(out).astype(np.complex64) if out else np.zeros(0, np.complex64)
