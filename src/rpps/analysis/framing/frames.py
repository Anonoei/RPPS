"""Blind symbol framing: the period a symbol stream repeats with, the unique word that marks it, and the frames cut on it

    fr = rp.analysis.framing.frames.find(symbols, "qpsk")    # Frame(period, uw_start, uw_length, coherence, ...) or None
    frames = rp.analysis.framing.frames.cut(symbols, fr)     # frames x period, each turned so its unique word matches the first
    bits = rp.analysis.framing.frames.payload_bits(frames, fr, "qpsk")   # frames x payload bits, for rpps.analysis.code.block.linear / fec.solve

A modem that frames its symbols (a unique word ahead of each block of coded data: TPC and LDPC SCPC modems, TDM framing,
a TDMA burst's preamble) sends the same few symbols every P symbols. The product y[n] conj(y[n+P]) is then coherent at
those positions and random elsewhere: averaged over many frames, it stands out where the unique word is, and P is the
lag whose average stands out most (`find`). A word too weak to stand out a position at a time stands out as a stretch:
`fold` sums the positions of each box of 32 to 256 before judging (a 256-symbol word over 32 frames at -6 dB Es/N0,
where each position alone needs 3 dB). The carrier phase may differ frame to frame by a multiple of 360/M degrees
(the M-fold ambiguity of a feed-forward carrier, or a slip), which the unique word itself resolves (`cut`).

Coded data under the unique word is random-looking; data that repeats (idle frames, fill) makes whole frames equal, and
`repeats` finds the period of that (a superframe, or how often a frame is sent again).
"""
import math
from typing import Any

import numpy as np
from pysdrlib import units

from ...math.fft import fft, ifft
from ...math.mask import runs
from ...math.spectral import periodogram
from .. import settings
from ..spectrum.cyclic import spectrum_floor
from .repeat import repeat_period


class Frame:
    """`find`: period (symbols), uw_start (position in the period), uw_length (symbols), coherence (of the unique word,
    1 = the same symbols every frame), floor (of the other positions), uw (the unique word's symbols, from the first
    frame), frames (how many the estimate is over)"""
    __slots__ = ("period", "uw_start", "uw_length", "coherence", "floor", "uw", "frames")
    period: Any; uw_start: Any; uw_length: Any; coherence: Any; floor: Any; uw: Any; frames: Any
    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))

    def __str__(self):
        return (f"frames of {self.period} symbols, a {self.uw_length}-symbol unique word at {self.uw_start} "
                f"(coherence {self.coherence:.2f}, other positions {self.floor:.2f}, over {self.frames} frames)")

    __repr__ = __str__

def _normalized(y):
    y = np.asarray(y, dtype=np.complex128)
    p = np.mean(np.abs(y)**2) if len(y) else 0.0
    return y/np.sqrt(p) if p > 0 else y # (no symbols, or silence: no frames, and nothing to divide by)

RAYLEIGH_MEAN, RAYLEIGH_VAR = np.sqrt(np.pi)/2, 1 - np.pi/4 # |z| of a unit complex Gaussian
HALF_NORMAL_MEAN, HALF_NORMAL_VAR = np.sqrt(2/np.pi), 1 - 2/np.pi # |z| of a unit real Gaussian

def comb_lags(za, min_lag, max_lag, top=32, mean=RAYLEIGH_MEAN, var=RAYLEIGH_VAR):
    """[(lag, z)] the lags in [min_lag, max_lag] a frame structure may repeat at, most significant first

    za: |autocorrelation| at every lag 0..n-1 in noise units (|sum of products| / its standard deviation under noise),
    whose |.| has `mean` and `var` there (Rayleigh for complex, half-normal for real). A word of U symbols every P adds
    only U/P to the correlation at lag P, against noise of 1/sqrt(n): alone that takes hundreds of frames to show. But
    it adds the same at every multiple kP, where the noise is new: z sums za less its mean over the multiples of a lag up
    to half the stream, each weighted by the signal it can hold (sqrt(n - kL)). That is what a fold of the stream at
    that lag measures, so a short word is a candidate about sqrt(frames) times sooner; magnitudes are summed, so a
    carrier left turning slowly (a residual offset, phase noise) or a polarity that changes costs only the coherence
    across the multiples. The `top` lags by that sum, and the settings.frames.PLAIN_TOP lags by their own correlation
    alone (a
    structure seen once a frame at one lag only, which the sum spreads out)."""
    n = len(za)
    max_lag = min(max_lag, n//4)
    if max_lag <= min_lag:
        return []
    zl = za - mean
    w = np.sqrt((n - np.arange(n))/n)
    L = np.arange(min_lag, max_lag + 1)
    num, den = np.zeros(len(L)), np.zeros(len(L))
    # Short lags have many multiples, so they go one lag at a time over all of them; the rest one multiple at a time
    # over all those lags
    split = max(min_lag, int(np.sqrt(n/2)))
    for i, lag in enumerate(L[L < split]):
        idx = lag*np.arange(1, n//2//lag + 1)
        num[i], den[i] = np.sum(w[idx]*zl[idx]), np.sum(w[idx]**2)
    long = L >= split
    for k in range(1, n//2//split + 1):
        m = long & (k*L <= n//2)
        if not m.any():
            break
        idx = k*L[m]
        num[m] += w[idx]*zl[idx]
        den[m] += w[idx]**2
    z = num/np.sqrt(var*np.maximum(den, 1e-30))
    out = []
    for score, n_top in ((z, top), (zl[L], settings.frames.PLAIN_TOP)):
        got = 0
        for i in np.argsort(-score)[:8*n_top]: # One per peak: a lag next to a stronger one is its shoulder
            lag = int(L[i])
            if all(abs(lag - k) > 2 for k, _ in out):
                out.append((lag, float(z[i])))
                got += 1
            if got == n_top:
                break
    out.sort(key=lambda t: -t[1])
    return out

def periods(y, max_lag=20000, min_lag=16, top=32):
    """[(lag, z)] the lags locked symbols may repeat at with a frame, most significant first (`comb_lags` over their
    autocorrelation, one FFT)"""
    y = _normalized(y)
    n = len(y)
    if min(max_lag, n//4) <= min_lag:
        return []
    Y = fft(y, 1 << int(np.ceil(np.log2(2*n))))
    za = np.abs(ifft(np.abs(Y)**2)[:n])/np.sqrt(n - np.arange(n)) # (unit-power symbols: noise sd sqrt(n - lag))
    return comb_lags(za, min_lag, max_lag, top)

def _sums(y, period):
    """(F, E, m) of unit-power symbols y at a period: per position the complex sum and the sum of |c|^2 over the m frame
    pairs of the products c[n] = y[n] conj(y[n + period]), each over 3 times their rms clipped (one loud sample can't
    stand for a word); None under one pair. What `coherence` and `fold` read"""
    P = int(period)
    m = len(y)//P - 1
    if m < 1:
        return None
    c = y[:m*P]*np.conj(y[P:(m + 1)*P])
    e = c.real**2 + c.imag**2
    lim2 = 9*np.mean(e)
    big = e > lim2
    if big.any():
        c[big] *= np.sqrt(lim2/e[big])
        e[big] = lim2
    return c.reshape(m, P).sum(axis=0), e.reshape(m, P).sum(axis=0), m

def coherence(y, period):
    """Per position in the period: |mean over frames of y[n] conj(y[n+period])| over their rms, 1 where every frame has the
    same symbol. A product over 3 times the rms is clipped there, so one loud sample can't stand for a word; by chance (m
    frames) a position reaches c with probability about exp(-m c^2)"""
    return _coherence(_sums(_normalized(y), period), period)

def _coherence(sums, period):
    if sums is None:
        return np.zeros(int(period))
    F, E, m = sums
    return np.abs(F)/m/np.sqrt(max(float(E.sum())/(m*len(F)), 1e-300))

def fold(y, period, widths=None):
    """The strongest stretch of `period` positions that repeats every frame, a word's length unknown: (statistic, start,
    width), or None with under 2 frames

    The products c[n] = y[n] conj(y[n + period]) folded at the period (a complex sum and a sum of |c|^2 per position),
    then summed over each circular box of `widths` positions: |sum c|^2 / sum |c|^2 is about Exp(1) where nothing repeats,
    and grows with the word's length times the frames where one does. Where `coherence` judges each position on its own,
    a box adds a word's positions before judging (a 256-symbol word at -6 dB over 32 frames, where the
    per-position run needs 3 dB). A carrier offset turns every product of a position alike, so needs no correction.
    widths: the box widths (default settings.frames.FOLD_WIDTHS, those under the period); products over 3 times the rms
    clipped, as `coherence` does"""
    return _fold(_sums(_normalized(y), period), widths)

def _fold(sums, widths=None):
    if sums is None:
        return None
    F, E, _ = sums
    P = len(F)
    best = None
    for W in (settings.frames.FOLD_WIDTHS if widths is None else widths):
        W = int(W)
        if W >= P:
            continue
        Fc = np.concatenate(([0], np.cumsum(np.concatenate((F, F[:W - 1])))))
        Ec = np.concatenate(([0], np.cumsum(np.concatenate((E, E[:W - 1])))))
        stat = np.abs(Fc[W:W + P] - Fc[:P])**2/np.maximum(Ec[W:W + P] - Ec[:P], 1e-30)
        a = int(np.argmax(stat))
        if best is None or stat[a] > best[0]:
            best = (float(stat[a]), a, W)
    return best

def _folded_word(sums, start, W):
    """(start, length) of a word `fold` found in the box [start, start + W) (circular). Every position of the word
    folds to the same phase (the carrier's turn over one period), so the folded sums along the box's phase stand at the
    word's level inside it and about 0 elsewhere: the word is the stretch about the box's middle whose sum, less half
    that level a position, is largest (a step's two edges, each to within a few positions however noisy each is)"""
    F, _, _ = sums
    P = len(F)
    box = (start + np.arange(W)) % P
    r = (F*np.exp(-1j*np.angle(np.sum(F[box])))).real
    d = r - 0.5*float(np.mean(r[box]))
    mid = int(box[W//2])
    reach = (P - 1)//2 # (the word under the period: each side at most half of it)
    right = np.cumsum(d[(mid + np.arange(reach)) % P])
    left = np.cumsum(d[(mid - 1 - np.arange(reach)) % P])
    b = int(np.argmax(right)) + 1 # positions mid .. mid + b - 1
    a = int(np.argmax(left)) + 1 if left.max() > 0 else 0 # and mid - a .. mid - 1
    return (mid - a) % P, a + b

def _run_word(prof, m, L, cands, independent, threshold, min_coherence, false_alarm):
    """`find`'s word at one period by positions: (start, length) of the longest run of coherent positions, or None where
    there is none, it is the whole period, or chance could have made it"""
    hot = prof > max(min_coherence, min(threshold, np.sqrt(4/m))) # (with many frames, lower: a weak signal's word is
    # lower too, and the run's own test below keeps chance out; never under min_coherence: a word is in every frame,
    # not a structure a few percent of them share, which many frames make significant)
    if not hot.any():
        return None
    # The longest run of coherent positions (circular: the word may straddle the fold)
    h = np.concatenate((hot, hot))
    found, start = [], None
    for i, v in enumerate(h):
        if v and start is None:
            start = i
        elif not v and start is not None:
            found.append((start, i - start))
            start = None
    if start is not None:
        found.append((start, len(h) - start))
    s0, ln = max(found, key=lambda t: t[1])
    if ln >= L: # The whole period: no payload, so no word marking one
        return None
    s0 %= L
    if L*cands*_chance(independent, prof[(s0 + np.arange(ln)) % L]) > false_alarm: # Chance could have made it
        return None
    return s0, ln

def _chance(m, word):
    """How likely chance makes `word`'s coherences over m frames: each position reaches c with p about exp(-m c^2), and the
    product x of k such p is itself under x sum_{j<k} ln(1/x)^j / j! (Fisher), so a long run of middling values counts
    as what it is"""
    t = m*float(np.sum(np.asarray(word, float)**2)) # ln(1/x)
    if t <= 0:
        return 1.0
    j = np.arange(len(word))
    logs = j*math.log(t) - np.array([math.lgamma(i + 1) for i in j]) - t # (in logs: t^j overflows on a long word)
    return float(min(1.0, np.exp(np.logaddexp.reduce(logs))))

def find(y, mod=None, max_lag=20000, min_frames=8, threshold=0.5, false_alarm=1e-3, min_coherence=0.2):
    """The frame structure of locked symbols y: a Frame, or None (no lag with a unique word standing out)

    The candidate periods are the lags whose multiples the symbols correlate at (`periods`), with their divisors (a
    multiple of the frame is a superframe, kept for `repeats`); at a period, the unique word is the longest
    run of positions whose coherence passes `threshold` (with many frames less: sqrt(4/m), but at least `min_coherence`:
    a unique word is in every frame, which a weak signal's 0.2 or more still shows), taken only when chance could
    not have made it (`_chance`, times every position and candidate period looked at, under `false_alarm`): one
    coherent symbol is not a word. Data that itself repeats every few frames doesn't average
    out, which hides the unique word (most positions coherent): then frame by hand and use `repeats`."""
    y = _normalized(y)
    repeat = repeat_period(y)
    cands = {L for L, _ in periods(y, max_lag)}
    # Frames that repeat (fill, a superframe) correlate most at the repeat: the frame is a divisor of it
    cands |= {L//k for L in list(cands) for k in range(2, 17) if L % k == 0 and L//k >= 16}
    best = None
    # (`fold`'s chance: every position of every candidate, at each width)
    folds = sum(L*sum(1 for W in settings.frames.FOLD_WIDTHS if W < L) for L in cands)
    looks = [(L, len(y)//L - 1) for L in sorted(cands) if len(y)//L >= min_frames] # (frame pairs the coherence averages)
    looks = [(L, m, sums, prof, float(np.median(prof))) for L, m in looks
             for sums in (_sums(y, L),) for prof in (_coherence(sums, L),)]
    # A stream that repeats (whole frames sent again: most positions coherent at some lag) holds coherence at lags that
    # aren't its frame too, beyond what `fold`'s chance allows for independent frames: no fold there
    repeating = repeat is not None or any(floor > threshold for *_, floor in looks)
    runs = []
    for L, m, sums, prof, floor in looks:
        if floor > threshold: # Most positions coherent: data repeating, no word to single out
            continue
        # A stream repeating every `repeat` symbols, looked at a lag that is not a multiple of it, averages only
        # repeat/gcd different products over and over: that many frames' evidence, not m
        independent = min(m, repeat//math.gcd(L, repeat)) if repeat and L % repeat else m
        runs.append((L, sums, prof, floor, _run_word(prof, m, L, len(cands), independent, threshold, min_coherence,
                                                     false_alarm)))
    # A word seen position by position at some period isn't a weak one, and `fold` isn't asked: at lags that aren't the
    # frame it adds such a word's sidelobes, which repeat with it, into long stretches that are no words
    seen = any(f is not None and float(np.mean(prof[(f[0] + np.arange(f[1])) % L])) > threshold
               for L, _, prof, _, f in runs)
    for L, sums, prof, floor, found in runs:
        if not repeating and not seen: # A word weak a position at a time: `fold` adds its positions first. Where
            fo = _fold(sums)  # the run found some of it too, the fold's word where far stronger (that run is its scrap)
            if fo is not None and fo[0] > math.log(max(folds, 1)/false_alarm):
                fw = _folded_word(sums, fo[1], fo[2])
                strength = lambda w: w[1]*(float(np.mean(prof[(w[0] + np.arange(w[1])) % L])) - floor)
                if fw[1] < L and (found is None or strength(fw) > settings.frames.FOLD_OVER*strength(found)):
                    found = fw
        if found is None:
            continue
        s0, ln = found
        word = prof[(s0 + np.arange(ln)) % L]
        coh = float(np.mean(word))
        # Positions coherent all over the period, and the word no more than they are: a sequence that comes round at
        # this lag (a scrambler's period over idle data), broken here and there. A word is coherent where the data is not
        if floor > settings.frames.WORD_OVER and coh - floor < settings.frames.WORD_OVER:
            continue
        f = Frame(period=L, uw_start=int(s0), uw_length=int(ln), coherence=coh, floor=floor,
                  uw=y[s0:s0 + ln].copy(), frames=len(y)//L)
        # A shorter period wins unless much weaker; a multiple of it by far more (over fewer frames its word's coherence,
        # and the noise positions joining the run, are biased up: it is the superframe, for `repeats`)
        multiple = best is not None and abs(L - best.period*round(L/best.period)) <= 2
        if best is None or ln*coh > best.uw_length*best.coherence*(4.0 if multiple else 1.5):
            best = f
    return best

def find_repeated(y, min_period=64, max_period=None, gram=12, min_frames=6):
    """A unique word that comes again symbol for symbol, in clean QPSK symbols: a Frame (period, uw_start, uw_length,
    frames), or None

    `find` weighs every position's coherence, which a short word in a long frame does not lift over the data's when
    there are few frames. Decided symbols settle it: the changes of quadrant from symbol to symbol (the same under any
    turn) repeat `gram` in a row at one spacing, frame after frame, which data does not. For symbols with next to no
    decision errors."""
    y = np.asarray(y)
    if len(y) < min_frames*min_period + gram:
        return None
    q = np.floor(np.angle(y)/(np.pi/2)).astype(np.int64) & 3
    d = (np.diff(q) & 3)
    w = 4**np.arange(gram, dtype=np.int64)
    keys = np.lib.stride_tricks.sliding_window_view(d, gram) @ w
    order = np.argsort(keys, kind="stable")
    same = keys[order][1:] == keys[order][:-1]
    gaps = (order[1:] - order[:-1])[same]
    gaps = gaps[(gaps >= min_period) & (gaps <= (max_period or len(y)//(min_frames - 1)))]
    if not len(gaps):
        return None
    values, counts = np.unique(gaps, return_counts=True)
    P = int(values[np.argmax(counts)])
    if counts.max() < min_frames - 1:
        return None
    F = len(d)//P
    cols = d[:F*P].reshape(F, P)
    most = np.stack([(cols == v).mean(axis=0) for v in range(4)]).max(axis=0) >= 0.9
    if most.all() or not most.any():
        return None
    turn = int(np.argmin(most)) # (a position that is not the word's, so no run is cut by the frame's edge)
    ring = np.roll(most, -turn)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], ring.astype(np.int8), [0]))))
    runs = edges.reshape(-1, 2)
    lo, hi = runs[np.argmax(runs[:, 1] - runs[:, 0])]
    if hi - lo < gram:
        return None
    return Frame(period=P, uw_start=int((lo + turn) % P), uw_length=int(hi - lo + 1), frames=int(F))

def grid_of(constellation):
    """The turns a constellation is symmetric under.

    The largest M whose turns by 360/M degrees map its points onto themselves (BPSK 2, QPSK and square QAM 4, 8PSK 8),
    1 for none. `cut`'s grid"""
    from ... import symbol
    from ...sync.acquire import symmetry
    c = symbol.load_or_generate(constellation) if isinstance(constellation, str) else constellation
    pts = np.asarray(c.points, dtype=np.complex128)
    return symmetry(pts, tol=1e-6*np.max(np.abs(pts))) # (exact: DVB-S2X 128APSK is 4-fold to 1e-3 only, so 2)

def cut(y, fr, M=None, grid=4):
    """Frames x period symbols starting at the unique word, each turned onto the others by its unique word

    The reference is the word averaged over all frames (one frame's own word is as noisy as any symbol), found in two
    passes: frames turned onto the first frame's word by multiples of 90 degrees, averaged, then every frame onto that
    average. M=None: by the angle measured (also takes off a carrier phase drifting frame to frame); M: by the nearest
    multiple of 360/M degrees only (the ambiguity alone). Then the whole set is turned so the payload sits on the
    constellation `grid` names (or a Constellation), by the power its points are symmetric under (`grid_of`). grid as a
    number: that symmetry, the points as rpps.symbol's PSK and square QAM sit (QPSK at 45 + 90k degrees, BPSK on the
    real axis; 4 on BPSK turns it 45 degrees off its points); 0: not turned. That leaves the payload's
    turn known modulo 360/grid degrees only: which of the grid turns it is, the bits tell
    (rpps.analysis.identify.bits_framed)."""
    y = _normalized(y)
    F = (len(y) - fr.uw_start)//fr.period
    f = y[fr.uw_start:fr.uw_start + F*fr.period].reshape(F, fr.period)
    U = fr.uw_length
    first = f[0, :U]
    a0 = np.angle(np.sum(f[:, :U]*np.conj(first), axis=1))
    ref = np.mean(f[:, :U]*np.exp(-1j*(np.pi/2)*np.round(a0/(np.pi/2)))[:, None], axis=0)
    a = np.angle(np.sum(f[:, :U]*np.conj(ref), axis=1))
    if M:
        a = 2*np.pi/M*np.round(a/(2*np.pi/M))
    f = f*np.exp(-1j*a)[:, None]
    if grid:
        order, ref = _grid_moment(grid)
        if order > 1:
            pay = f[:, U:].ravel()
            f = f*np.exp(-1j*np.angle(np.mean(pay**order)*np.conj(ref))/order)
    return f

def _grid_moment(grid):
    """(M, the M-th power's mean over the points' direction) of `cut`'s grid"""
    if isinstance(grid, (int, np.integer)):
        return int(grid), -1.0 if grid >= 4 else 1.0 # (e^{j pi/4})^4 = -1, (e^{j pi/8})^8 = -1
    from ... import symbol
    c = symbol.load_or_generate(grid) if isinstance(grid, str) else grid
    M = grid_of(c)
    m = np.mean(np.asarray(c.points, np.complex128)**M)
    return M, m/abs(m) if abs(m) > 1e-9 else 1.0

def payload_bits(frames, fr, constellation):
    """Frames x bits of the symbols after each unique word, hard-decided on `constellation` (a name or a Constellation)"""
    from ... import symbol
    c = symbol.load_or_generate(constellation) if isinstance(constellation, str) else constellation
    pay = frames[:, fr.uw_length:]
    pts = np.asarray(c.points)/np.sqrt(np.mean(np.abs(c.points)**2))
    labels = np.asarray(c.mapping.arr if hasattr(c, "mapping") else np.arange(len(pts)))
    idx = np.argmin(np.abs(pay[..., None] - pts[None, None, :]), axis=-1)
    lab = labels[idx]
    k = c.bits_per_symbol
    bits = (lab[..., None] >> np.arange(k - 1, -1, -1)) & 1
    return bits.reshape(len(frames), -1).astype(np.uint8)

def repeats(frame_bits, max_period=64, agree=0.99):
    """(period, fraction of frames equal to the one `period` before): the smallest such period, or (None, 0.0). Frames
    that come again (idle, fill, a fixed superframe) are content, not code"""
    b = np.asarray(frame_bits, dtype=np.uint8)
    for p in range(1, min(max_period, len(b)//2) + 1):
        same = np.mean(np.mean(b[p:] == b[:-p], axis=1) >= agree)
        if same >= 0.5:
            return p, float(same)
    return None, 0.0

# --- A known word in samples: preambles, unique words, burst sync ------------------------------------------------------

def word_waveform(word, sps, beta=0.35, span=8):
    """The symbols `word` shaped by an RRC pulse at a fractional `sps` samples per symbol"""
    from ...signal.filters import rrc_pulse
    word = np.asarray(word, dtype=np.complex128)
    n = int(np.ceil((len(word) + 2*span)*sps))
    t = np.arange(n)/sps - span
    out = np.zeros(n, dtype=np.complex128)
    for k, s in enumerate(word):
        d = t - k
        m = np.abs(d) <= span
        out[m] += s*rrc_pulse(d[m], beta)
    return out

class Hit:
    """`find_word`: at (sample of the word's first symbol), score (0..1, 1 = the word alone, noiseless), baud, sps"""
    __slots__ = ("at", "score", "baud", "sps")
    def __init__(self, at, score, baud, sps):
        self.at, self.score, self.baud, self.sps = at, score, baud, sps

    def __repr__(self):
        return f"<word at sample {self.at}, score {self.score:.2f}, {units.format(self.baud, 'Bd', precision=3, prefix='k')}>"

def find_word(x, Fs, word, bauds, beta=0.35, segments=8, threshold=0.5, top=16):
    """Where a known symbol word (a preamble, a burst's unique word) is in baseband samples x at Fs: [Hit] best first

    bauds: the symbol rates to try. The word's shaped waveform is cut into `segments` pieces, each correlated on its own
    and their magnitudes added, so a carrier offset that turns the phase across the word (up to about baud/len(word)*
    segments/4) and an unknown phase cost nothing. score: that sum over what the samples' energy allows (Cauchy-Schwarz),
    near 1 where the word is, about 1/sqrt(samples per segment) elsewhere."""
    x = np.asarray(x, dtype=np.complex128)
    n = len(x)
    hits = []
    e = np.concatenate(([0.0], np.cumsum(np.abs(x)**2)))
    for baud in np.atleast_1d(bauds):
        sps = Fs/baud
        w = word_waveform(word, sps, beta)
        L = len(w)
        if L >= n:
            continue
        edges = np.linspace(0, L, segments + 1).astype(int)
        acc = np.zeros(n - L + 1)
        X = fft(x, n + L)
        for a, b in zip(edges[:-1], edges[1:]):
            seg = np.zeros(L, dtype=np.complex128)
            seg[a:b] = w[a:b]
            c = ifft(X*np.conj(fft(seg, n + L)))[:n - L + 1] # sum x[t+i] conj(seg[i])
            win = e[np.arange(n - L + 1) + b] - e[np.arange(n - L + 1) + a]
            acc += np.abs(c)/np.sqrt(np.maximum(win, 1e-30)*np.sum(np.abs(w[a:b])**2))
        acc /= segments
        for k in np.argsort(-acc)[:top]:
            if acc[k] >= threshold:
                hits.append(Hit(int(k + round(8*sps)), float(acc[k]), float(baud), float(sps))) # (the pulse's lead)
    hits.sort(key=lambda h: -h.score)
    out = []
    for h in hits: # One per burst: a hit within the word's length of a better one is that one
        if all(abs(h.at - o.at) > len(word)*o.sps for o in out):
            out.append(h)
    return out[:top]

# --- Bursts: gate, acquire each on its own, and the preamble they share --------------------------------------------------

class Burst:
    """`bursts`: start, stop (samples), det (rpps.sync.Detection of this burst alone, None if too short), symbols
    (matched-filtered at det's rate and timing, carrier offset and phase taken off)"""
    __slots__ = ("start", "stop", "det", "symbols")
    def __init__(self, start, stop, det=None, symbols=None):
        self.start, self.stop, self.det, self.symbols = start, stop, det, symbols

    def __repr__(self):
        d = f", {self.det.mod} {units.format(self.det.baud, 'Bd', precision=1, prefix='k')}, Es/N0 {self.det.esn0:.1f} dB" if self.det is not None else ""
        return f"<burst {self.start}-{self.stop}{d}>"

def _segments(F, min_seg, thr):
    """Change points of the rows of F (windows x features, each feature's noise about 1): binary segmentation, a split
    where the two sides' means differ by n1 n2 / n |m1 - m2|^2 above thr, both sides min_seg windows at least"""
    cuts, todo = [], [(0, len(F))]
    while todo:
        a, b = todo.pop()
        n = b - a
        if n < 2*min_seg:
            continue
        c = np.cumsum(F[a:b], axis=0)
        k = np.arange(min_seg, n - min_seg + 1)
        m1 = c[k - 1]/k[:, None]
        m2 = (c[-1] - c[k - 1])/(n - k)[:, None]
        gain = k*(n - k)/n*np.sum(np.abs(m1 - m2)**2, axis=1)
        i = int(np.argmax(gain))
        if gain[i] > thr:
            cuts.append(a + int(k[i]))
            todo += [(a, a + int(k[i])), (a + int(k[i]), b)]
    return sorted(cuts)

def _noise(f):
    """A feature's noise level from its first differences (median absolute, robust to the steps being looked for)"""
    d = np.abs(np.diff(f))
    return max(float(np.median(d))/0.6745/np.sqrt(2) if len(d) else 1.0, 1e-9)

def _guards(p, level, min_gap, ratio=3.0, q=95):
    """Runs of the fine power p under `level` (one for all, or one a sample: the local level less a margin) long enough
    to be guard times: [(start, stop)] in p's samples. At least
    `min_gap` long, and `ratio` times the `q`th percentile of all runs' lengths (a burst's own envelope dips through
    zero, a fraction of a symbol each, are most of the runs; guard times are a few)"""
    lows = list(zip(*runs(p < level)))
    if not lows:
        return []
    typical = np.percentile([b - a for a, b in lows], q)
    return [(int(a), int(b)) for a, b in lows if b - a >= max(min_gap, ratio*typical)]

def split(x, Fs, a, b, win=4e-6, min_len=64e-6, min_gap=2e-6, thr=None, bw=None, guards=True):
    """Where touching bursts meet in x[a:b]: [(start, stop)]

    Touching: no gap the gate sees, or one shorter than its `hang`. Found by
      - guard times: dips of the power (smoothed over a quarter of a symbol) 10 dB under the span's level, `min_gap`
        long at least and much longer than the bursts' own envelope dips (`_guards`)
      - power steps between transmitters' levels: binary segmentation of the power (dB) in windows of `win` (32 samples
        at least), the gain over its noise above `thr` (default 30 + 6 ln(windows): above chance over every position)
    bw: the occupied bandwidth (Hz), when known: windows of 8 symbols and guards of a symbol at least (a slow
    signal's envelope dips within a symbol). guards: look for guard times (not when the bursts stand under 10 dB over
    the floor, where noise dips as deep). Parts `min_len` long at least. Not cut: bursts at one level with no guard between them, told apart only by their
    carriers (the line of x^M in a few symbols is mostly the data's own noise; tried and dropped)"""
    x = np.asarray(x[a:b], dtype=np.complex128)
    if bw:
        win, min_gap = max(win, 8/bw), max(min_gap, 1/bw)
    w = max(32, int(Fs*win))
    n = len(x)//w
    min_seg = max(2, int(np.ceil(min_len*Fs/w)))
    if n < 2*min_seg:
        return [(a, b)]
    pw = np.abs(x)**2
    P = 10*np.log10(np.mean(pw[:n*w].reshape(n, w), axis=1) + 1e-30)
    top = np.percentile(P, 90)
    f = max(2, int(Fs/bw/4) if bw else w//16) # a quarter of a symbol
    fine = np.convolve(pw, np.ones(f)/f, mode="same")
    # The level around each sample (the louder of the windows within min_len either side: a quiet burst beside a loud
    # one is judged against its own level), 10 dB under it a guard time
    from numpy.lib.stride_tricks import sliding_window_view
    Pm = np.median(sliding_window_view(np.pad(P, min_seg//2, mode="edge"), 2*(min_seg//2) + 1), axis=1)[:n]
    Pl = np.max(sliding_window_view(np.pad(Pm, 1, mode="edge"), 3), axis=1)
    local = np.repeat(Pl, w)
    local = np.concatenate((local, np.full(len(x) - len(local), local[-1])))
    gaps = _guards(fine, 10**((local - 10)/10), int(min_gap*Fs)) if guards else []
    cuts = []
    lp = 10*np.log10(fine + 1e-30)
    for k in _segments((P/_noise(P))[:, None], min_seg, 30 + 6*np.log(n) if thr is None else thr):
        c = w*k
        if any(g0 - 2*w <= c <= g1 + 2*w for g0, g1 in gaps): # a guard time there already parts them, exactly
            continue
        lo, hi = max(0, c - 3*w), min(len(x), c + 3*w) # to the sample: the best single split of the fine power near it
        seg = lp[lo:hi]
        cs = np.cumsum(seg)
        j = np.arange(1, len(seg))
        gain = j*(len(seg) - j)*((cs[j - 1]/j - (cs[-1] - cs[j - 1])/(len(seg) - j))**2)
        cuts.append(lo + int(j[np.argmax(gain)]))
    cuts = sorted(cuts)
    out, last = [], 0
    for c in cuts + [len(x)]:
        segs = [[last, c]]
        last = c
        for g0, g1 in gaps: # the guard times taken out
            segs = [r for s0, s1 in segs for r in (([[s0, s1]]) if g1 <= s0 or g0 >= s1 else [[s0, g0], [g1, s1]])
                    if r[1] > r[0]]
        out += [(a + s0, a + s1) for s0, s1 in segs
                if s1 - s0 >= min_len*Fs and np.median(fine[s0:s1]) > 10**((top - 10)/10)]
    return out or [(a, b)]

def occupied(x, Fs, nfft=1024, share=0.9):
    """The bandwidth holding `share` of the power above the noise floor (Hz): about the symbol rate of a shaped signal"""
    x = np.asarray(x, dtype=np.complex128)
    n = min(nfft, 1 << int(np.floor(np.log2(max(len(x), 16)))))
    k = len(x)//n
    if k == 0:
        return Fs
    S = periodogram(x, n)
    e = np.maximum(S - 2*spectrum_floor(S), 0)
    if e.sum() <= 0:
        return Fs
    c = np.cumsum(e)/e.sum()
    lo, hi = np.searchsorted(c, (1 - share)/2), np.searchsorted(c, (1 + share)/2)
    return max(hi - lo + 1, 1)*Fs/n

def gate(x, Fs, smooth=4e-6, contrast=2.5, min_len=64e-6, hang=8e-6, touching=True):
    """[(start, stop)] where the power is on: above the geometric mean of its low and high levels (`contrast` apart at
    least), bursts closer than `hang` merged, those shorter than `min_len` dropped; each span then cut where bursts
    touch (`split`: a power step or a guard time), unless `touching` is False. Times scale with a symbol, 1/bw (the
    occupied bandwidth, `occupied`):
      - the levels from the power averaged over 64 symbols (noise alone then spans under 2 between its 5th and 99th
        percentiles, so `contrast` tells bursts from noise; averaged over a sample or two, noise alone would pass it)
      - on and off from the power averaged over enough symbols that noise stays 4 standard deviations from the threshold
        ((4/(sqrt(hi/lo) - 1))^2 symbols, 2 to 64, and `smooth` at least: a weak signal is averaged longer)
      - `hang` at least 6 symbols and twice that average (a slow or weak signal's own dips do not open the gate)"""
    p = np.abs(np.asarray(x))**2
    bw = occupied(x, Fs)
    sym = Fs/bw # samples a symbol, about
    def avg(w):
        w = max(2, int(w))
        return np.convolve(p, np.ones(w)/w, mode="same")
    e = avg(max(Fs*smooth, 64*sym))
    lo, hi = np.percentile(e, 5), np.percentile(e, 99)
    if hi <= 0 or hi < contrast*lo:
        return []
    lo = max(lo, hi*1e-12) # (a capture with stretches of exact zeros has no noise level to divide by)
    n_sym = float(np.clip((4/(np.sqrt(hi/lo) - 1))**2, 2, 64))
    w = max(Fs*smooth, n_sym*sym)
    on = avg(w) > np.sqrt(lo*hi)
    hang = max(hang, 6/bw, 2*w/Fs)
    spans = list(zip(*runs(on)))
    merged = []
    for a, b in spans:
        if merged and a - merged[-1][1] < hang*Fs:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    spans = [(int(a), int(b)) for a, b in merged if b - a >= min_len*Fs]
    if touching:
        spans = [p for a, b in spans for p in (split(x, Fs, a, b, min_len=min_len, bw=bw, guards=hi/lo > 10)
                                               if b - a >= 2*min_len*Fs else [(a, b)])]
    return spans

def centroid(x, Fs, nfft=1024):
    """The power-weighted mean frequency (Hz) of the spectrum's bins above twice its floor (`spectrum_floor`): a coarse
    carrier for a signal cut off-centre"""
    x = np.asarray(x, dtype=np.complex128)
    n = min(nfft, 1 << int(np.floor(np.log2(max(len(x), 16)))))
    k = len(x)//n
    if k == 0:
        return 0.0
    S = periodogram(x, n)
    f = np.fft.fftshift(np.fft.fftfreq(n, 1/Fs))
    e = np.maximum(S - 2*spectrum_floor(S), 0)
    return float(np.sum(f*e)/np.sum(e)) if e.sum() > 0 else 0.0

def tone_pair(x, Fs, sep, tol=0.02, min_snr=20.0):
    """The middle (Hz) of the strongest pair of spectral lines `sep` apart (to `tol` of it) in the samples x, or None:
    a periodic preamble (1100...: tones at the carrier +-baud/4) puts its carrier between two lines, which squaring
    cannot tell from the lines themselves. Lines are taken over the floor (median of the spectrum), both `min_snr` over it"""
    x = np.asarray(x, dtype=np.complex128)
    n = 1 << int(np.ceil(np.log2(max(len(x), 64))))
    X = np.abs(np.fft.fftshift(fft(x*np.hanning(len(x)), 2*n)))**2
    f = np.fft.fftshift(np.fft.fftfreq(2*n, 1/Fs))
    floor = np.median(X) + 1e-30
    df = f[1] - f[0]
    k = int(round(sep/df))
    w = max(1, int(round(tol*sep/df)))
    if k <= w or k >= len(X):
        return None
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.concatenate((X, np.zeros(k + w)))
    partner = sliding_window_view(pad[k - w:], 2*w + 1).max(axis=1)[:len(X)] # the strongest line near sep above each
    score = np.minimum(X, partner)/floor
    i = int(np.argmax(score))
    if score[i] < min_snr:
        return None
    j = i + k - w + int(np.argmax(pad[i + k - w:i + k + w + 1]))
    return float((f[i] + f[min(j, len(f) - 1)])/2)

def _take(seg, t0, sps, beta, shifts, pts, M, Fs, margin=0.95):
    """The burst's symbols at each carrier shift (taken off before the matched filter) and quarter-symbol timing step
    around t0, corrected feed-forward: (mean squared decision error, symbols, shift, carrier in Hz) of the best, a later
    shift only when its error is under `margin` of the best so far"""
    from ...sync.acquire import correct
    from ...sync.time.mat import centers_in, matrix_mf
    n_ = np.arange(len(seg))
    best = None
    for df in shifts:
        sg = seg*np.exp(-2j*np.pi*df/Fs*n_) if df else seg
        for f in (0.0, 0.25, 0.5, 0.75):
            tf = t0 + f*sps
            tf -= np.floor((tf - 8*sps - 5)/sps)*sps
            y = matrix_mf(sg, centers_in(len(sg), tf, sps, 8), sps, beta, 8)
            y, r, _ = correct(y/np.sqrt(np.mean(np.abs(y)**2)), pts, M)
            e = float(np.mean(np.min(np.abs(y[:, None] - pts[None, :])**2, axis=1)))
            if best is None or e < margin*best[0]:
                best = (e, y, df, df + r*Fs/sps)
    return best

def bursts(x, Fs, names=None, baud=None, min_symbols=128, betas=(0.2, 0.25, 0.35), head=None, most=None, **kw):
    """The bursts of x (`gate`), each acquired on its own: rate (or `baud` for all), modulation, offset, timing (as a
    TDMA receiver must: every burst comes from another transmitter, with its own clock and carrier). The rate is the
    |x|^2 line within 0.7 to 1.4 times the burst's occupied bandwidth (`occupied`). What is known
    narrows each burst's search: `baud` (no rate search), `names` (the modulations to try), `betas` (the roll-offs).
    head: each burst's first `head` symbols alone are acquired and demodulated (its start and stop stay the burst's):
    enough to read a header. most: the longest `most` bursts alone. [Burst]"""
    from ...sync.acquire import candidates, detect, symmetry
    from ...sync.rate import find_baud
    x = np.asarray(x, dtype=np.complex128)
    out = []
    found = gate(x, Fs, **kw)
    if most is not None:
        found = sorted(sorted(found, key=lambda ab: ab[0] - ab[1])[:most])
    for a, b in found:
        seg = x[a:b]
        bu = Burst(a, b)
        try:
            b0 = baud
            if b0 is None: # the rate's line near the burst's occupied bandwidth only (a preamble's own lines lie
                bwb = occupied(seg, Fs) #  at fractions and multiples of it; the default search starts at Fs/16)
                b0, _ = find_baud(seg, Fs, lo=0.7*bwb, hi=min(1.4*bwb, Fs/2.5))
                b0 = b0 or None
            if head is not None and b0: # (the header alone)
                b = min(b, a + int(np.ceil(head*Fs/b0)))
                seg = x[a:b]
            det = detect(seg, Fs, names, betas=betas, baud=b0)
            sps = Fs/baud if baud is not None else det.sps
            if len(seg)/sps >= min_symbols:
                # The matched filter needs the pulse's span either side: widen the segment by it, so the burst's first
                # symbols (the preamble) are taken too; the timing found on the gated part carries over
                pad = int(np.ceil(10*sps))
                a2, b2 = max(0, a - pad), min(len(x), b + pad)
                seg = x[a2:b2]
                t0 = det.tau + (a - a2)
                t0 -= np.floor((t0 - 8*sps - 5)/sps)*sps
                pts = candidates([det.mod])[det.mod]
                M = symmetry(pts)
                rate = Fs/sps
                # Carriers to try, the samples shifted by each before the matched filter: none (the blind estimate is
                # taken from the symbols); a quarter of the rate either side, where that is not a turn of the
                # constellation's symmetry (BPSK: a long 1100... preamble is a pair of tones at +-baud/4 a blind carrier
                # can lock onto; for QPSK the turn is invisible to the decisions); and the middle of such a tone pair
                # in the spectrum of the samples themselves (`tone_pair`: unambiguous, and strong where the preamble is)
                shifts = [0.0]
                if M % 4: # (a quarter of the rate turns each symbol 90 degrees: a symmetry of QPSK, 8PSK...)
                    shifts += [rate/4, -rate/4]
                tp = tone_pair(seg, Fs, rate/2)
                if tp is not None:
                    shifts.append(tp)
                # and the blind estimate and the burst's spectral centroid, taken off before the matched filter (a burst
                # cut far off-centre loses its edge to the filter otherwise, or lies past the blind search)
                shifts += [float(det.cfo), centroid(seg, Fs)]
                n_ = np.arange(len(seg))
                best = _take(seg, t0, sps, det.beta, shifts, pts, M, Fs)
                if best[2]: # a shifted carrier: detected again there (modulation, Es/N0, and the timing and roll-off the
                    try:    #   first, aliased, detection had wrong), and the symbols taken again with them
                        sh = seg*np.exp(-2j*np.pi*best[2]/Fs*n_)
                        d2 = detect(sh, Fs, names, betas=betas, baud=det.baud)
                        t2 = d2.tau - np.floor((d2.tau - 8*d2.sps - 5)/d2.sps)*d2.sps
                        again = _take(seg, t2, d2.sps, d2.beta, [best[2]], pts, M, Fs)
                        if again[0] <= best[0]:
                            best = again
                        d2.cfo = float(d2.cfo + best[2])
                        det = d2
                    except Exception: # (keep the first detection, with the carrier corrected)
                        pass
                bu.symbols = best[1]
                det.cfo = float(best[3]) # the carrier these symbols were taken at (the shift tried, and what was left)
                bu.det = det
        except Exception: # A burst too short or too weak to acquire is kept, without symbols
            pass
        out.append(bu)
    return out

def preamble(burst_list, max_len=512, agree=0.8, search=8):
    """What the bursts' first symbols share: (length, differential symbols d[n] = s[n] conj(s[n-1]) of it, where it starts
    in each burst's symbols) or (0, None, None). Differential, so each burst's own carrier phase drops out; each burst is slid by up to `search`
    symbols onto the first (the gate finds a start to within a few symbols), and the preamble is the leading run where
    the bursts' d[n] agree (|mean| over bursts above `agree`)"""
    S = [b.symbols for b in burst_list if b.symbols is not None and len(b.symbols) > 2*search + 32]
    if len(S) < 3:
        return 0, None, None
    D = [s[1:]*np.conj(s[:-1])/(np.abs(s[1:]*s[:-1]) + 1e-12) for s in S]
    w = min(64, min(len(d) for d in D) - 2*search) # (the alignment window: shorter where a burst is)
    ref = D[0][search:search + w]
    offs = []
    for d in D: # Burst i's symbol k + offs[i] is the first burst's symbol k
        sc = [np.abs(np.vdot(ref, d[k:k + w])) for k in range(2*search + 1)]
        offs.append(int(np.argmax(sc)) - search)
    c = max(0, -min(offs)) # From the first symbol every burst has
    L = min(max_len, min(len(d) - o - c for d, o in zip(D, offs)))
    rows = [d[o + c:o + c + L] for d, o in zip(D, offs)]
    m = np.abs(np.mean(np.array(rows), axis=0))
    s0 = next((i for i in range(min(len(m), 2*search + 2)) if m[i] > agree), None) # (the gate may open a little early)
    if s0 is None:
        return 0, None, None
    n = 0
    while s0 + n < len(m) and m[s0 + n] > agree:
        n += 1
    return n, np.mean(np.array(rows), axis=0)[s0:s0 + n], [o + c + s0 for o in offs]

# --- The unique word as pilots: symbol timing and carrier phase from it, frame by frame ----------------------------------

def _refine(x, at, uw, sps, beta, span=8, step=0.05):
    """Fractional timing of a word found near sample `at`: the offset in [-sps/2, sps/2] (by `step` symbols) whose matched
    filter outputs best match the word. Returns (time of its first symbol, complex correlation)"""
    from ...sync.time.mat import matrix_mf
    best = (None, 0.0)
    k = np.arange(len(uw))
    for d in np.arange(-0.5, 0.5 + 1e-9, step)*sps:
        c = at + d + k*sps
        if c[0] - span*sps - 2 < 0 or c[-1] + span*sps + 2 >= len(x):
            continue
        r = np.vdot(uw, matrix_mf(x, c, sps, beta, span))
        if best[0] is None or abs(r) > abs(best[1]):
            best = (at + d, r)
    return best

def coarse_cfo(x, Fs, M=4, pad=4):
    """Carrier offset [Hz] from the line of x^M (the modulation's M-fold symmetry taken off)"""
    from ...sync.acquire import carrier_line
    n = 1 << int(np.ceil(np.log2(min(len(x), 2**21))))
    return carrier_line(np.asarray(x[:n], dtype=np.complex128)**M, pad*n)*Fs/M

def pilot_frames(x, Fs, uw, baud, period, beta=0.35, span=8, threshold=0.45, M=4, dropout=0.6, track=64, smooth=8):
    """Frames of symbols synchronized on their unique word as pilots: (frames x period symbols from each word on, the words'
    sample times)

    Each word is found in the samples (`find_word`) and timed to a fraction of a sample; the symbols of a frame lie evenly
    between its word and the next one, which follows the transmitter's clock frame by frame. The carrier phase is measured
    on each word and taken linearly across the frame to the next (a frequency per frame), so no loop has to settle and a
    slip can't carry over. uw: the word's symbols (from `cut`: the first frame's, or their mean). The coarse carrier offset
    comes off first, from the M-th power (`coarse_cfo`). threshold: the first word's match (`find_word`; a short word's
    pulse tails overlap random neighbors, which caps it near 0.6); dropout: a word under this times the running level is
    taken as missing, and the clock carried over it. track: symbols over which the phase left between the words (LNB
    phase noise) is taken off by the M-th power (0: none). smooth: the words' times are fitted with a line over this many
    frames either side (a short word times one frame noisily; 0: as measured)."""
    from ...sync.time.mat import matrix_mf
    x = np.asarray(x, dtype=np.complex128)
    # The coarse carrier offset off first: across a frame the words' phases may only turn by less than half a turn
    cfo = coarse_cfo(x, Fs, M)
    x = x*np.exp(-2j*np.pi*cfo/Fs*np.arange(len(x)))
    uw = np.asarray(uw, dtype=np.complex128)
    uw = uw/np.sqrt(np.mean(np.abs(uw)**2))
    sps = Fs/baud
    # A short word matches random data now and then: anchor on the strongest match, then walk frame by frame, each word
    # looked for only near where the last one and the clock put it (the clock taken from the words found so far)
    first = find_word(x[:int(min(len(x), 4*period*sps))], Fs, uw, [baud], beta, threshold=threshold, top=4,
                      segments=1 if len(uw) < 32 else 8)
    if not first:
        return np.zeros((0, period), complex), np.zeros(0)
    t0, r0 = _refine(x, first[0].at, uw, sps, beta, span)
    while t0 is not None and t0 - period*sps > span*sps + 2: # Back to the first word in x
        t0 -= period*sps
    t0, r0 = _refine(x, t0, uw, sps, beta, span) if t0 is not None else (None, 0)
    times, phases = [], []
    T, t = period*sps, t0
    floor = None
    while t is not None and t + T + (span + 2)*sps < len(x):
        best = (None, 0.0)
        for d in range(-2, 3): # Within two symbols of where the word should be
            tt, r = _refine(x, t + d*sps, uw, sps, beta, span)
            if tt is not None and abs(r) > abs(best[1]):
                best = (tt, r)
        tt, r = best
        q = abs(r)/len(uw)
        if floor is None:
            floor = q
        if tt is None or q < dropout*floor: # Not there (a dropout): carry the clock over it
            times.append(None)
            phases.append(None)
        else:
            times.append(tt)
            phases.append(np.angle(r))
            known = [(i, v) for i, v in enumerate(times) if v is not None][-16:]
            if len(known) >= 2:
                T = (known[-1][1] - known[0][1])/(known[-1][0] - known[0][0])
            floor = 0.9*floor + 0.1*q
        t = (tt if tt is not None else t) + T
    # A short word times each frame noisily, the transmitter's clock is steady: each word's time from a straight line
    # through the words within `smooth` frames of it
    if smooth:
        idx = np.array([i for i, t in enumerate(times) if t is not None])
        tv = np.array([times[i] for i in idx])
        fitted = list(times)
        for j, i in enumerate(idx):
            m = np.abs(idx - i) <= smooth
            if m.sum() >= 3:
                a, b = np.polyfit(idx[m] - i, tv[m], 1)
                fitted[i] = b
        times = fitted
    frames, starts = [], []
    for i in range(len(times) - 1):
        if times[i] is None or times[i + 1] is None:
            continue
        T = times[i + 1] - times[i]
        if abs(T/period - sps) > 0.01*sps: # Not the next frame's word (one missed between): no clock to take from it
            continue
        c = times[i] + np.arange(period)*T/period
        if c[0] - span*sps - 2 < 0 or c[-1] + span*sps + 2 >= len(x):
            continue
        y = matrix_mf(x, c, T/period, beta, span)
        dphi = np.angle(np.exp(1j*(phases[i + 1] - phases[i]))) # The turn over one frame (a carrier offset under half a turn a frame)
        y = y*np.exp(-1j*(phases[i] + dphi*np.arange(period)/period))
        if track and M:
            # Phase noise between the words: what is left, a small turn, by the M-th power over `track` symbols (on the
            # words' reference already, so no ambiguity: only the part under 180/M degrees is taken)
            ref = np.mean(uw**M)
            for a in range(0, period, track):
                seg = y[a:a + track]
                y[a:a + track] = seg*np.exp(-1j*np.angle(np.mean(seg**M)*np.conj(ref))/M)
        frames.append(y)
        starts.append(times[i])
    f = np.array(frames)
    return (f/np.sqrt(np.mean(np.abs(f)**2)) if len(f) else f), np.array(starts)
