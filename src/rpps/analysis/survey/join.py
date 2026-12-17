"""Boxes that are one signal, joined: pieces of a burst that switch together (`join_keyed`, part of every survey); and,
where a profile of them is made (`join_boxes`), a spread signal the finder cut at its dips, an OFDM signal cut into
blocks, an OFDM signal whose pilots stand out of it"""
import copy

import numpy as np

from ...math.fft import fft, ifft
from .. import settings


def together(a, b):
    """Whether two on-times [(t0, t1)] are one signal's: the shorter inside the longer (settings.read.JOIN_TIME of it),
    which is not much longer (JOIN_LONGER: a narrow piece is timed on longer frames)"""
    both = sum(max(0.0, min(a1, b1) - max(a0, b0)) for a0, a1 in a for b0, b1 in b)
    short, long_ = sorted((sum(t1 - t0 for t0, t1 in a), sum(t1 - t0 for t0, t1 in b)))
    return short > 0 and both >= settings.read.JOIN_TIME*short and long_ <= settings.read.JOIN_LONGER*short

def join_keyed(sigs):
    """The survey's boxes with the pieces of one keyed signal made one: an FSK burst reads as its two tones, what is
    between them and their skirts, side by side. Pieces switch together (`together`),
    lie no further apart than the widest of them (JOIN_GAP) and fill what they span (JOIN_FILL: a click across the band
    leaves narrow boxes switching together all over it); carriers of their own don't switch together, and a steady
    signal is never joined. Grown from the strongest, which
    stands clear of the noise (JOIN_SNR: weak wide boxes switching together are a click), the nearest first. -> the boxes, a joined one a copy of its
    strongest over them all"""
    s = settings.read
    narrow = lambda b: b.bursts and b.width <= s.JOIN_HZ
    left = sorted((b for b in sigs if narrow(b)), key=lambda b: -b.snr)
    out = [b for b in sigs if not narrow(b)]
    into = {} # a piece -> what it is now part of
    while left:
        first, left = left[0], left[1:]
        part, lo, hi, widest, filled = [first], first.lo, first.hi, first.width, first.width
        alike = [b for b in left if together(first.bursts, b.bursts)] if first.snr >= s.JOIN_SNR else []
        while alike:
            for b in sorted(alike, key=lambda b: max(b.lo - hi, lo - b.hi)):
                span = max(hi, b.hi) - min(lo, b.lo)
                inside = max(0.0, min(hi, b.hi) - max(lo, b.lo))
                if span <= s.JOIN_HZ and max(b.lo - hi, lo - b.hi) <= s.JOIN_GAP*max(widest, b.width) \
                        and filled + b.width - inside >= s.JOIN_FILL*span:
                    break
            else:
                break
            part.append(b)
            alike = [a for a in alike if a is not b]
            left = [a for a in left if a is not b]
            lo, hi = min(lo, b.lo), max(hi, b.hi)
            widest, filled = max(widest, b.width), filled + b.width - inside
        if len(part) == 1:
            out.append(first)
            continue
        m = copy.copy(first)
        power = sum(10**(b.snr/10)*b.width for b in part) # (each's, in noise densities x Hz)
        m.lo, m.hi, m.mid, m.width = lo, hi, (lo + hi)/2, hi - lo
        m.snr = float(10*np.log10(power/m.width))
        m.holds = 0
        if any(m.over is b for b in part):
            m.over = None
        into.update({id(b): m for b in part})
        out.append(m)
    for b in out: # (what stood on a piece stands on the whole)
        if b.over is not None and id(b.over) in into:
            b.over = into[id(b.over)]
    return _without_sidelobes(out)

def join_tones(c, sigs):
    """The boxes with the tones of one weak FSK signal made one: two weak boxes (JOIN_TONE_SNR: a strong tone shows its skirts) of the same strength (JOIN_TONE_DB), apart by
    JOIN_TONE_NEAR to JOIN_TONE_GAP of the wider (carriers side by side are nearer: tones leave a gap wider than themselves), with what lies between them over the floor by JOIN_TONE_K standard errors of its mean
    (the skirts of two tones: too weak per bin to show, over the gap not), steady or switching together. Weak boxes between them (the signal's own: the FM carrier's) are taken in; a box that is not weak stops the join. Carriers of their
    own leave the floor between them. Taken from the strongest, the nearest first; a joined box is a copy of the stronger over
    both. `c`: the spectrum read (its floor-relative power Z per bin)"""
    from ...math.spectral import periodogram_dof
    s = settings.read
    free = sorted((b for b in sigs if not b.holds and b.over is None and not b.line and b.snr <= s.JOIN_TONE_SNR),
                  key=lambda b: -b.snr)
    if len(free) < 2:
        return sigs
    gone, made = set(), []
    bin_at = lambda f: int(round(f/c.bin_hz)) + c.nfft//2
    for first in free:
        if id(first) in gone:
            continue
        part, lo, hi = [first], first.lo, first.hi
        grew = True
        while grew:
            grew = False
            for b in sorted(free, key=lambda b: max(b.lo - hi, lo - b.hi)):
                if id(b) in gone or b in part or abs(b.snr - first.snr) > s.JOIN_TONE_DB:
                    continue
                gap = max(b.lo - hi, lo - b.hi)
                wide = max(b.width, *(o.width for o in part)) # (the widest box, not the span the tones made: a third tone is as far from the two as from one)
                if gap < s.JOIN_TONE_NEAR*wide or gap > s.JOIN_TONE_GAP*wide or max(hi, b.hi) - min(lo, b.lo) > s.JOIN_HZ:
                    continue
                if b.lo >= hi:
                    g0, g1 = bin_at(hi), bin_at(b.lo)
                else:
                    g0, g1 = bin_at(b.hi), bin_at(lo)
                f0, f1 = (hi, b.lo) if b.lo >= hi else (b.hi, lo)
                between = [o for o in sigs if o is not b and o is not first and o not in part and o.lo < f1 and o.hi > f0]
                if any(id(o) in gone or o not in free for o in between): # (a box between that is no weak one: not tones; weak ones are the signal's own, taken in)
                    continue
                if g1 - g0 < 2 or (first.bursts and b.bursts and not together(first.bursts, b.bursts)):
                    continue
                z = float(np.mean(c.Z[g0:g1]))
                dof = periodogram_dof(c.nfft, c.hop, c.M, g1 - g0)
                if z - 1.0 < s.JOIN_TONE_K*np.sqrt(2.0/dof):
                    continue
                part.extend([b] + between)
                lo, hi = min(lo, b.lo), max(hi, b.hi)
                grew = True
                break
        if len(part) < 2:
            continue
        m = copy.copy(first)
        power = sum(10**(b.snr/10)*b.width for b in part)
        m.lo, m.hi, m.mid, m.width = lo, hi, (lo + hi)/2, hi - lo
        m.snr = float(10*np.log10(power/m.width))
        m.holds = 0
        gone.update(id(b) for b in part)
        made.append((part, m))
    if not made:
        return sigs
    out = [b for b in sigs if id(b) not in gone] + [m for _, m in made]
    return out

def join_halves(sigs):
    """The boxes with a burst cut in two made one, whatever its width: a flat one, read from the few frames it is on, is
    cut at a ripple. The pieces share an edge (HALF_GAP), are as strong (HALF_DB), stand clear of the noise (JOIN_SNR)
    and switch together; not those far under a burst on with them (SIDE_DB), which are about its skirts. For what follows signals through a stream (`rpps monitor`), where each piece would be
    another id: not part of a survey"""
    s = settings.read
    out, into, last = [], {}, None
    keyed = [b for b in sigs if b.bursts]
    for b in sorted(sigs, key=lambda b: b.lo):
        fits = b.bursts and b.over is None and b.snr >= s.JOIN_SNR \
            and not any(o.snr - b.snr >= s.SIDE_DB and together(o.bursts, b.bursts) for o in keyed)
        if fits and last is not None and abs(b.lo - last.hi) <= s.HALF_GAP*min(b.width, last.width) \
                and abs(b.snr - last.snr) <= s.HALF_DB and together(last.bursts, b.bursts):
            m = copy.copy(max(last, b, key=lambda x: x.snr))
            power = 10**(last.snr/10)*last.width + 10**(b.snr/10)*b.width
            m.lo, m.hi = last.lo, max(b.hi, last.hi)
            m.mid, m.width, m.holds = (m.lo + m.hi)/2, m.hi - m.lo, last.holds + b.holds
            m.snr = float(10*np.log10(power/(last.width + b.width)))
            into.update({id(last): m, id(b): m})
            out[next(i for i, x in enumerate(out) if x is last)] = m
            last = m
            continue
        out.append(b)
        if fits:
            last = b
    for b in out: # (what stood on a piece stands on the whole)
        while b.over is not None and id(b.over) in into:
            b.over = into[id(b.over)]
    return sorted(out, key=lambda b: b.mid)

def _without_sidelobes(sigs):
    """The boxes without a strong burst's sidelobes: far weaker than it (SIDE_DB), beside it or beside one of those
    (SIDE_GAP), no wider than it, and on only when it is. Both stand on the floor: what stands on another box has its SNR
    over that one, not to be compared"""
    s = settings.read
    on = lambda b: sum(t1 - t0 for t0, t1 in b.bursts)
    gone = set()
    floor = [b for b in sigs if b.bursts and b.over is None]
    for main in sorted(floor, key=lambda b: -b.snr):
        if id(main) in gone:
            continue
        lo, hi = main.lo, main.hi
        weak = [b for b in floor if b is not main and not b.holds and main.snr - b.snr >= s.SIDE_DB
                and min(b.hi, main.hi) - max(b.lo, main.lo) <= s.SIDE_GAP*b.width
                and b.width <= s.SIDE_WIDE*main.width and on(b) <= s.SIDE_LONGER*on(main)
                # (each time it is on, the burst is: one heard also when it is not is a signal of its own)
                and all(any(t0 < u1 and u0 < t1 for u0, u1 in main.bursts) for t0, t1 in b.bursts)]
        for b in sorted(weak, key=lambda b: abs(b.mid - main.mid)): # (outwards: each next to the last)
            if max(b.lo - hi, lo - b.hi) <= s.SIDE_GAP*main.width:
                lo, hi = min(lo, b.lo), max(hi, b.hi)
                gone.add(id(b))
    return [b for b in sigs if id(b) not in gone] # (what one stood on still holds it: its skirt is told by that)

def _band(X, Fs, mid, width):
    """The capture's spectrum X (one FFT of it, shared by every box) cut to `width` about `mid` [Hz] and brought to about
    1.3 x width: (samples centered on mid, their rate). Its bins nearest mid are kept and transformed back, the part of a
    bin left over taken out after: the same as shifting the samples by -mid, filtering and decimating, at the cost of
    the box's bins, not the capture's"""
    n = len(X)
    D = max(1, int(Fs/(1.3*width)))
    m = -(-n//D)
    k0 = int(round(mid*n/Fs))
    off = np.fft.fftfreq(m)*m # (the bins about the center, in IFFT order)
    f = off*Fs/n + (k0*Fs/n - mid)
    sel = X[(k0 + off).astype(np.int64) % n]*(np.abs(f) <= width/2)
    F = m*Fs/n
    y = ifft(sel)*(m/n)
    y *= np.exp(-2j*np.pi*(mid - k0*Fs/n)/F*np.arange(m))
    return y, F

def join_boxes(source, sigs, sv, samples=2**20, gap=0.25, same=0.01, spread=2.0, ofdm_gap=0.5):
    """One spread signal the survey cut into several boxes, profiled as one: the run of adjacent boxes (of the survey `sv`:
    gaps under `gap` of the narrower) round each signal of `sigs` whose cyclic spectra (rpps.analysis.spectrum.cyclic)
    show one rate, the same within `same`, at under 1/`spread` of each box's width. A linear carrier's box is about 1.2
    to 1.35 x its rate; a direct-sequence signal's spectrum has dips (an 802.11b Barker code sums to -1: a dip at its
    center) the survey splits it at, and every piece shows the spreading code's period (1 MHz, its 11 Mchip/s 4.4 x
    narrower than a piece). Carriers side by side at one rate each fill their own box, and stay apart. Returns `sigs`, a
    signal in such a run as a copy over the union (`merged`: the boxes' (mid, width) and the rate), once. Or OFDM on
    one subcarrier grid and symbol clock (`_one_ofdm`; gaps up to `ofdm_gap` of the wider: subcarriers left empty;
    `merged` then holds no rate). Or a box others stand on that is OFDM itself (`_ofdm_holders`: what stands on it is
    its own); `merged`'s third item says which"""
    if not sigs or not hasattr(source, "peek") or len(sv) < 2:
        return list(sigs)
    holders = [s for s in sigs if getattr(s, "holds", 0) and getattr(s, "width", None)]
    boxes = sorted((s for s in sv if getattr(s, "width", None) and not getattr(s, "holds", 0)), key=lambda s: s.mid)
    def cut(bs, g, of=min):
        out, cur = [], bs[:1]
        for b in bs[1:]:
            a = cur[-1]
            if b.lo - a.hi < g*of(a.width, b.width):
                cur.append(b)
            else:
                out.append(cur)
                cur = [b]
        return out + ([cur] if cur else [])
    keys = {(s.mid, s.width) for s in sigs}
    runs = [r for r in cut(boxes, ofdm_gap, max) if len(r) > 1 and any((q.mid, q.width) in keys for q in r)]
    if not runs and not holders:
        return list(sigs)
    try:
        x = np.asarray(source.peek(samples), dtype=np.complex128)
    except Exception:
        return list(sigs)
    if len(x) < 8192:
        return list(sigs)
    Fs = float(source.Fs)
    X = fft(x) # (once: each box is cut from it)
    union = {}
    _ofdm_holders(X, Fs, holders, sv, union)
    runs = [[b for b in r if (b.mid, b.width) not in union] for r in runs] # (a holder's own: taken)
    for r in runs:
        if len(r) < 2:
            continue
        got = _one_ofdm(X, Fs, r)
        if got is not None:
            for part in got:
                m = copy.copy(max(part, key=lambda b: getattr(b, "snr", None) or 0.0))
                m.lo, m.hi = min(b.lo for b in part), max(b.hi for b in part)
                m.mid, m.width = (m.lo + m.hi)/2, m.hi - m.lo
                m.merged = ([(b.mid, b.width) for b in part], None, "OFDM on one subcarrier grid and one symbol clock across them")
                for b in part:
                    union[(b.mid, b.width)] = m
            continue
        for r in cut(r, gap):
            if len(r) < 2:
                continue
            _spread(X, Fs, r, same, spread, union)
    out, seen = [], set()
    for s in sigs:
        m = union.get((s.mid, s.width))
        if m is None:
            out.append(s)
        elif id(m) not in seen:
            seen.add(id(m))
            out.append(m)
    return out

def _spread(X, Fs, r, same, spread, union):
    """join_boxes's spread-spectrum test on a run of boxes: into `union` when they show one rate far under their widths"""
    from ..spectrum.cyclic import features
    rates = []
    for b in r:
        y, F = _band(X, Fs, b.mid, b.width)
        try:
            f = features(y, F, orders=()) # (only the rate: no carrier lines)
        except ValueError:
            f = None
        rates.append(None if f is None else f.baud)
    if any(v is None for v in rates):
        return
    R = float(np.median(rates))
    if all(abs(v/R - 1) < same for v in rates) and all(b.width > spread*R for b in r):
        m = copy.copy(max(r, key=lambda b: getattr(b, "snr", None) or 0.0))
        m.lo, m.hi = min(b.lo for b in r), max(b.hi for b in r)
        m.mid, m.width = (m.lo + m.hi)/2, m.hi - m.lo
        m.merged = ([(b.mid, b.width) for b in r], R, f"each shows one rate, {R/1e3:.6g} kHz, far under its width (a "
                                                    "spreading code's period)")
        for b in r:
            union[(b.mid, b.width)] = m

def _ofdm_holders(X, Fs, holders, sv, union):
    """join_boxes's test on boxes others stand on: into `union`, with all that stands on it, one that is OFDM itself (a
    cyclic prefix over its whole band, rpps.analysis.spectrum.waveform.ofdm). An OFDM signal's pilots (LTE's
    reference signals, every 45 kHz) or a center boosted over the rest (its sync and broadcast channels) stand out of
    it as narrower boxes; a raised floor (a transponder's noise and intermodulation) has no prefix. The outermost that
    shows one is the signal"""
    from ..spectrum.waveform import ofdm
    def chain(b):
        o = getattr(b, "over", None)
        while o is not None:
            yield o
            o = getattr(o, "over", None)
    for h in sorted(holders, key=lambda b: sum(1 for _ in chain(b))): # (the outermost first)
        if (h.mid, h.width) in union:
            continue
        y, F = _band(X, Fs, h.mid, h.width)
        try:
            o = ofdm(y, F)
        except Exception:
            o = None
        if o is None or not o.tcp or len(y) < 4*o.tu*F:
            continue
        on = [b for b in sv if any(a is h for a in chain(b))]
        m = copy.copy(h)
        m.holds = 0
        m.merged = ([(b.mid, b.width) for b in [h] + on], None,
                    f"OFDM (a cyclic prefix, Tu {o.tu*1e6:.4g} us) under the {len(on)} boxes on it: they are its own")
        for b in [h] + on:
            union[(b.mid, b.width)] = m

def _one_ofdm(X, Fs, run, grid=0.05, clock=0.05, bin_s=0.5e-6):
    """The runs of `run` (adjacent boxes, in order; X: the capture's spectrum) that are one OFDM signal: [[boxes]] of two or more, None when no two
    are. Each box's cyclic prefix (rpps.analysis.spectrum.waveform.ofdm) gives its Tu (a system's, when one fits), and
    its correlation at Tu (an exact lag: a phase ramp in frequency) the subcarriers' offset, modulo their spacing, from
    the capture's center (the box's shift added back), and when its symbols start: that correlation's magnitude pulses
    in each prefix. Boxes of one signal share the Tu, the offset (to `grid` of a spacing) and the pulses (their
    envelopes, in `bin_s` bins, correlate over `clock`). Carriers side by side keep their own grid (a channel raster of
    100 kHz on 15 kHz subcarriers, of 10 MHz LTE carriers 9.9 MHz apart, keeps one grid: the clock tells them) and,
    from different transmitters, their own symbol clock. Not told apart: carriers of one site, time aligned, a gap
    narrower than the gap join_boxes allows between them. A box between two that agree, too narrow to show a prefix, goes
    with them"""
    from ..spectrum.waveform import numerologies, ofdm
    rows = {name: (tu*1e-6, cp*1e-6) for name, tu, cp in numerologies()}
    reads = []
    for b in run:
        y, F = _band(X, Fs, b.mid, b.width)
        try:
            o = ofdm(y, F)
        except Exception:
            o = None
        if o is None or not o.tcp or len(y) < 4*o.tu*F:
            reads.append(None)
            continue
        sys_ = rows.get(o.systems[0][0]) if o.systems else None
        tu, tcp = sys_ if sys_ is not None and abs(sys_[0]/o.tu - 1) < 0.005 else (o.tu, o.tcp)
        f = np.fft.fftfreq(len(y), 1/F)
        later = ifft(fft(y)*np.exp(2j*np.pi*f*tu)) # y(t + Tu)
        c = (y*np.conj(later))[:len(y) - int(np.ceil(tu*F))]
        off = (-np.angle(np.sum(c))/(2*np.pi*tu) + b.mid) % (1/tu)
        C = max(1, int(round(tcp*F)))
        env = np.abs(np.convolve(c, np.ones(C)/C, mode="same")) # (in a prefix it adds up, elsewhere it doesn't)
        k = (np.arange(len(env))/F/bin_s).astype(np.int64)
        e = np.bincount(k, env)/np.maximum(np.bincount(k), 1)
        reads.append((tu, off, sys_ is not None, e))
    def same(a, b):
        if a is None or b is None or abs(a[0]/b[0] - 1) > 0.01:
            return False
        if a[2] and b[2]: # (the grid, with a system's exact Tu; an estimated one turns the phase across the box)
            df = 1/a[0]
            if abs((a[1] - b[1] + df/2) % df - df/2)*a[0] >= grid:
                return False
        n = min(len(a[3]), len(b[3])) - 2
        if n < 64:
            return False
        u, v = a[3][1:n] - a[3][1:n].mean(), b[3][1:n] - b[3][1:n].mean()
        r = float(np.dot(u, v)/max(np.sqrt(np.dot(u, u)*np.dot(v, v)), 1e-300))
        return r > clock
    out, cur, last = [], [], None
    def close():
        while cur and reads[run.index(cur[-1])] is None:
            cur.pop()
        if len(cur) > 1:
            out.append(list(cur))
    for b, rd in zip(run, reads):
        if rd is None:
            if cur:
                cur.append(b) # (held: kept if a box that agrees follows)
            continue
        if cur and last is not None and same(last, rd):
            cur.append(b)
        else:
            close()
            cur[:] = [b]
        last = rd
    close()
    return out or None
