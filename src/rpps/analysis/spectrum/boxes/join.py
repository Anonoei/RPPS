"""Boxes that are one signal, joined: a spread signal the finder cut at its dips, an OFDM signal cut into blocks, an
OFDM signal whose pilots stand out of it"""
import copy

import numpy as np
from ....math.fft import fft, ifft

def _band(X, Fs, mid, width):
    """The capture's spectrum X (one FFT of it, shared by every box) cut to `width` about `mid` [Hz] and brought to about
    1.3 x width: (samples centred on mid, their rate). Its bins nearest mid are kept and transformed back, the part of a
    bin left over taken out after: the same as shifting the samples by -mid, filtering and decimating, at the cost of
    the box's bins, not the capture's"""
    n = len(X)
    D = max(1, int(Fs/(1.3*width)))
    m = -(-n//D)
    k0 = int(round(mid*n/Fs))
    off = np.fft.fftfreq(m)*m # (the bins about the centre, in IFFT order)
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
    centre) the survey splits it at, and every piece shows the spreading code's period (1 MHz, its 11 Mchip/s 4.4 x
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
    from ..cyclic import features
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
    reference signals, every 45 kHz) or a centre boosted over the rest (its sync and broadcast channels) stand out of
    it as narrower boxes; a raised floor (a transponder's noise and intermodulation) has no prefix. The outermost that
    shows one is the signal"""
    from ..waveform import ofdm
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
    the capture's centre (the box's shift added back), and when its symbols start: that correlation's magnitude pulses
    in each prefix. Boxes of one signal share the Tu, the offset (to `grid` of a spacing) and the pulses (their
    envelopes, in `bin_s` bins, correlate over `clock`). Carriers side by side keep their own grid (a channel raster of
    100 kHz on 15 kHz subcarriers, of 10 MHz LTE carriers 9.9 MHz apart, keeps one grid: the clock tells them) and,
    from different transmitters, their own symbol clock. Not told apart: carriers of one site, time aligned, a gap
    narrower than the gap join_boxes allows between them. A box between two that agree, too narrow to show a prefix, goes
    with them"""
    from ..waveform import ofdm, numerologies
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
