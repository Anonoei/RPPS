"""Interpolation"""
import numpy as np
from .. import _strings
_s = _strings.of(__name__)

def parabolic_offset(a, b, c, peak_only=False, clip=None):
    """Vertex offset of the parabola through three equally spaced samples a, b, c (b in the middle), in their spacing:
    -0.5..0.5 when b is the largest

    peak_only: 0 unless the parabola has a maximum (a straight line or a dip has no peak to move to)
    clip: the offset held within +-clip, for a b that may not be the largest"""
    den = a - 2*b + c
    if den == 0 or (peak_only and den > 0):
        return 0.0
    offset = 0.5*(a - c)/den
    return offset if clip is None else min(max(offset, -clip), clip)

def peak(spec, circular=False, log=True):
    """Index of the largest value of a spectrum, and the sub-bin offset from a parabola through its neighbours

    log: fit the parabola to log(spec), the right model for a spectral line
    circular: the spectrum wraps around (an FFT), so the neighbours of the end bins are the other end
    Returns (k, offset), the peak is at k + offset. A peak on the end bin of a non-circular spectrum gets offset 0.
    """
    spec = np.asarray(spec)
    k = int(np.argmax(spec))
    n = len(spec)
    if not circular and not 0 < k < n - 1:
        return k, 0.0
    a, b, c = spec[(k - 1) % n], spec[k], spec[(k + 1) % n]
    if log:
        a, b, c = np.log(a + 1e-30), np.log(b + 1e-30), np.log(c + 1e-30)
    return k, parabolic_offset(a, b, c)

# ---- Fractional delay: x at non-integer positions

REACH = 6 # Samples a fractional interpolator reads on each side of floor(t) at most (12 taps): what a stream keeps

_PHASES = 32 # Rows of a windowed-sinc table: fractional offsets k/32, blended linearly between neighbours
_TABLES = {}

def _sinc_table(taps):
    """Windowed-sinc fractional delay filters, (phases + 1, taps): row k delays by k/phases, taps n = 1-taps/2 .. taps/2"""
    if taps not in _TABLES:
        n = np.arange(1 - taps//2, taps//2 + 1)
        d = n[None, :] - (np.arange(_PHASES + 1)/_PHASES)[:, None]
        beta = taps/2 # Kaiser over |d| <= taps/2: 8 taps -40 dB or better to 0.34 cycles a sample (2 sps, roll-off 0.35), 12 taps -57 dB
        w = np.i0(beta*np.sqrt(np.clip(1 - (d/(taps/2))**2, 0, None)))/np.i0(beta)
        _TABLES[taps] = (np.sinc(d)*w, n)
    return _TABLES[taps]

def upsampled(x, a, b, base=0, u=2):
    """x at a, a + 1/u, a + 2/u, ... up to b - REACH (its positions are absolute: x[0] is position `base`), band limited
    (the 12-tap windowed sinc at each k/u of a sample: fixed FIRs, one a phase). u divides _PHASES (2, 4, 8...). Before
    x's start it reads zeros"""
    if u < 1 or _PHASES % u:
        raise ValueError(_s.upsampled_u_must_divide(u=u, phases=_PHASES))
    tab, n = _sinc_table(2*REACH)
    lo = a + n[0]
    x = np.asarray(x)
    pre = max(0, base - lo)
    ext = x[max(lo - base, 0):b - base]
    if pre:
        ext = np.concatenate((np.zeros(pre, x.dtype), ext))
    K = max(len(ext) - (len(n) - 1), 0) # len b - a - REACH
    out = np.empty(u*K, np.result_type(x.dtype, np.complex128) if x.dtype.kind == "c" else np.float64)
    out[0::u] = ext[-n[0]:-n[0] + K]
    for k in range(1, u): # x(i + k/u) = sum_n h[n] x[i + n], n = 1-REACH .. REACH
        out[k::u] = np.convolve(ext, tab[_PHASES*k//u][::-1], "valid")[:K]
    return out

def fractional_edge(x, t, taps=4):
    """`fractional` where t may be near either end of x: the samples beyond them are zeros (a stream's start or its
    flushed end, as a filter's history is)"""
    t = np.asarray(t, dtype=np.float64)
    if not len(t) or (np.floor(t.min()) - REACH + 1 >= 0 and np.floor(t.max()) + REACH < len(x)):
        return fractional(x, t, taps) # (within x: nothing to pad)
    x = np.asarray(x)
    near = 4*REACH # (samples an end's positions are read from: only these are copied, however long x is)
    if len(x) <= near:
        return fractional(np.pad(x, REACH), t + REACH, taps)
    i = np.floor(t)
    head, tail = i - REACH + 1 < 0, i + REACH >= len(x)
    first = len(x) - near
    parts = [(head, np.pad(x[:near], REACH), t[head] + REACH), (tail, np.pad(x[first:], REACH), t[tail] - first + REACH),
             (~(head | tail), x, t[~(head | tail)])]
    got = [(at, fractional(seg, u, taps)) for at, seg, u in parts if len(u)]
    out = np.empty(len(t), dtype=np.result_type(*(v for _, v in got)))
    for at, v in got:
        out[at] = v
    return out

def fractional(x, t, taps=4):
    """x (complex or real) at the fractional positions t. taps 4: cubic Lagrange through x[i-1 .. i+2], i = floor(t);
    taps 8, 12...: a windowed sinc over x[i+1-taps/2 .. i+taps/2] (a band-limited interpolator: the error of the matched
    filter's output at 2 samples per symbol is -44 dB with 8 taps and -56 dB with 12, against -26 dB cubic)"""
    t = np.asarray(t, dtype=np.float64)
    if taps == 4 and len(t) and np.asarray(x).dtype in (np.complex64, np.complex128):
        from .. import _accel
        if _accel.native is not None: # The four products a position in C++, in double (the lines below are its reference)
            return _accel.native.cubic_read(np.ascontiguousarray(x), np.ascontiguousarray(t))
    i = np.floor(t).astype(np.int64)
    u = t - i
    if taps == 4:
        c = (-u*(u - 1)*(u - 2)/6, (u + 1)*(u - 1)*(u - 2)/2, -(u + 1)*u*(u - 2)/2, (u + 1)*u*(u - 1)/6)
        return c[0]*x[i - 1] + c[1]*x[i] + c[2]*x[i + 1] + c[3]*x[i + 2]
    if taps//2 > REACH or taps % 2:
        raise ValueError(_s.taps_is_4_or_an_even(reach=2 * REACH, taps=taps))
    tab, n = _sinc_table(taps)
    from .. import _accel
    if _accel.native is not None and np.asarray(x).dtype == np.complex64: # Two short dot products a position, in C++
        return _accel.native.fractional_read(x, t, tab, int(n[0]))
    p = u*_PHASES
    k = np.minimum(np.floor(p).astype(np.int64), _PHASES - 1)
    a = (p - k)[:, None]
    h = (1 - a)*tab[k] + a*tab[k + 1]
    return np.sum(h*np.asarray(x)[i[:, None] + n[None, :]], axis=1)

def interpolate(x, pos, taps=16, chunk=1 << 16):
    """x at fractional sample positions pos (Kaiser-windowed sinc, `taps` long; x band-limited below Fs/2; outside x
    is 0), `chunk` positions at a time"""
    x = np.asarray(x, dtype=np.complex128)
    pos = np.asarray(pos, dtype=np.float64)
    k = np.arange(-taps//2 + 1, taps//2 + 1)
    half = taps/2
    out = np.empty(len(pos), np.complex128)
    for a in range(0, len(pos), chunk):
        p = pos[a:a + chunk]
        i0 = np.floor(p).astype(np.int64)
        d = k[None, :] - (p - i0)[:, None]
        w = np.sinc(d)*np.i0(6.0*np.sqrt(np.clip(1 - (d/half)**2, 0, None)))/np.i0(6.0)
        idx = i0[:, None] + k[None, :]
        valid = (idx >= 0) & (idx < len(x))
        out[a:a + chunk] = np.sum(np.where(valid, x[np.clip(idx, 0, max(len(x) - 1, 0))], 0)*w, axis=1)
    return out
