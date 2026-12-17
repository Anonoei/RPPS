"""GMSK and SOQPSK: binary continuous-phase modulation demodulated offline by a per-survivor detector, blind to timing and
carrier

    r = rp.analysis.modulation.cpm.demodulate(x, Fs, "gmsk/bt0p3")          # or "soqpsk/tg", "soqpsk/rect", "fsk/msk" ...
    r.bits, r.baud, r.cfo, r.match                              # bits, symbol rate, carrier offset (Hz), fit 0..1
    best = rp.analysis.modulation.cpm.identify(x, Fs)                      # [(match, scheme)], best first: which pulse it is

The modulations are the data path's definitions (config/cpm: rpps.wave.cpm, whose transmitter makes test signals:
`rp.wave.cpm.load("soqpsk/tg").modulate(bits, 8)`). This detector takes those with h = 1/2, a binary alphabet and at
most a precoder that is one map of two symbols' memory; `SCHEMES` lists the ones `identify` tries. For a receiver in
a stream, soft output, M-ary or multi-h, use `rp.sync.CPMSync` and `rp.wave.CPMDemod`: it needs no blind search and is
many times faster; this one finds the symbol rate itself and its carrier loops, one a survivor, run symbol by symbol.

SOQPSK's precoder gives the same symbols for the bits, their complement, and (with the other parity) the bits with every
other one inverted: the signal can't tell these four apart, so SOQPSK bits come out up to that (a frame word settles it).

The detector is a Viterbi search with per-survivor processing (Raheli, Polydoros & Tzou 1995): a trellis state is the
last S bits; each survivor carries the older symbols of the pulse's tail, its settled phase, and its own second-order
carrier loop (the error is the angle of its branch correlation), so a carrier offset left by the coarse estimate, a
pulse longer than S symbols (SOQPSK-TG's 8) and the phase all need no states of their own. Branch metric: Re sum
r(t) conj(s(t)) over the symbol at `ns` samples a symbol. `match` is the best path's metric over sqrt(energy of r x
energy of s): 1 for a clean signal of exactly this scheme; a wrong pulse, rate or timing scores lower, which is how
`identify` tells the schemes apart.

Front end (what `demodulate` does before the detector):
  lines    for h = 1/2, x^2 has lines at 2 fc +- baud/2 (MSK's two tones squared; weaker under a Gaussian or TG pulse):
           the strongest pair gives the symbol rate (their spacing) and the carrier (their middle, halved)
  rate     without the lines, rpps.analysis.modulation.fsk.analyze's (or `baud` given: then the pair is looked for baud apart)
  carrier  without the lines, the median instantaneous frequency
  timing   the detector run at every 1/ns of a symbol on a stretch; the best metric wins. On a
           long record, stretches across it are timed too and a line through them corrects the symbol clock (ppm)
Limits: h = 1/2 binary CPM only; the coarse carrier must leave under about baud/50 for the loop (`loop`) to pull in;
the bits of a spectrally inverted signal come out inverted.
"""
from typing import Any
import numpy as np

from ...math.interp import interpolate, parabolic_offset
from ...wave.cpm import Modulation, load

from ... import _accel
from ...math.fft import fft
from ... import _strings
_s = _strings.of(__name__)

SCHEMES = ("fsk/msk", "gmsk/bt0p25", "gmsk/bt0p3", "gmsk/bt0p5", "gmsk/gsm", "soqpsk/rect", "soqpsk/tg")
_LOADED = {}
H = 0.5 # the detector's modulation index

def _scheme(name):
    """The modulation `name` (or one given), checked to be one this detector takes"""
    mod = name if isinstance(name, Modulation) else _LOADED.get(name)
    if mod is None:
        mod = _LOADED[name] = load(name)
    pre = mod.precoder
    if mod.M != 2 or [str(h) for h in mod.h] != ["1/2"] or (pre is not None and (
            len(pre.stages) != 1 or pre.stages[0][0] != "map" or pre.stages[0][1] > 2 or pre.period > 2)):
        raise ValueError(_s.cpm_is_not_binary_h(mod_name=mod.name))
    return mod

def phase_table(name, ns):
    """Q (L, ns): 2 pi h q((j + n/ns) T) at sample n of a symbol for the symbol j symbols back"""
    mod = _scheme(name)
    return np.pi*mod.q(np.arange(ns)[None, :]/ns + np.arange(mod.L)[:, None])

def alpha_table(name):
    """atab (2, 8) int8: alpha_k for (k's parity, b_k + 2 b_{k-1} + 4 b_{k-2})"""
    mod = _scheme(name)
    i = np.arange(8)
    if mod.precoder is None:
        return np.tile(2*(i & 1) - 1, (2, 1)).astype(np.int8)
    _, mem, tab = mod.precoder.stages[0]
    return np.stack([tab[p % len(tab), i % (1 << (mem + 1))] for p in range(2)]).astype(np.int8)

def _mlse_python(r, Q, atab, S, parity, loop):
    """Reference per-survivor Viterbi (see the module); the C++ kernel `cpm_mlse` is the same loop"""
    L, ns = Q.shape
    n = len(r)//ns
    N = 1 << S
    k1, k2 = loop
    hpi = np.pi*H
    M = np.zeros(N)
    phi = np.zeros(N)
    psi = 2*np.pi*np.arange(N)/N # survivors start at phases around the circle: the loop pulls the right one in
    nu = np.zeros(N)
    Lh = max(L - 1, 1)
    ah = np.zeros((N, Lh))
    prev = np.zeros((n, N), np.int32)
    st = np.arange(N)
    b1 = (st & 1)
    b2 = (st >> 1) & 1
    for k in range(n):
        rk = r[k*ns:(k + 1)*ns]
        par = (k + parity) & 1
        # windows W (N, 2, L): alpha_k for b = 0, 1, then the survivor's alpha_{k-1} ... alpha_{k-L+1}
        an = atab[par][np.arange(2)[None, :] + 2*b1[:, None] + 4*b2[:, None]].astype(np.float64) # (N, 2)
        W = np.empty((N, 2, L))
        W[:, :, 0] = an
        if L > 1:
            W[:, :, 1:] = ah[:, None, :L - 1]
        theta = phi[:, None, None] + psi[:, None, None] + np.einsum("sbj,jn->sbn", W, Q)
        c = np.sum(rk[None, None, :]*np.exp(-1j*theta), axis=2) # (N, 2)
        m = M[:, None] + c.real
        t = np.arange(N)
        p0 = t >> 1
        p1 = p0 | (N >> 1)
        bb = t & 1
        m0, m1 = m[p0, bb], m[p1, bb]
        win = np.where(m0 >= m1, p0, p1)
        prev[k] = win
        cw = c[win, bb]
        e = np.angle(cw)
        nphi = phi[win] + hpi*W[win, bb, L - 1]
        npsi = psi[win] + k1*e + nu[win]
        nnu = nu[win] + k2*e
        nah = np.empty_like(ah)
        nah[:, 0] = an[win, bb]
        if Lh > 1:
            nah[:, 1:] = ah[win, :Lh - 1]
        M, phi, psi, nu, ah = m[win, bb], np.mod(nphi, 2*np.pi), np.mod(npsi, 2*np.pi), nnu, nah
        b2 = b1[win]
        b1 = bb.copy()
    s = int(np.argmax(M))
    best = float(M[s])
    bits = np.zeros(n, np.uint8)
    for k in range(n - 1, -1, -1):
        bits[k] = s & 1
        s = int(prev[k, s])
    return bits, best

def mlse(r, name, ns, parity=0, S=None, loop=(0.08, 0.002)):
    """Bits of r: samples at ns a symbol, sample 0 at a symbol's start, carrier near 0. S: trellis state bits (default
    3; at least 2, the SOQPSK precoder's memory). loop: (k1, k2) of each survivor's carrier loop, per symbol.
    Returns (bits, match)"""
    r = np.ascontiguousarray(r, dtype=np.complex128)
    Q = np.ascontiguousarray(phase_table(name, ns))
    atab = np.ascontiguousarray(alpha_table(name))
    S = (3 if _scheme(name).L <= 4 else 5) if S is None else max(2, int(S))
    n = len(r)//ns
    if n < 1:
        raise ValueError(_s.fewer_samples_than_a_symbol())
    r = r[:n*ns]
    nat = _accel.native
    if nat is not None:
        bits, best = nat.cpm_mlse(r, Q, atab, S, int(parity), float(loop[0]), float(loop[1]))
        bits = np.asarray(bits)
    else:
        bits, best = _mlse_python(r, Q, atab, S, int(parity), loop)
    match = best/np.sqrt(np.sum(np.abs(r)**2)*n*ns)
    return bits, float(match)

def _peak(P, f, i):
    """f at bin i refined by a parabola through its neighbors"""
    n = len(P)
    a, b, c = P[(i - 1) % n], P[i], P[(i + 1) % n]
    return f[i] + parabolic_offset(a, b, c, peak_only=True)*(f[1] - f[0])

def square_lines(x, Fs, baud=None, min_ratio=10.0, top=12):
    """The x^2 line pair of an h = 1/2 CPM signal (see the module): (baud, cfo, ratio), ratio the weaker line over the
    spectrum's median (power); None when there is no pair over min_ratio. baud given: the pair is looked for that far
    apart"""
    x = np.asarray(x, dtype=np.complex128)
    nfft = min(1 << int(np.ceil(np.log2(max(len(x), 1024)))), 1 << 22)
    y = x[:nfft]**2
    P = np.abs(fft(y*np.hanning(len(y)), nfft))**2
    f = np.fft.fftfreq(nfft, 1/Fs)
    med = float(np.median(P))
    if baud is not None:
        d = int(round(baud/(Fs/nfft)))
        Pm = np.minimum(P, np.roll(P, -d)) # the weaker of the lines at f and f + baud
        k = int(np.argmax(Pm))
        if Pm[k] < min_ratio*med:
            return None
        f1, f2 = _peak(P, f, k), _peak(P, f, (k + d) % nfft)
        return float(baud), float((f1 + f2)/4), float(Pm[k]/med)
    # every local maximum over min_ratio, strongest first; the pair whose weaker line is strongest
    loc = np.flatnonzero((P > np.roll(P, 1)) & (P >= np.roll(P, -1)) & (P > min_ratio*med))
    loc = loc[np.argsort(-P[loc])][:top]
    best = None
    for i in range(len(loc)):
        for j in range(i + 1, len(loc)):
            a, b = loc[i], loc[j]
            w = min(P[a], P[b])
            if abs(f[a] - f[b]) > 8*Fs/nfft and (best is None or w > best[0]):
                best = (w, a, b)
    if best is None:
        return None
    w, a, b = best
    f1, f2 = _peak(P, f, a), _peak(P, f, b)
    return float(abs(f1 - f2)), float((f1 + f2)/4), float(w/med)

class CPM:
    """Result of `demodulate`: bits, scheme, baud (Hz, clock-corrected), cfo (Hz), tau (s: the first symbol's start),
    match (0..1), lines (the weaker x^2 line over the spectrum's median; 0 when rate and carrier came from the
    instantaneous frequency instead)"""
    __slots__ = ("bits", "scheme", "baud", "cfo", "tau", "match", "lines")
    bits: Any; scheme: Any; baud: Any; cfo: Any; tau: Any; match: Any; lines: Any
    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))

    def __str__(self):
        return (f"{self.scheme}: {len(self.bits)} bits at {self.baud:.2f} Bd, carrier {self.cfo:+.1f} Hz, match "
                f"{self.match:.3f}")

    __repr__ = __str__

def _symbols(x, Fs, baud, ns, tau, n, rate=1.0):
    """x at ns samples a symbol from time tau (s), n symbols, the symbol clock scaled by `rate`"""
    pos = (tau + np.arange(n*ns)/(ns*baud*rate))*Fs
    return interpolate(x, pos)

def _time(x, Fs, baud, name, ns, t0, n, S, loop):
    """(match, tau) best over tau in [t0, t0 + T) at 1/ns of a symbol, on n symbols"""
    best = (-np.inf, t0)
    for j in range(ns):
        tau = t0 + j/(ns*baud)
        _, m = mlse(_symbols(x, Fs, baud, ns, tau, n), name, ns, 0, S, loop)
        if m > best[0]:
            best = (m, tau)
    return best

def front(x, Fs, baud=None):
    """(baud, cfo, lines) of an h = 1/2 CPM signal: the x^2 pair, else fsk.analyze's rate and the median frequency"""
    sq = square_lines(x, Fs, baud)
    if sq is not None:
        return sq
    if baud is None:
        from . import fsk
        r = fsk.analyze(x, Fs, force=True)
        if r.baud is None:
            raise ValueError(_s.no_symbol_rate_no_x(r_why=r.why))
        baud = r.baud
    ph = np.angle(x[1:]*np.conj(x[:-1]))
    return float(baud), float(np.median(ph)*Fs/(2*np.pi)), 0.0

def demodulate(x, Fs, scheme="gmsk/bt0p3", baud=None, ns=8, S=None, loop=(0.08, 0.002), train=1500, clock=True):
    """Bits of a GMSK / SOQPSK signal x (complex baseband at Fs, a channel around it; see the module). baud: the symbol
    rate when known. train: symbols the timing search runs on. clock: correct the symbol clock from stretches across a
    long record. Returns CPM"""
    _scheme(scheme)
    x = np.asarray(x, dtype=np.complex128)
    baud, cfo, lines = front(x, Fs, baud)
    x = x*np.exp(-2j*np.pi*cfo*np.arange(len(x))/Fs)
    sps = Fs/baud
    nsym = int((len(x) - 16)/sps) - 2
    if nsym < 8:
        raise ValueError(_s.fewer_than_8_symbols())
    T = 1/baud
    m, tau = _time(x, Fs, baud, scheme, ns, 8/Fs, min(train, nsym), S, loop)
    rate = 1.0
    if clock and nsym > 4*train:
        # time stretches across the record; a line through their starts (in symbols) is the clock error
        starts = np.linspace(0, nsym - train - 2, 5).astype(int)
        taus = []
        for s0 in starts:
            _, tt = _time(x, Fs, baud, scheme, ns, tau + s0*T - T/2, train, S, loop)
            taus.append(tt - tau - s0*T)
        taus = np.unwrap(np.array(taus)*2*np.pi/T)*T/(2*np.pi)
        slope = np.polyfit(starts*T, taus, 1)[0] # seconds of drift a second
        rate = 1/(1 + slope)
    n = int((len(x)/Fs - tau - 16/Fs)*baud*rate) - 1
    bits, match = mlse(_symbols(x, Fs, baud, ns, tau, n, rate), scheme, ns, 0, S, loop)
    return CPM(bits=bits, scheme=scheme, baud=baud*rate, cfo=cfo, tau=tau, match=match, lines=lines)

def identify(x, Fs, baud=None, schemes=None, n=1500, ns=8):
    """Which scheme fits x best: [(match, scheme)] best first, each timed on its own over n symbols"""
    x = np.asarray(x, dtype=np.complex128)
    baud, _, _ = front(x, Fs, baud)
    x = x[:int((n + 40)*Fs/baud)]
    out = []
    for name in schemes or SCHEMES:
        r = demodulate(x, Fs, name, baud, ns=ns, train=n, clock=False)
        out.append((r.match, name))
    return sorted(out, key=lambda t: -t[0])
