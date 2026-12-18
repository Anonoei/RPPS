import numpy as np

from ... import _strings
from .filter import FIR

_s = _strings.of(__name__)

def rrc_pulse(t, beta=0.35):
    """Root-raised-cosine pulse, t in symbols. Handles the t=0 and |t|=1/(4*beta) limits"""
    t = np.asarray(t, dtype=np.float64)
    if beta == 0:
        return np.sinc(t)
    out = np.empty_like(t)
    at0 = np.abs(t) < 1e-9
    atS = np.abs(np.abs(t) - 1/(4*beta)) < 1e-9
    rest = ~(at0 | atS)
    out[at0] = 1.0 + beta*(4/np.pi - 1)
    out[atS] = beta/np.sqrt(2) * (
        (1 + 2/np.pi) * np.sin(np.pi/(4*beta)) + (1 - 2/np.pi) * np.cos(np.pi/(4*beta))
    )
    tr = t[rest]
    out[rest] = (np.sin(np.pi*tr*(1 - beta)) + 4*beta*tr*np.cos(np.pi*tr*(1 + beta))) \
        / (np.pi*tr*(1 - (4*beta*tr)**2))
    return out

class ShapingFilter(FIR):
    __slots__ = ("pulse")
    def make_taps(self, meta):
        return self.pulse
    def run(self, samples):
        """One-shot (stateless) filtering"""
        return np.convolve(samples, self.pulse, mode="same")

def _centred(taps, sps):
    """Time axis, in symbols, of `taps` samples centered on the middle of the pulse"""
    return (np.arange(taps) - (taps - 1)/2)/sps

def _default_taps(sps, span=25):
    taps = int(round(sps*span))
    return taps | 1 # Odd, so there is a center tap

def rc_pulse(t, beta=0.35):
    """Raised-cosine pulse, t in symbols. Handles the |t| = 1/(2*beta) limit"""
    t = np.asarray(t, dtype=np.float64)
    if beta == 0:
        return np.sinc(t)
    den = 1 - (2*beta*t)**2
    sing = np.abs(den) < 1e-9
    safe = np.where(sing, 1.0, den)
    out = np.sinc(t)*np.cos(np.pi*beta*t)/safe
    out[sing] = np.pi/4*np.sinc(1/(2*beta))
    return out

class ShapingRRC(ShapingFilter):
    def __init__(self, taps, sps, beta=0.35, gain=1.0):
        """Root-Raised Cosine shaping
        taps: number of taps for FIR (None: 25 symbols)
        sps: samples per symbol (sample width for 0 ISI)
        beta: roll off factor [0.35, 0 <= beta <= 1]
        gain: filter gain [1]
        """
        taps = _default_taps(sps) if taps is None else int(taps)
        self.pulse = gain/sps*rrc_pulse(_centred(taps, sps), beta)

def inverse_sinc(pulse, sps, band):
    """The pulse with x / sin x over |f| < band symbol rates (the rest as it is), its length kept: a transmit filter that
    makes up for the receiver's integration over a symbol (NXDN's)"""
    pulse = np.asarray(pulse, np.float64)
    n = max(4096, 1 << int(np.ceil(np.log2(8*len(pulse)))))
    f = np.fft.fftfreq(n, 1/sps)
    spec = np.fft.fft(np.roll(np.pad(pulse, (0, n - len(pulse))), -(len(pulse)//2)))
    h = np.fft.fftshift(np.fft.ifft(spec/np.where(np.abs(f) < band, np.sinc(f), 1.0)).real)
    return h[n//2 - len(pulse)//2:n//2 - len(pulse)//2 + len(pulse)]

class ShapingRC(ShapingFilter):
    def __init__(self, taps, sps, beta=0.35, gain=1.0):
        """Raised Cosine shaping
        taps: number of taps for FIR (None: 25 symbols)
        sps: samples per symbol (sample width for 0 ISI)
        beta: roll off factor [0.35, 0 <= beta <= 1]
        gain: filter gain [1]
        """
        taps = _default_taps(sps) if taps is None else int(taps)
        self.pulse = gain*rc_pulse(_centred(taps, sps), beta)

class ShapingSinc(ShapingFilter):
    def __init__(self, taps, sps, gain=1.0):
        t = np.arange(-taps//2,taps//2)/sps
        h = np.sinc(t)
        self.pulse = gain*h

class ShapingRect(ShapingFilter):
    def __init__(self, taps, sps, gain=1.0):
        h = np.ones(taps)
        self.pulse = gain*h


class ShapingHalfSine(ShapingFilter):
    def __init__(self, sps, gain=1.0):
        """Half-sine pulse lasting one symbol: sin(pi*n/sps) for n = 0..sps, so the ends are zero and, for an even sps, the center
        is a whole sample (sps + 1 taps, peak `gain`). On both rails of O-QPSK (staggered by half a symbol) it is MSK
        sps: samples per symbol"""
        sps = int(round(sps))
        if sps < 2:
            raise ValueError(_s.a_half_sine_pulse_needs_at(sps=sps))
        self.pulse = gain*np.sin(np.pi*np.arange(sps + 1)/sps)

class ShapingGaussian(ShapingFilter):
    def __init__(self, sps, bt=0.5, span=4, gain=1.0):
        """Gaussian-filtered rectangle: the frequency pulse of GMSK and GFSK, from a held level of one symbol
        sps: samples per symbol. bt: 3 dB bandwidth times the symbol period (BLE 0.5, GSM 0.3). span: symbols the Gaussian covers
        The taps sum to `sps`, so a level held for a symbol comes out as that level: zero-stuff each symbol to `sps` samples,
        then filter, and the shaped signal integrates (rp.wave.FM) to the phase the modulation index asks for"""
        sps = int(round(sps))
        sigma = np.sqrt(np.log(2))/(2*np.pi*bt)*sps # Samples: the Gaussian whose 3 dB bandwidth is bt/T
        n = int(round(span*sps)) | 1
        g = np.exp(-0.5*((np.arange(n) - (n - 1)/2)/sigma)**2)
        g /= g.sum()
        self.pulse = gain*np.convolve(np.ones(sps), g)

# ---- Frequency pulses: the pulse g(t) of a continuous-phase modulation (rpps.wave.cpm), t in symbols from its start

def _rect(obj, t, L):
    return np.ones_like(t)

def _gaussian(obj, t, L):
    from math import erf
    s = np.sqrt(np.log(2))/(2*np.pi*obj.get("bt", 0.5))*np.sqrt(2)
    e = np.vectorize(erf, otypes=[float])
    c = t - L/2 # centred
    return 0.5*(e((c + 0.5)/s) - e((c - 0.5)/s))

def _lrc(obj, t, L):
    return 1 - np.cos(2*np.pi*t/L)

def _wsrc(obj, t, L):
    """u = t / 2, t from the center (the definition counts t / 2T, T the symbol)"""
    rho, B, T1, T2 = obj["rho"], obj["b"], obj["t1"], obj["t2"]
    u = (t - L/2)/2
    x = rho*B*u
    den = 1 - 4*x**2
    sing = np.abs(den) < 1e-9
    g = np.where(sing, np.pi/4, np.cos(np.pi*x)/np.where(sing, 1.0, den))*np.sinc(B*u)
    au = np.abs(u)
    return g*np.where(au < T1, 1.0, np.where(au <= T1 + T2, 0.5 + 0.5*np.cos(np.pi/T2*(au - T1)), 0.0))

# The definition types `frequency_pulse` evaluates: (the symbols it covers, g(obj, t, L))
PULSES = {"rect": (lambda o: float(o.get("span", 1)), _rect),
          "gaussian": (lambda o: float(o.get("span", 4)), _gaussian),
          "lrc": (lambda o: float(o["span"]), _lrc),
          "wsrc": (lambda o: 4.0*(o["t1"] + o["t2"]), _wsrc)} # (the window's t / 2T reaches t1 + t2 on both sides)
FREQUENCY_TYPES = tuple(PULSES)

def pulse_span(obj):
    """The symbols a frequency pulse definition covers, L (a rect's may be a fraction of one)"""
    t = obj.get("type")
    if t not in PULSES:
        raise ValueError(_s.pulse_type_has_no_finite_frequency(t=t, list_frequency_types=list(FREQUENCY_TYPES)))
    return PULSES[t][0](obj)

def frequency_pulse(obj, t):
    """g(t) of a frequency pulse definition (a dict: "type" and its keys) at times t in symbols, the pulse starting at 0 and
    zero outside its span L. The amplitude is arbitrary: a modulator scales it to an area of 1/2

        rect      1 over `span` symbols (1: plain FSK, MSK; less: a phase shaped over part of the symbol)
        gaussian  a one-symbol rectangle through a Gaussian filter of bandwidth-time product `bt`, cut to `span` symbols
        lrc       1 - cos(2 pi t / L): raised cosine over `span` = L symbols (3RC: L = 3)
        wsrc      windowed spectral raised cosine (IRIG 106, SOQPSK-TG): `rho`, `b`, `t1`, `t2`, 4 (t1 + t2) symbols long
    """
    L = pulse_span(obj)
    t = np.asarray(t, dtype=np.float64)
    g = PULSES[obj["type"]][1](obj, t, L)
    return np.where((t >= 0) & (t < L), g, 0.0)

class ShapingFrequency(ShapingFilter):
    def __init__(self, obj, sps, gain=1.0):
        """A finite frequency pulse sampled at `sps`, scaled so that a held level comes out as it is (the taps sum to
        `sps`), as `ShapingGaussian`: zero-stuff each level to `sps` samples, filter, then rp.wave.FM"""
        n = int(round(pulse_span(obj)*sps))
        g = frequency_pulse(obj, (np.arange(n) + 0.5)/sps)
        self.pulse = gain*sps*g/g.sum()

class ShapingMatRRC(ShapingFilter):
    __slots__ = ("N", "sps")
    def __init__(self, N, sps, poff=0, beta=0.35):
        self.N = N
        self.sps = sps
        tmat = self.calc_tmat(N, sps)
        self.pulse = self.pulse_rrc(tmat, poff, beta)

    def calc_tmat(self, N, sps):
        """
        N: the sample count at 1 SPS
        sps: desired SPS
        """
        num_out = N*sps
        vmat = np.ones((num_out, num_out)) * np.arange(num_out)
        tmat = vmat / sps - vmat.T
        tmat = tmat[0:num_out//sps, :]
        return tmat

    def pulse_rrc(self, tmat, poff=0, beta=0.35):
        """
        tmat: time matrix to generated pulses
        poff: pulse offset
        beta: beta rolloff

        returns (N, N*sps) RRC matrix
        """
        return rrc_pulse(tmat - poff, beta)

    def run(self, samples):
        return np.matmul(samples, self.pulse)

    def step(self, samples, st, meta):
        return self.run(samples)

    def burst(self, samples):
        out = np.zeros(len(samples)*self.sps, dtype=samples.dtype)
        for i in range(0, len(samples)//self.N, 1):
            s_idx = i*self.N
            if s_idx+self.N <= len(samples):
                segment = samples[s_idx:s_idx+self.N]
                out[i*(self.N*self.sps):(i+1)*(self.N*self.sps)] = self.run(segment)
            else:
                segment = np.zeros(self.N)
                num_pulse = len(samples)-s_idx
                segment[:num_pulse] = samples[s_idx:]
                pulsed = self.run(segment)
                out[i*(self.N*self.sps):] = pulsed[:num_pulse*self.sps]
        return out


class ShapingBiphase(ShapingFilter):
    """Matched filter for biphase (Manchester) symbols: first half +1, second half -1

    One symbol is meta.isps samples, so this takes sps from Meta when the stream starts.
    """
    def __init__(self, gain=1.0):
        self.gain = gain

    def make_taps(self, meta):
        sps = meta.isps
        h = np.ones(sps)
        h[sps//2:] = -1.0
        return self.gain * h / sps
