"""Synthetic burst scenes with their truth: hopping GFSK, fixed-channel QPSK, OOK and chirp (LoRa-like) bursts in noise.
Used by tests/unit/analysis/burst and tools/bench_bursts.py"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Truth:
    kind: str        # "gfsk", "qpsk", "ook", "chirp"
    system: int      # which system of the scene sent it
    t0: float        # s
    t1: float
    freq: float      # Hz from the capture's centre
    width: float     # Hz occupied (about)
    extra: dict = field(default_factory=dict)

def noise_like(rng, n):
    """`n` samples of complex noise at unit power"""
    return ((rng.standard_normal(n) + 1j*rng.standard_normal(n))*np.sqrt(0.5)).astype(np.complex64)

def gfsk(rng, nbits, sps, h=0.5, bt=0.5, preamble=None):
    """Baseband GFSK at `sps` samples a bit (deviation h/2 x the rate): (samples, bits)"""
    bits = rng.integers(0, 2, nbits).astype(np.uint8)
    if preamble is not None:
        bits[:len(preamble)] = preamble
    nrz = np.repeat(2.0*bits - 1, sps)
    t = (np.arange(-2*sps, 2*sps + 1))/sps
    sigma = np.sqrt(np.log(2))/(2*np.pi*bt)
    g = np.exp(-t**2/(2*sigma**2))
    g /= g.sum()
    f = np.convolve(nrz, g, mode="same")*h/2 # cycles a sample x sps
    ph = 2*np.pi*np.cumsum(f)/sps
    return np.exp(1j*ph).astype(np.complex64), bits

def qpsk(rng, nsym, sps, beta=0.35, preamble=None):
    """Baseband RRC QPSK at `sps` samples a symbol: (samples, symbols)"""
    pts = np.exp(1j*(np.pi/4 + np.pi/2*rng.integers(0, 4, nsym)))
    if preamble is not None:
        pts[:len(preamble)] = preamble
    up = np.zeros(nsym*sps, complex)
    up[::sps] = pts
    span = 8
    t = np.arange(-span*sps, span*sps + 1)/sps
    with np.errstate(divide="ignore", invalid="ignore"):
        h = (np.sin(np.pi*t*(1 - beta)) + 4*beta*t*np.cos(np.pi*t*(1 + beta)))/(np.pi*t*(1 - (4*beta*t)**2))
    h[t == 0] = 1 - beta + 4*beta/np.pi
    k = np.isclose(np.abs(t), 1/(4*beta))
    h[k] = beta/np.sqrt(2)*((1 + 2/np.pi)*np.sin(np.pi/(4*beta)) + (1 - 2/np.pi)*np.cos(np.pi/(4*beta)))
    y = np.convolve(up, h/np.sqrt(np.sum(h**2)), mode="same")
    return (y/np.sqrt(np.mean(np.abs(y)**2))).astype(np.complex64), pts

def ook(rng, nbits, sps):
    """On-off keying, rectangular, `sps` samples a bit, the first bit on: (samples, bits)"""
    bits = rng.integers(0, 2, nbits).astype(np.uint8)
    bits[0] = 1
    return np.repeat(bits.astype(np.float32), sps).astype(np.complex64), bits

def chirps(rng, sf, bw, Fs, nsym, up_pre=8):
    """LoRa-like: `up_pre` plain up-chirps, then nsym data chirps (each a cyclic shift of the up-chirp), at Fs: (samples,
    data symbols)"""
    N = 2**sf
    sps = int(round(Fs/bw))
    n = np.arange(N*sps)
    def chirp(s):
        k = n/sps # chip time
        f = ((k + s) % N)/N*bw - bw/2 # Hz
        return np.exp(2j*np.pi*np.cumsum(f)/Fs)
    syms = rng.integers(0, N, nsym)
    parts = [chirp(0) for _ in range(up_pre)] + [chirp(int(s)) for s in syms]
    return np.concatenate(parts).astype(np.complex64), syms

def scene(rng, Fs=4e6, seconds=0.5, snr_db=15.0, hop_channels=5, hop_spacing=400e3, fixed=True, ook_on=True,
          lora=True):
    """A capture: (x, Fs, [Truth]). System 0 hops GFSK bursts (100 kb/s, h 0.5) over `hop_channels` channels; system 1
    sends QPSK bursts (50 kBd) on one channel; system 2 OOK (5 kb/s); system 3 LoRa-like chirps (SF7, 125 kHz)."""
    n = int(Fs*seconds)
    x = ((rng.standard_normal(n) + 1j*rng.standard_normal(n))*np.sqrt(0.5)).astype(np.complex64)
    amp = np.sqrt(10**(snr_db/10))
    truth = []
    def put(y, t0, f, kind, system, width, **extra):
        a = int(t0*Fs)
        b = min(n, a + len(y))
        if b - a < len(y)//2:
            return
        k = np.arange(a, b)
        x[a:b] += (amp*y[:b - a]*np.exp(2j*np.pi*f*k/Fs)).astype(np.complex64)
        truth.append(Truth(kind, system, a/Fs, b/Fs, f, width, extra))
    # 0: hopping GFSK, 100 kb/s at Fs/100k samples a bit, 64..200 bits, one burst every ~4 ms
    chans = (np.arange(hop_channels) - (hop_channels - 1)/2)*hop_spacing - 0.6e6
    t = 0.002
    pre = np.tile([0, 1], 16)
    while t < seconds - 0.01:
        y, _ = gfsk(rng, int(rng.integers(64, 200)), int(Fs/100e3), preamble=pre)
        put(y, t, float(rng.choice(chans)), "gfsk", 0, 150e3)
        t += len(y)/Fs + rng.uniform(1e-3, 4e-3)
    if fixed: # 1: QPSK bursts at +0.9 MHz, 50 kBd, 80..400 symbols
        t = 0.004
        pre = np.exp(1j*np.pi/4)*np.ones(32)
        while t < seconds - 0.02:
            y, _ = qpsk(rng, int(rng.integers(80, 400)), int(Fs/50e3), preamble=pre)
            put(y, t, 0.9e6, "qpsk", 1, 67.5e3)
            t += len(y)/Fs + rng.uniform(3e-3, 9e-3)
    if ook_on: # 2: OOK at +1.4 MHz, 5 kb/s
        t = 0.01
        while t < seconds - 0.03:
            y, _ = ook(rng, 48, int(Fs/5e3))
            put(y, t, 1.4e6, "ook", 2, 10e3)
            t += len(y)/Fs + rng.uniform(10e-3, 30e-3)
    if lora: # 3: chirps SF7 125 kHz at -1.6 MHz
        t = 0.02
        while t < seconds - 0.05:
            y, _ = chirps(rng, 7, 125e3, Fs, 24)
            put(y, t, -1.6e6, "chirp", 3, 125e3, sf=7, bw=125e3)
            t += len(y)/Fs + rng.uniform(20e-3, 60e-3)
    truth.sort(key=lambda r: r.t0)
    return x, Fs, truth

def profile_bursts(rng, name, count, nbytes=16, params=None):
    """`count` frames of shipped profile `name`, each transmitted on its own (one burst each): ([samples], Fs of them)"""
    import rpps as rp
    params = params or {}
    req = rp.profile.info(name, **params).requires
    out = []
    for _ in range(count):
        tx = rp.profile.load(name, **params).tx()
        data = rp.Data(rng.integers(0, 256, nbytes).astype(np.uint8).tobytes(), Fs=req["baud"] or 1e6, sps=1, flush=True)
        o = tx(data)
        parts = [o] + ([tx.flush()] if hasattr(tx, "flush") else [])
        y = np.concatenate([np.asarray(p.data).ravel() for p in parts if p is not None and len(p)])
        out.append(y.astype(np.complex64))
    return out, float(req["Fs"])

def place_bursts(rng, x, Fs, bursts, bFs, channels, snr_db, t_from=0.002, gap=(2e-3, 6e-3), system=0, kind=""):
    """Put `bursts` (at bFs) into capture x (at Fs, noise of unit power) one after another on channels drawn from
    `channels` (Hz from the center), at `snr_db` over the noise in the burst's own band: [Truth]"""
    from fractions import Fraction

    from rpps.signal.sample import resample_poly
    q = Fraction(Fs/bFs).limit_denominator(1000)
    truth, t = [], t_from
    for y in bursts:
        z = resample_poly(y, q.numerator, q.denominator) if q != 1 else y
        P = float(np.mean(np.abs(z[np.abs(z) > 1e-6])**2))
        amp = np.sqrt(10**(snr_db/10)*bFs/Fs/P) # (the noise in the burst's band is bFs/Fs of the capture's)
        a = int(t*Fs)
        b = min(len(x), a + len(z))
        if b - a < len(z):
            break
        f = float(rng.choice(channels))
        k = np.arange(a, b)
        x[a:b] += (amp*z*np.exp(2j*np.pi*f*k/Fs)).astype(np.complex64)
        truth.append(Truth(kind, system, a/Fs, b/Fs, f, bFs))
        t = b/Fs + rng.uniform(*gap)
    return truth
