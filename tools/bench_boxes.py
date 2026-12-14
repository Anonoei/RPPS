"""The survey's boxes scored on scenes of real transmissions with known bands, repeatably

    python tools/bench_boxes.py                          # every scene kind, 6 seeds, the totals and each kind's
    python tools/bench_boxes.py --kinds adjacent afsk --seeds 12
    python tools/bench_boxes.py --jobs 8 --save          # keep the run in .benchmarks/boxes/ (--check compares)
    python tools/bench_boxes.py --show adjacent 3        # plot one scene with its truth and the boxes

A scene is white noise with transmissions put in it at known bands: carriers made here from random symbols (RRC
pulses of every roll-off the library has, BPSK to 16QAM, in-band SNR 3-25 dB), the shipped profiles' own transmitters
(tools/bench_ident.py's signals: 802.11b, 802.15.4, BLE, Z-Wave, P25, DMR, ADS-B, Sigfox, the CCSDS and DVB ones), bursts
gated in time, and a receiver's passband (band-edge roll-off, tilt, ripple). The kinds are the ways a survey of
recordings goes wrong (adjacent carriers: a quarter of its neighbours
touch, half are within 0.3 of their width; rates 15 kBd to 30 MBd, median 0.45):

    adjacent   2-7 carriers touching to 0.3 widths apart, levels 0-10 dB apart (one signal split in two, two in one)
    spaced     3-10 carriers 0.5-6 widths apart
    bursts     TDMA bursts at duty 0.1-0.5 on carriers, and a continuous one
    standards  3-6 of the shipped profiles' transmissions side by side with carriers (spread, FSK, OFDM-less ones: the
               tones of an FSK, the nulls of a DSSS signal)
    pedestal   a transponder hump (10-20 dB, tens of MHz) with carriers on it: slices of it are false boxes
    tones      carriers and CW lines (lines are not signals)
    noise      the passband's shape only: every box is false
    afsk       AX.25 on an FM channel at 8 and 12 dB a symbol, a capture twice its audio rate (the tones of a weak FSK
               signal are one box)

Scoring: a transmission is found when a box is centred within a quarter of its
band of its centre and 0.5-2 times its width; partial when a box overlaps it; else missed. A box is proven (the
one that found a truth), partial (overlaps one), or extra (on nothing: false). Per kind and over all: the shares found,
partial and missed, the extra boxes a scene, and the survey's seconds a scene.
"""
import argparse
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RPPS_THREADS"): # (a scene a process: the processes are the parallelism; before numpy loads)
    os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _bench

FS = 100e6          # a wide scene's rate
N = 1 << 20         # samples a scene
BETAS = ("0p05", "0p10", "0p15", "0p20", "0p22", "0p25", "0p30", "0p35", "0p40", "0p50")
MODS = ("bpsk", "qpsk", "qpsk", "qpsk", "8psk", "16qam")
# Shipped transmitters put in a scene: (profile name, its band of the transmission as the share of its own sample rate is measured)
STANDARDS = ("ieee80211b/1m", "ieee802154/2450", "ble/adv", "zwave/r3", "adsb/mode_s", "ccsds/tm_rs", "dvbs/qpsk", "dvbs2/normal")
NARROW = ("zwave/r2", "zwave/r3", "p25/channel", "dmr/burst", "ieee802154g/fsk") # (in a 2 MS/s capture: their own band)
KINDS = ("adjacent", "spaced", "bursts", "standards", "narrow", "pedestal", "tones", "noise", "afsk")


def _rp():
    import rpps as rp
    return rp


def linear(rng, baud, beta, mod, n, Fs):
    """(unit-power samples at Fs, the symbol rate it has): `n` samples of random symbols of constellation `mod` through
    an RRC pulse of roll-off `beta` ("0p35")"""
    rp = _rp()
    from rpps.signal.sample import resample_poly
    sps = 8 if 8*baud <= Fs else 4
    frac = Fraction(Fs/(sps*baud)).limit_denominator(2048)
    up, down = frac.numerator, frac.denominator
    lead = 48
    n_sym = int(np.ceil((n*down/up)/sps)) + 2*lead
    pts = np.asarray(rp.symbol.load(mod).points)
    s = pts[rng.integers(0, len(pts), n_sym)].astype(np.complex64)
    y = rp.Data(s, Fs=Fs/up*down/sps, sps=1) + rp.wave.Shape(sps, rp.signal.filters.load(f"pulse/rrc/{beta}"))
    x = resample_poly(np.asarray(y.data), up, down)[lead*sps*up//down:][:n]
    x = np.concatenate((x, np.zeros(n - len(x), x.dtype))) if len(x) < n else x
    return (x/np.sqrt(np.mean(np.abs(x)**2))).astype(np.complex64), Fs/(sps*frac)


def gate(rng, n, Fs, baud, duty):
    """A TDMA frame's on-off: bursts of `duty` of a frame of 0.5-3 ms, a few symbols of ramp each side, random phase"""
    period = rng.uniform(0.5e-3, 3e-3)*Fs
    t = (np.arange(n) + rng.uniform(0, period)) % period
    on = (t < duty*period).astype(float)
    ramp = max(2, int(4*Fs/baud))
    k = np.hanning(2*ramp)
    return np.convolve(on, k/k.sum(), mode="same")


def occupied(x, Fs, share=0.99):
    """(lo, hi) [Hz] holding `share` of the power of x (its own, clean, Welch-averaged)"""
    m = 4096
    seg = x[:len(x)//m*m].reshape(-1, m)*np.hanning(m)
    p = np.mean(np.abs(np.fft.fftshift(np.fft.fft(seg, axis=1), axes=1))**2, axis=0)
    f = np.fft.fftshift(np.fft.fftfreq(m, 1/Fs))
    c = np.cumsum(p)/p.sum()
    return float(f[np.searchsorted(c, (1 - share)/2)]), float(f[min(np.searchsorted(c, 1 - (1 - share)/2), m - 1)])


def passband(f, Fs, rng):
    """The receiver's gain [linear power]: roll-off in the outer 4% each side, a tilt, slow ripple"""
    a = np.abs(f)/(Fs/2)
    roll = np.where(a > 0.92, 10**(-40*((a - 0.92)/0.08)**2/10), 1.0)
    rip = 0.5*np.sin(2*np.pi*f/Fs*rng.uniform(1.5, 4) + rng.uniform(0, 6.3))
    return roll*10**((rng.uniform(-2, 2)*f/(Fs/2) + rip)/10)


class Scene:
    """Samples, its rate, and the truth: [dict(centre, lo, hi, what)] (Hz from the capture's centre)"""
    def __init__(self, Fs, n=N):
        self.Fs, self.n, self.truth, self.x = Fs, n, [], np.zeros(n, np.complex128)
        self.rng = None

    def add(self, x, centre, snr, band, what, mask=None, truth=True):
        """x at the scene's rate, unit power while on, moved to `centre` Hz, at in-band SNR `snr` [dB] over the noise in `band` Hz
        (lo, hi: its occupied band about its centre)"""
        bw = band[1] - band[0]
        P = 10**(snr/10)*bw/self.Fs # (unit noise power over the capture)
        y = x*np.sqrt(P)*np.exp(2j*np.pi*centre/self.Fs*np.arange(self.n))
        self.x += y*mask if mask is not None else y
        if truth:
            c = centre + 0.5*(band[0] + band[1])
            self.truth.append(dict(centre=c, lo=c - bw/2, hi=c + bw/2, what=what))

    def finish(self, extra=None):
        """Noise, the extra (a hump: power over the floor per bin, f -> linear) and the passband, to complex64"""
        rng = self.rng
        n = self.n
        f = np.fft.fftfreq(n, 1/self.Fs)
        noise = (rng.standard_normal(n) + 1j*rng.standard_normal(n))/np.sqrt(2)
        if extra is not None:
            noise = np.fft.ifft(np.fft.fft(noise)*np.sqrt(1 + extra(f)))
        self.x = np.fft.ifft(np.fft.fft(self.x + noise)*np.sqrt(passband(f, self.Fs, rng)))
        return self.x.astype(np.complex64)


def _layout(rng, widths, gap, span=0.8, Fs=FS):
    """Centres for carriers of these widths left to right, `gap` x the larger of each pair apart"""
    out, edge = [], -span*Fs/2 + rng.uniform(0, 0.08)*Fs
    prev = None
    for w in widths:
        c = edge + w/2 if prev is None else edge + rng.uniform(*gap)*max(w, prev) + w/2
        if c + w/2 > span*Fs/2:
            break
        out.append(c)
        edge, prev = c + w/2, w
    return out


def _baud(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def amplifier(x, rng):
    """x through a memoryless amplifier compressed `rng`-deep: its third-order products stand as shoulders about 20-35 dB under it"""
    k = rng.uniform(0.02, 0.12)
    return (x*(1 - k*np.abs(x)**2)).astype(np.complex64)

def carriers(sc, rng, count, gap, level=(-2.0, 26.0), steps=None, bursts=0, rate=(15e3, 12e6)):
    """`count` carriers laid left to right `gap` widths apart; the strongest `steps` dB over its neighbour at most; `bursts`
    of them gated"""
    bauds = [_baud(rng, *rate) for _ in range(count)]
    betas = [BETAS[rng.integers(len(BETAS))] for _ in range(count)]
    widths = [(1 + float(b.replace("p", ".")))*bd for b, bd in zip(betas, bauds)]
    cs = _layout(rng, widths, gap, Fs=sc.Fs)
    snr = rng.uniform(*level)
    for i, c in enumerate(cs):
        snr = float(np.clip(snr + (rng.uniform(-steps, steps) if steps else rng.uniform(-8, 8)), *level))
        x, baud = linear(rng, bauds[i], betas[i], MODS[rng.integers(len(MODS))], sc.n, sc.Fs)
        if rng.random() < 0.4:
            x = amplifier(x, rng)
        bw = (1 + float(betas[i].replace("p", ".")))*baud
        mask = gate(rng, sc.n, sc.Fs, baud, rng.uniform(0.05, 0.5)) if i < bursts else None
        sc.add(x, c, snr, (-bw/2, bw/2), "burst" if mask is not None else "carrier", mask)
    return cs


def standard(sc, rng, name, centre, snr):
    """A shipped profile's transmissions at `centre`: resampled to the scene's rate, its band measured from the clean signal"""
    import bench_ident as BI
    from rpps.signal.sample import resample_poly
    _, x, Fs0, _, _ = BI.SIGNALS[name](name, rng, sc.n/sc.Fs)
    frac = Fraction(sc.Fs/Fs0).limit_denominator(1024)
    x = np.asarray(x, np.complex64)[:int(np.ceil(sc.n*frac.denominator/frac.numerator)) + 64] # (what the scene holds of it)
    y = resample_poly(x, frac.numerator, frac.denominator)[:sc.n]
    y = np.concatenate((y, np.zeros(sc.n - len(y), y.dtype)))
    on = np.abs(y) > 1e-6*np.abs(y).max()
    if not on.any():
        return 0.0
    y = y/np.sqrt(np.mean(np.abs(y[on])**2))
    lo, hi = occupied(y[on][:len(y[on])//4096*4096] if on.sum() >= 4096 else y, sc.Fs)
    sc.add(y, centre, snr, (lo, hi), name)
    return hi - lo


def make(kind, seed):
    """(samples, Fs, truth) of scene `seed` of `kind`"""
    rng = np.random.default_rng(1000*seed + KINDS.index(kind))
    if kind == "afsk":
        import bench_ident as BI
        name = "ax25/afsk1200"
        _, x, Fs, sps, _ = BI.SIGNALS[name](name, rng, 0.2)
        _, air = BI.on_air(name, None, x, Fs, sps)
        z, Fc, off = BI.place(air, Fs, sps, (8.0, 12.0)[seed % 2], 2, 0.125, int(rng.integers(1 << 30)))
        return z, Fc, [dict(centre=off, lo=off - 2400, hi=off + 2400, what=name)]
    sc = Scene(FS)
    sc.rng = rng
    extra = None
    if kind == "adjacent":
        carriers(sc, rng, int(rng.integers(3, 13)), (0.0, 0.3), steps=25.0)
    elif kind == "spaced":
        carriers(sc, rng, int(rng.integers(4, 17)), (0.3, 6.0))
    elif kind == "bursts":
        carriers(sc, rng, int(rng.integers(3, 7)), (0.3, 3.0), bursts=int(rng.integers(2, 5)))
    elif kind == "standards":
        names = [STANDARDS[i] for i in rng.permutation(len(STANDARDS))[:int(rng.integers(3, 7))]]
        slot = 0.8*FS/len(names)
        for i, name in enumerate(names):
            c = -0.4*FS + (i + 0.5)*slot + rng.uniform(-0.1, 0.1)*slot
            standard(sc, rng, name, c, rng.uniform(6, 25))
        carriers_c = rng.integers(0, 3)
        if carriers_c:
            carriers(sc, rng, int(carriers_c), (0.5, 3.0), rate=(30e3, 1e6))
    elif kind == "narrow":
        sc = Scene(2e6)
        sc.rng = rng
        names = [NARROW[i] for i in rng.permutation(len(NARROW))[:int(rng.integers(2, 5))]]
        slot = 0.8*sc.Fs/len(names)
        for i, name in enumerate(names):
            standard(sc, rng, name, -0.4*sc.Fs + (i + 0.5)*slot + rng.uniform(-0.1, 0.1)*slot, rng.uniform(4, 22))
    elif kind == "pedestal":
        w, c, h = rng.uniform(15e6, 40e6), rng.uniform(-0.2, 0.2)*FS, 10**(rng.uniform(10, 20)/10)
        extra = lambda f: (h - 1)*0.5*(1 + np.cos(np.pi*np.clip((f - c)/(w/2), -1, 1)))
        for c0 in _layout(rng, [rng.uniform(0.3, 2)*w/10 for _ in range(rng.integers(2, 5))], (0.5, 3.0), 0.3):
            bd = _baud(rng, 100e3, 1.5e6)
            x, baud = linear(rng, bd, BETAS[rng.integers(len(BETAS))], "qpsk", sc.n, FS)
            sc.add(x, c + c0, rng.uniform(12, 25) + 10*np.log10(h), (-0.6*baud, 0.6*baud), "carrier")
    elif kind == "tones":
        carriers(sc, rng, int(rng.integers(2, 6)), (1.0, 6.0))
        for _ in range(int(rng.integers(2, 6))):
            f0 = rng.uniform(-0.4, 0.4)*FS
            sc.x += np.sqrt(1.5*10**(rng.uniform(5, 25)/10)/4096)*np.exp(2j*np.pi*(f0/FS*np.arange(N) + rng.uniform()))
    elif kind == "noise":
        pass
    return sc.finish(extra), sc.Fs, sc.truth


def score(boxes, truth):
    """(per truth 'found' | 'partial' | 'missed', per box 'proven' | 'partial' | 'extra'): the rule in the docstring above"""
    over = lambda b, t: b["lo"] < t["hi"] and b["hi"] > t["lo"]
    found = {}
    for i, t in enumerate(truth):
        bw = t["hi"] - t["lo"]
        for j, b in enumerate(boxes):
            if abs((b["lo"] + b["hi"])/2 - t["centre"]) <= bw/4 and 0.5 <= (b["hi"] - b["lo"])/bw <= 2:
                found.setdefault(i, j)
                break
    ps = ["found" if i in found else "partial" if any(over(b, t) for b in boxes) else "missed" for i, t in enumerate(truth)]
    bs = ["proven" if j in found.values() else "partial" if any(over(b, t) for t in truth) else "extra" for j, b in enumerate(boxes)]
    return ps, bs


def _apply_settings():
    """--set cls.NAME=value (BENCH_SET, ';'-joined: the workers read it): a setting of rpps.analysis changed for the run"""
    from rpps.analysis import settings
    for kv in filter(None, os.environ.get("BENCH_SET", "").split(";")):
        k, v = kv.split("=")
        cls, name = k.split(".")
        setattr(getattr(settings, cls), name, float(v))

def one(args):
    kind, seed = args
    rp = _rp()
    _apply_settings()
    z, Fs, truth = make(kind, seed)
    t = time.perf_counter()
    sv = list(rp.analysis.survey(rp.source.Memory(z, Fs=Fs)))
    dt = time.perf_counter() - t
    boxes = [dict(lo=float(s.lo), hi=float(s.hi)) for s in sv]
    ps, bs = score(boxes, truth)
    return kind, seed, ps, bs, dt, [t["what"] for t in truth]


def show(kind, seed):
    import matplotlib.pyplot as plt
    rp = _rp()
    z, Fs, truth = make(kind, seed)
    sv = list(rp.analysis.survey(rp.source.Memory(z, Fs=Fs)))
    f = np.fft.fftshift(np.fft.fftfreq(4096, 1/Fs))
    seg = z[:len(z)//4096*4096].reshape(-1, 4096)
    p = 10*np.log10(np.mean(np.abs(np.fft.fftshift(np.fft.fft(seg*np.hanning(4096), axis=1), axes=1))**2, axis=0))
    plt.plot(f/1e6, p, lw=0.6)
    for t in truth:
        plt.axvspan(t["lo"]/1e6, t["hi"]/1e6, color="g", alpha=0.2)
    for s in sv:
        plt.axvline(s.lo/1e6, color="r", lw=0.6)
        plt.axvline(s.hi/1e6, color="r", lw=0.6)
    plt.title(f"{kind} {seed}: truth green, boxes red")
    plt.show()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--kinds", nargs="*", default=list(KINDS), choices=KINDS)
    ap.add_argument("--show", nargs=2, metavar=("KIND", "SEED"))
    ap.add_argument("--set", action="append", default=[], metavar="CLS.NAME=VALUE", help="a setting of rpps.analysis for this run (read.JOIN_TONE_NEAR=0): to see what a change would do")
    ap.add_argument("--jobs", type=int, default=0, help="scenes at once (default: half the cores)")
    ap.add_argument("-v", "--verbose", action="store_true", help="each missed truth")
    _bench.add_args(ap)
    a = ap.parse_args(argv)
    if a.show:
        return show(a.show[0], int(a.show[1]))
    if a.set:
        os.environ["BENCH_SET"] = ";".join(a.set)
    jobs = a.jobs or max(1, (os.cpu_count() or 2)//2)
    cases = [(k, s) for k in a.kinds for s in range(a.seeds)]
    with ProcessPoolExecutor(jobs) as ex:
        rows = list(ex.map(one, cases))
    rec = _bench.Record("boxes")
    print(f"{'kind':<10}{'truths':>7}{'found':>8}{'partial':>9}{'missed':>8}{'boxes':>7}{'split':>7}{'extra/scene':>13}{'s/scene':>9}")
    tot = dict(t=0, f=0, p=0, m=0, b=0, sp=0, e=0, s=0.0, n=0)
    for kind in a.kinds:
        rs = [r for r in rows if r[0] == kind]
        ps = [x for r in rs for x in r[2]]
        bs = [x for r in rs for x in r[3]]
        t, f, p, m = len(ps), ps.count("found"), ps.count("partial"), ps.count("missed")
        e, secs = bs.count("extra"), sum(r[4] for r in rs)
        for k, v in zip(tot, (t, f, p, m, len(bs), bs.count('partial'), e, secs, len(rs))):
            tot[k] += v
        print(f"{kind:<10}{t:>7}{f/max(t, 1):>8.1%}{p/max(t, 1):>9.1%}{m/max(t, 1):>8.1%}{len(bs):>7}{bs.count('partial'):>7}{e/len(rs):>13.2f}{secs/len(rs):>9.2f}")
        if t:
            rec.add(f"{kind} found", f/t, "share", "higher", tol=0.04)
            rec.add(f"{kind} missed", m/t, "share", "lower", tol=0.04)
        rec.add(f"{kind} extra boxes", e/len(rs), "boxes a scene", "lower", tol=0.5)
        rec.add(f"{kind} seconds", secs/len(rs), "s a scene", "lower")
        if a.verbose:
            for r in rs:
                for what, s in zip(r[5], r[2]):
                    if s != "found":
                        print(f"    {kind} {r[1]}: {what} {s}")
    T = max(tot["t"], 1)
    print(f"{'all':<10}{tot['t']:>7}{tot['f']/T:>8.1%}{tot['p']/T:>9.1%}{tot['m']/T:>8.1%}{tot['b']:>7}{tot['sp']:>7}{tot['e']/tot['n']:>13.2f}{tot['s']/tot['n']:>9.2f}")
    rec.add("all found", tot["f"]/T, "share", "higher", tol=0.02)
    rec.add("all missed", tot["m"]/T, "share", "lower", tol=0.02)
    rec.add("all extra boxes", tot["e"]/tot["n"], "boxes a scene", "lower", tol=0.3)
    return _bench.finish(a, rec)


if __name__ == "__main__":
    sys.exit(main())
