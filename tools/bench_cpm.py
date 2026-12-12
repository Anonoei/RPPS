"""The CPM receiver (rpps.wave.CPM) measured: bit error rate against Eb/N0, and throughput

    python tools/bench_cpm.py                         # BER curves of every modulation, then throughput
    python tools/bench_cpm.py --mods soqpsk/irig106 --ebn0 4 6 8 10 --bits 2000000
    python tools/bench_cpm.py --only speed
    python tools/bench_cpm.py --update-baseline       # keep this machine's results in .benchmarks/ (--check compares)

BER receivers, all on one signal in white noise:

    ideal     rp.wave.CPMDemod with the carrier, timing and symbol parity given (the modulation's `reduce`d trellis)
    full      the same over all L symbols of the pulse, when that is more
    stream    rp.sync.CPMSync + rp.wave.CPMDemod: carrier phase, frequency offset, timing and a 20 ppm clock unknown,
              at 5.3 samples a symbol
    linear    binary h = 1/2 only: one filter (the least-squares pulse of the linear approximation: Laurent's for GMSK,
              an offset-QPSK detection filter for SOQPSK) and a decision a symbol, carrier and timing given
    offline   rpps.analysis.modulation.cpm.demodulate (binary h = 1/2): blind per-survivor detector, on 40000 symbols
              a point (aligned: its `mlse` on given timing)

Throughput: symbols a second of one stream through the stream receiver (sync and demodulator apart), in blocks of
65536 symbols, best of 2 after a first block (the search, the tables). IRIG rates are bit rates: SOQPSK-TG and PCM/FM
send a bit a symbol, ARTM CPM two.

Findings (2026-11-28, native kernels, a machine loaded by other work; about 1e6 symbols or 100 errors a point), the
Eb/N0 (dB) at BER 1e-4, read between the measured points:

    modulation            ideal   full   stream   linear   offline (aligned)
    SOQPSK-TG, 2 of 8     9.6     9.2    9.8      about 12
    MIL-STD-188-181       8.7            8.7      9.6
    GMSK BT 0.3, 2 of 4   9.0     9.0    8.9      9.4      9.2
    MSK                   8.7            8.8      8.7      8.7
    PCM/FM (h 0.7)        7.6            7.7
    ARTM CPM, 2 of 3      9.8     9.7    10.0

- `stream` (CPMSync + CPMDemod, offsets unknown) costs 0.2 dB or less against ideal sync from 6 dB up; ARTM at 4-6 dB
  loses more (BER 4.4e-2 against 3.0e-2 at 6 dB: the phase estimate with an ambiguity of pi / 8).
- Pulse truncation of SOQPSK-TG to 2 symbols (8 states against 512) costs about 0.4 dB at 1e-4.
- The linear receiver is the exact one for MSK, 0.4 dB short for GMSK, 0.9 dB for 50 % SOQPSK and over 2 dB for
  SOQPSK-TG (one least-squares filter; an IRIG detection filter does better).
- Throughput, one stream, one thread, a lightly loaded machine, Msym/s (sync / demodulator /
  both): SOQPSK-TG 1.75 / 2.0 / 0.93, GMSK 1.7 / 2.5 / 1.0, PCM/FM 2.4 / 2.2 / 1.15, ARTM 2.2 / 0.31 / 0.27 (0.55
  Mbit/s: 256 branches a symbol, two passes); 2.5 times less on a loaded machine. Real time to about 1 Mbit/s: IRIG
  rates of 1-20 Mbit/s are 1 to 40 times faster than that.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import time


for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): # (a point is one thread's work: BLAS threads in nine processes only fight)
    os.environ.setdefault(_v, "1")

import numpy as np

import rpps as rp
from rpps.math.interp import interpolate
from rpps.analysis.modulation import cpm as offline

import _bench

MODS = ("soqpsk/irig106", "soqpsk/milstd188181", "gmsk/bt0p3", "fsk/msk", "fsk/pcmfm", "multih/artm")
LINEAR = {"soqpsk/irig106": "oqpsk", "soqpsk/milstd188181": "oqpsk", "gmsk/bt0p3": "msk", "fsk/msk": "msk"}
OFFLINE = ("gmsk/bt0p3", "fsk/msk")
OFFLINE_SYMBOLS = 40000 # a stretch its clock search follows (it times five points: a drift near a symbol between two is lost)
NS = 8

def noise(rng, x, sps, ebn0, k):
    s = np.sqrt(sps/k/2/10**(ebn0/10))
    return (x + s*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def errors(got, sent, skip=2000, shifts=range(-3, 4), ambiguous=False):
    """(errors, bits compared) at the best alignment, past the acquisition"""
    best = None
    for s in shifts:
        a, b = got[max(0, s):], sent[max(0, -s):]
        n = min(len(a), len(b)) - 64
        a, b = a[skip:n], b[skip:n]
        alt = (np.arange(len(b)) + skip) % 2 == 1
        for v in ([b, ~b, b ^ alt, ~(b ^ alt)] if ambiguous else [b]):
            e = int(np.sum(a != v))
            if best is None or e < best[0]:
                best = (e, len(b))
    return best

def demod(mod, x, Fs, sps, *stages):
    d = rp.Data(x, Fs=Fs, sps=sps)
    d.flush = True
    for s in stages:
        d = d + s
    return d.data < 0

def received(mod, bits, ebn0, rng, sps=5.3, ppm=20.0):
    """The signal at `sps` samples a symbol: phase, delay and a frequency offset unknown, the clock `ppm` off"""
    over = 32
    y = mod.modulate(bits, over)
    n = len(bits)//mod.bits_per_symbol
    t = np.arange(int((n + mod.L - 2)*sps))*(over/sps)*(1 + ppm*1e-6) + rng.uniform(0, over)
    t = t[t < len(y) - 10]
    z = interpolate(y, t)
    f = 0.004 if mod.P == 2 else 0.001 # cycles a symbol
    z = z*np.exp(1j*(rng.uniform(0, 2*np.pi) + 2*np.pi*f*np.arange(len(z))/sps))
    return noise(rng, z, sps, ebn0, mod.bits_per_symbol)

class Linear:
    """The linear approximation s(t) ~ sum_n c_n p(t - n T), c_n the pseudo-symbols, p least squares on a clean signal"""
    def __init__(self, mod, kind, ns=NS, span=None):
        self.mod, self.kind, self.ns = mod, kind, ns
        self.span = mod.L + 1 if span is None else span # symbols of p
        rng = np.random.default_rng(5)
        bits = rng.integers(0, 2, 6000).astype(bool)
        x = mod.modulate(bits, ns)
        c = self.pseudo(bits)
        # x(n T + i / ns) = sum_{j < span} c_{n - j} p(j T + i / ns): a least squares fit per sample phase i
        M = np.stack([c[self.span - 1 - j:len(c) - j] for j in range(self.span)], axis=1)
        rows = x[:len(c)*ns].reshape(-1, ns)[self.span - 1:]
        self.p = np.linalg.lstsq(M, rows, rcond=None)[0] # (span, ns)
        self.residual = float(np.mean(np.abs(M @ self.p - rows)**2))

    def pseudo(self, bits):
        n = len(bits)
        if self.kind == "msk": # Laurent: c_n = j^(a_0 + ... + a_n)
            return 1j**np.mod(np.cumsum(2*bits.astype(int) - 1), 4)
        lag, inv = self.mod.precoder.stages[0][1], self.mod.precoder.stages[0][2]
        y = np.zeros(n, int)
        for i in range(n):
            y[i] = (int(bits[i]) + (y[i - lag] if i >= lag else 0) + inv[i % len(inv)]) % 2
        return (2*y - 1)*np.where(np.arange(n) % 2, 1j, 1)

    def decide(self, x, n):
        rows = x[:(len(x)//self.ns)*self.ns].reshape(-1, self.ns)
        n = min(n, len(rows) - self.span)
        z = sum(rows[j:j + n] @ np.conj(self.p[j]) for j in range(self.span))
        if self.kind == "msk": # c_n alternates between the axes: c_n j^-(n+1) = a_0 ... a_n, real
            p = np.sign(np.real(z*(-1j)**((np.arange(n) + 1) % 4)))
            a = p*np.concatenate(([1], p[:-1]))
            return a > 0
        y = np.where(np.arange(n) % 2, z.imag, z.real) > 0
        lag, inv = self.mod.precoder.stages[0][1], self.mod.precoder.stages[0][2]
        prev = np.concatenate((np.zeros(lag, bool), y[:-lag]))
        return y ^ prev ^ inv[np.arange(n) % len(inv)].astype(bool)

def _setup(name):
    """(the modulation, its linear receiver or None, the columns measured)"""
    mod = rp.wave.cpm.load(name)
    Lr = mod.reduce or mod.L
    linear = Linear(mod, LINEAR[name]) if name in LINEAR else None
    columns = ["ideal"] + (["full"] if Lr < mod.L else []) + ["stream"] + (["linear"] if linear else []) \
        + (["offline_aligned", "offline"] if name in OFFLINE else [])
    return mod, linear, columns

def _point(task):
    """{column: [errors, bits]} of one modulation at one Eb/N0 (a point is its own process: they do not depend on each other)"""
    name, ebn0, bits_max, errors_max = task
    mod, linear, columns = _setup(name)
    k = mod.bits_per_symbol
    total = {c: [0, 0] for c in columns}
    block = 200000
    for b in range(0, bits_max, block):
        rng = np.random.default_rng([b, int(ebn0*10)])
        bits = rng.integers(0, 2, block*k).astype(bool)
        x = noise(rng, mod.modulate(bits, NS), NS, ebn0, k)
        got = {"ideal": demod(mod, x, NS*1e6, NS, rp.wave.CPMDemod(mod, phase=False, offset=0))}
        if "full" in columns:
            got["full"] = demod(mod, x, NS*1e6, NS, rp.wave.CPMDemod(mod, phase=False, offset=0, reduce=mod.L))
        y = received(mod, bits, ebn0, rng)
        got["stream"] = demod(mod, y, 5.3e6, 5.3, rp.sync.CPMSync(mod), rp.wave.CPMDemod(mod))
        if linear:
            got["linear"] = linear.decide(x, block)
        if "offline" in columns:
            got["offline_aligned"] = offline.mlse(x[:block*NS].astype(complex), name, NS)[0].astype(bool)
            got["offline"] = offline.demodulate(y[:int(OFFLINE_SYMBOLS*5.3)], 5.3e6, name, baud=1e6).bits.astype(bool)
        for c in columns:
            if total[c][0] >= errors_max:
                continue
            e, n = errors(got[c], bits, shifts=range(-8, 9) if c in ("stream", "offline") else range(-3, 4),
                          skip=2000*k)
            total[c][0] += e
            total[c][1] += n
        if all(total[c][0] >= errors_max for c in columns):
            break
    return total

def ber(args, rec):
    tasks = [(name, ebn0, args.bits, args.errors) for name in args.mods for ebn0 in args.ebn0]
    with ProcessPoolExecutor(args.jobs) as pool:
        done = iter(pool.map(_point, tasks, chunksize=1))
        for name in args.mods:
            mod, linear, columns = _setup(name)
            Lr = mod.reduce or mod.L
            print(f"\n{name}: trellis {mod.receiver(NS).trellis.S} states ({Lr} of {mod.L} symbols)" +
                  (f", linear fit error {10*np.log10(linear.residual):.1f} dB" if linear else ""))
            print("  Eb/N0  " + "".join(f"{c:>17}" for c in columns))
            for ebn0 in args.ebn0:
                total = next(done)
                row = ""
                for c in columns:
                    e, n = total[c]
                    p = e/max(n, 1)
                    row += f"{p:12.2e} ({e:3d})" if e < 1000 else f"{p:12.2e} (...)"
                    if e >= 20:
                        rec.add(f"{name} {c} ber {ebn0:g} dB", p, "", better="lower")
                print(f"  {ebn0:5.1f}  {row}", flush=True)

def speed(args, rec):
    print("\nthroughput, one stream at 8 samples a symbol in, Msym/s (Mbit/s)\n  modulation                  sync     demod      both    Mbit/s")
    for name in args.mods:
        mod = rp.wave.cpm.load(name)
        k = mod.bits_per_symbol
        rng = np.random.default_rng(0)
        n = 1 << 16
        bits = rng.integers(0, 2, 5*n*k).astype(bool)
        x = noise(rng, mod.modulate(bits, NS), NS, 12, k)
        best = [np.inf, np.inf]
        for rep in range(2):
            sync, dem = rp.sync.CPMSync(mod), rp.wave.CPMDemod(mod)
            stream = rp.Stream(8e6)
            spent = [0.0, 0.0]
            for i in range(5):
                d = rp.Data(x[i*n*NS:(i + 1)*n*NS], Fs=8e6, sps=NS, stream=stream)
                t0 = time.perf_counter()
                a = d + sync
                t1 = time.perf_counter()
                a + dem
                t2 = time.perf_counter()
                if i: # (the first block builds the tables and searches)
                    spent[0] += t1 - t0
                    spent[1] += t2 - t1
            best = [min(b, s) for b, s in zip(best, spent)]
        sym = 4*n
        s, d = sym/best[0]/1e6, sym/best[1]/1e6
        both = sym/sum(best)/1e6
        print(f"  {name:22s} {s:9.2f} {d:9.2f} {both:9.2f} {both*k:9.2f}")
        rec.add(f"{name} sync", s, "Msym/s")
        rec.add(f"{name} demod", d, "Msym/s")

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mods", nargs="+", default=list(MODS))
    ap.add_argument("--ebn0", nargs="+", type=float, default=[6, 8, 10])
    ap.add_argument("--bits", type=int, default=200000, help="symbols a point at most")
    ap.add_argument("--errors", type=int, default=100, help="errors that end a point")
    ap.add_argument("--jobs", type=int, default=_bench.default_jobs(), help="points at once")
    ap.add_argument("--only", choices=("ber", "speed"))
    _bench.add_args(ap)
    args = ap.parse_args(argv)
    rec = _bench.Record("cpm")
    if args.only != "speed":
        ber(args, rec)
    if args.only != "ber":
        speed(args, rec)
    return _bench.finish(args, rec)

if __name__ == "__main__":
    sys.exit(main())
