"""A parallel region's kernels on the host and on the GPU: milliseconds a frame, by batch size

    python tools/bench_device.py                    # DVB-S2 normal frames, batches of 1, 4, 16, 64
    python tools/bench_device.py --batches 16 64 --repeat 5
    python tools/bench_device.py --update-baseline  # keep this machine's numbers in .benchmarks/ (--check compares)

Host: the kernel on numpy (the C++ kernels when built, on all cores). Device: the same kernel on `rpps._accel.device()`
(wgpu), transfers included; each time is the best of
--repeat runs after a warm-up (compiles, constants on the device). Kernels: the LDPC decoder (`LdpcDecode`,
rates 1/2 and 3/4, Es/N0 a little above threshold so it iterates), BCH (`BchDecode`, clean codewords and 5
errors each) and the demapper (`Demap`, 8PSK). Then FFTBank's hops, frame sync's metric and the matched filter's reads
"""
import argparse
import sys
import time
from types import SimpleNamespace

import numpy as np

import rpps as rp
from rpps.base.data import Digital, Mod
from rpps.base.kernel import Batch, Form
from rpps.parallel.kernel import kernel_of
from rpps.profile.steps import DECODE

import _bench

def ldpc_case(name, rows, noise, seed=1):
    code = rp.code.load(f"block/ldpc/{name}")
    rng = np.random.default_rng(seed)
    X = []
    for _ in range(rows):
        msg = rng.integers(0, 2, code.e_num).astype(bool)
        cw = np.asarray((rp.Data(msg, flush=True) * code).data).astype(bool)
        X.append((2.0/noise**2*((1 - 2.0*cw) + noise*rng.normal(size=len(cw)))).astype(np.float32))
    return code, np.array(X), Form(Mod, rp.Category.SYMBOL, rp.dtype.LLR, rp.Rep.CHANNEL, 1e6, 1, 0.0, 0.0)

def bch_case(name, rows, flips, seed=3):
    """Codewords with `flips` bit errors each (what an LDPC decoder leaves is mostly none: flips=0 is the common case)"""
    code = rp.code.load(f"block/bch/{name}")
    rng = np.random.default_rng(seed)
    X = []
    for _ in range(rows):
        cw = np.asarray((rp.Data(rng.integers(0, 2, code.e_num).astype(bool), flush=True) * code).data).astype(bool)
        cw[rng.choice(len(cw), flips, replace=False)] ^= True
        X.append(cw)
    return code, np.array(X), Form(Digital, rp.Category.CODE, rp.dtype.BITS, rp.Rep.CHANNEL, 1e6, 1, 0.0, 0.0)

def demap_case(rows, seed=2):
    c = rp.symbol.load("psk/8psk", "dvb-s2")
    rng = np.random.default_rng(seed)
    pts = np.asarray(c.points)
    X = pts[rng.integers(0, len(pts), (rows, 21600))] + 0.1*(rng.normal(size=(rows, 21600)) + 1j*rng.normal(size=(rows, 21600)))
    return c, X.astype(np.complex64), Form(Mod, rp.Category.SYMBOL, rp.dtype.SYMBOLS, rp.Rep.SYMBOLS, 1e6, 1, 0.0, 0.0)

def front_cases(gpu, repeat):
    """(label, size, host seconds, device seconds) of the operations that are not kernels: FFTBank's hops, frame sync's
    metric and the matched filter's reads (host None: no like-for-like host path)"""
    from rpps.signal import settings as signal_settings
    rng = np.random.default_rng(4)
    noise = lambda n: (rng.normal(size=n) + 1j*rng.normal(size=n)).astype(np.complex64)
    signal_settings.fftbank.GPU_MIN = 0
    channels = [(f, 200e3) for f in np.linspace(-8e6, 8e6, 8)]
    for hops in (4, 32):
        host, dev = (rp.signal.FFTBank(20e6, channels, device=d) for d in (False, True))
        segs, starts = noise(hops*host.n).reshape(hops, host.n), np.arange(hops)*host.hop - host.overlap
        yield ("fftbank 8ch", hops, best(lambda: host._hops(segs, starts, range(8)), repeat),
               best(lambda: dev._hops(segs, starts, range(8)), repeat) if gpu else None)
    pre = noise(90)
    ep = float(np.sum(np.abs(pre)**2))
    for n in (32768, 262144):
        y = noise(n)
        y128, p128 = y.astype(np.complex128), pre.astype(np.complex128)
        host = best(lambda: rp._accel.native.preamble_metric(y128, p128, ep), repeat) if rp._accel.available() else None
        yield ("preamble 90", n, host, best(lambda: gpu.preamble_metric(y, pre, ep), repeat) if gpu else None)
    taps = noise(64)
    for n in (8192, 65536) if gpu else ():
        y = noise(n)
        sets = 64
        A, S, counts = 1.0 + np.arange(sets)*(n - 8)/sets, np.full(sets, 2.0), np.full(sets, (n - 8)//(2*sets))
        def read():
            held = gpu.fir(y, taps)
            gpu.energy(held, A, S, counts)
            gpu.values(held, A, S, counts)
        yield ("front reads", n, None, best(read, repeat))

def best(fn, repeat):
    fn() # warm up
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts)

def timing(op, X, f, gpu, repeat):
    k = kernel_of(SimpleNamespace(id="b", rx=[(DECODE, op)], tx=[], controls={}), {})
    mk = lambda: Batch(np.array(X), f, [0]*len(X), X.shape[1])
    host = best(lambda: k.run(mk()), repeat)
    dev = None
    if gpu is not None:
        ref, got = k.run(mk()), k.run(mk(), gpu)
        same = np.mean(ref.x == got.x) if ref.x.dtype == bool else None
        if same is not None and same < 0.999:
            print(f"  WARNING: {k.name}: device bits agree with the host on only {100*same:.2f}%")
        dev = best(lambda: k.run(mk(), gpu), repeat)
    return k.name, host, dev

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--repeat", type=int, default=3)
    _bench.add_args(ap)
    a = ap.parse_args(argv)
    gpu = rp._accel.device()
    name = f"{gpu.adapter['device']}, {gpu.adapter['backend_type']}" if gpu else "none"
    print(f"device: {name}, native={rp._accel.available()}")
    rec = _bench.Record("device")
    cases = [("ldpc 1/2", lambda n: ldpc_case("dvbs2_64800_1_2", n, 0.85)),
             ("ldpc 3/4", lambda n: ldpc_case("dvbs2_64800_3_4", n, 0.6)),
             ("bch 1/2", lambda n: bch_case("dvbs2_1_2", n, 0)),
             ("bch 1/2 +5", lambda n: bch_case("dvbs2_1_2", n, 5)),
             ("demap 8psk", demap_case)]
    print(f"{'kernel':12s} {'batch':>5s} {'host ms/fr':>11s} {'device ms/fr':>13s} {'speed-up':>9s}")
    for label, make in cases:
        for n in a.batches:
            op, X, f = make(n)
            name, host, dev = timing(op, X, f, gpu, a.repeat)
            h = 1000*host/n
            rec.add(f"{label} x{n} host", h, "ms/frame", "lower")
            if dev is None:
                print(f"{label:12s} {n:5d} {h:11.2f} {'-':>13s}")
                continue
            d = 1000*dev/n
            rec.add(f"{label} x{n} device", d, "ms/frame", "lower")
            print(f"{label:12s} {n:5d} {h:11.2f} {d:13.2f} {host/dev:8.2f}x")
    ms = lambda v: "-" if v is None else f"{1000*v:.3f}"
    print(f"{'operation':12s} {'size':>7s} {'host ms':>9s} {'device ms':>10s}")
    for label, size, host, dev in front_cases(gpu, a.repeat):
        for v, where in ((host, "host"), (dev, "device")):
            if v is not None:
                rec.add(f"{label} {size} {where}", 1000*v, "ms", "lower")
        print(f"{label:12s} {size:7d} {ms(host):>9s} {ms(dev):>10s}")
    return _bench.finish(a, rec)

if __name__ == "__main__":
    sys.exit(main())
