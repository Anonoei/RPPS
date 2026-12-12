"""The GPU against the host, on every GPU of this machine: whole receivers (rp.parallel.Channels) and single operations

    python tools/bench_wgpu.py                      # every adapter, then the host
    python tools/bench_wgpu.py --adapter 7900       # adapters whose name holds this
    python tools/bench_wgpu.py --only chains        # or: groups, kernels
    python tools/bench_wgpu.py --profile            # and where a chain's time goes: submissions, waits, shaders
    python tools/bench_wgpu.py --update-baseline    # keep this machine's numbers in .benchmarks/
    python tools/bench_wgpu.py --check              # exit 1 where a number got more than 5% worse

Run it before and after changing a shader or a device stage, on discrete and integrated GPUs of more than one machine:
each driver compiles a shader its own way, and a change that costs nothing on one can slow another.

chains: the profiles whose every step has a device form, by channels, and the filter over rows alone (Msample/s).
groups: 8 signals of a 20 MS/s stream received together (rp.profile.group), times real time; the host: a
rp.profile.Decoder a signal, a thread each.
kernels: a parallel region's kernels by batch size, ms a frame (the LDPC decoder at rates 1/2 and 3/4, Es/N0 a little
above threshold so it iterates; BCH, clean and with 5 errors; the 8PSK demapper), then frame sync's
metric and the matched filter's reads (ms). Host: the kernel on numpy (the C++ kernels when built, on all cores).

An adapter runs in its own process (rpps._accel picks one a process). Each number is the best of --repeat runs after
one that compiles.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

import rpps as rp
from rpps.base.data import Digital, Mod
from rpps.base.kernel import Batch, Form
from rpps.parallel.kernel import kernel_of
from rpps.profile.steps import DECODE

import _bench

PROFILES = ("dvbs/qpsk_3_4", "ccsds/tm_concat", "ccsds/tm_rs")
BLOCK = 1 << 16
FS, SPS = 4e6, 4

def signal(name, samples):
    """(profile, `samples` of its transmission at Es/N0 14 dB)"""
    p = rp.profile.load(name)
    rng = np.random.default_rng(1)
    parts, n = [], 0
    if name.startswith("dvbs"):
        units = rng.integers(0, 256, (samples//1400, 188)).astype(np.uint8)
        units[:, 0] = 0x47
        data = units.tobytes()
    else:
        data = rng.integers(0, 256, 223*5*(samples//11000 + 2), dtype=np.uint8).tobytes()
    y = np.asarray(p.tx()(rp.Data(data, Fs=1e6, sps=1, flush=True))).astype(np.complex64).reshape(-1)
    if len(y) < samples:
        raise RuntimeError(f"{name}: {len(y)} samples transmitted, {samples} needed")
    y = y[:samples]/np.sqrt(np.mean(np.abs(y[:samples])**2))
    noise = rng.standard_normal(samples) + 1j*rng.standard_normal(samples)
    return p, (y + np.sqrt(SPS*10**(-14/10)/2)*noise).astype(np.complex64)

def host_run(p, y, channels, threads):
    """(Msample/s over all channels, one channel's output length) of the host's receiver, a thread a channel"""
    def one(_):
        rx, n, stream = p.rx(), 0, rp.Data(y[:0], Fs=FS, sps=SPS).stream
        for a in range(0, len(y), BLOCK):
            d = rp.Data(y[a:a + BLOCK], Fs=FS, sps=SPS, flush=a + BLOCK >= len(y), stream=stream)
            d.meta.pos = a # (without the stream and position, every block would start the receiver again)
            n += len(rx(d))
        return n
    with ThreadPoolExecutor(threads) as pool:
        t = time.perf_counter()
        out = list(pool.map(one, range(channels)))
        return channels*len(y)/(time.perf_counter() - t)/1e6, out[0]

def device_run(p, y, channels, repeat, profile=False):
    """(Msample/s, one channel's output length) with every step on the GPU; profile: print what one more run costs"""
    x = np.tile(y, (channels, 1))
    rx = rp.parallel.Channels(p, channels, FS, sps=SPS, block=BLOCK, messages=False)
    if rx.on_device != len(p.rx()):
        raise RuntimeError(f"{p.name}: not all on the device\n{rx.describe()}")
    def once():
        rx.reset()
        return sum(len(rx(x[:, a:a + BLOCK], flush=a + BLOCK >= x.shape[1])[0]) for a in range(0, x.shape[1], BLOCK))

    best, n = 0.0, 0
    for k in range(repeat + 1):
        t = time.perf_counter()
        n = once()
        if k: # (the first compiles)
            best = max(best, x.size/(time.perf_counter() - t)/1e6)
    if profile:
        with rp._accel.gpu().profile() as cost:
            once()
        passes = -(-x.shape[1]//BLOCK)
        print(f"{p.name} x{channels}, {passes} blocks: {cost}")
    return best, n

def fir_run(gpu, channels, repeat, samples):
    """Msample/s of the filter over rows alone, 41 taps, its output read once at the end of each run"""
    rng = np.random.default_rng(2)
    x = (rng.standard_normal((channels, BLOCK)) + 1j*rng.standard_normal((channels, BLOCK))).astype(np.complex64)
    fir = gpu.fir_stream(channels, rng.standard_normal(41).astype(np.float32))
    blocks, best = max(1, samples//BLOCK), 0.0
    for k in range(repeat + 1):
        t = time.perf_counter()
        for _ in range(blocks):
            fir.push(x).numpy()
        if k:
            best = max(best, blocks*x.size/(time.perf_counter() - t)/1e6)
    return best

WIDE, SIGNALS = 20e6, 8
OFFSETS = tuple(-5.6e6 + 1.6e6*k for k in range(SIGNALS))

def wide(name, seconds):
    """`seconds` of a 20 MS/s stream with a signal of the profile (1 MBd) at each of OFFSETS"""
    from rpps.signal.sample.fractional import FractionalPolyphase
    n = int(seconds*WIDE)
    _, y = signal(name, int(seconds*FS) + 4096)
    y = np.asarray(rp.Data(y, Fs=FS, sps=SPS) + FractionalPolyphase(WIDE/FS))[:n]
    t = np.arange(n)/WIDE
    return sum((np.roll(y, 100_003*k)*np.exp(2j*np.pi*f*t)).astype(np.complex64) for k, f in enumerate(OFFSETS))

def group_run(x, name, where, repeat):
    """Times real time of SIGNALS signals of x"""
    demods = [{"profile": name, "offset": f, "baud": FS/SPS} for f in OFFSETS]
    best = 0.0
    for _ in range(repeat):
        if where == "host":
            def one(demod):
                dec = rp.profile.Decoder.from_demod(demod, WIDE)
                for a in range(0, len(x), BLOCK):
                    dec.feed(x[a:a + BLOCK], start=a)
                dec.close()
            with ThreadPoolExecutor(min(SIGNALS, _bench.default_jobs())) as pool:
                t = time.perf_counter()
                list(pool.map(one, demods))
        else:
            from rpps.profile.group import Group, plan
            group = Group(plan(demods[0], WIDE), WIDE, rows=SIGNALS)
            for row, d in enumerate(demods):
                group.add(row, d["offset"])
            group.feed(x[:len(x)//4]) # (compiles, locks)
            t = time.perf_counter()
            for a in range(len(x)//4, len(x), BLOCK):
                group.feed(x[a:a + BLOCK])
            best = max(best, (len(x) - len(x)//4)/WIDE/(time.perf_counter() - t))
            continue
        best = max(best, len(x)/WIDE/(time.perf_counter() - t))
    return best

def group_rows(a, where):
    return [(f"group {name} x{SIGNALS}", group_run(wide(name, 1.0), name, where, a.repeat), "x real time", "higher", None)
            for name in a.profiles]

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

def front_cases(gpu, repeat, host):
    """(label, size, host seconds, device seconds) of the operations that are not kernels: frame sync's
    metric and the matched filter's reads (host None: no like-for-like host path)"""
    rng = np.random.default_rng(4)
    noise = lambda n: (rng.normal(size=n) + 1j*rng.normal(size=n)).astype(np.complex64)
    pre = noise(90)
    ep = float(np.sum(np.abs(pre)**2))
    for n in (32768, 262144):
        y = noise(n)
        cpu = best(lambda: rp._accel.native.preamble_metric(y, pre, ep), repeat) if host and rp._accel.available() else None
        yield ("preamble 90", n, cpu, best(lambda: gpu.preamble_metric(y, pre, ep), repeat) if gpu else None)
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

def timing(op, X, f, gpu, repeat, host):
    k = kernel_of(SimpleNamespace(id="b", rx=[(DECODE, op)], tx=[], controls={}), {})
    mk = lambda: Batch(np.array(X), f, [0]*len(X), X.shape[1])
    cpu = best(lambda: k.run(mk()), repeat) if host else None
    dev = None
    if gpu is not None:
        ref, got = k.run(mk()), k.run(mk(), gpu)
        same = np.mean(ref.x == got.x) if ref.x.dtype == bool else None
        if same is not None and same < 0.999:
            print(f"WARNING: {k.name}: GPU bits agree with the host on only {100*same:.2f}%")
        dev = best(lambda: k.run(mk(), gpu), repeat)
    return k.name, cpu, dev

def chain_rows(a, where):
    """[(name, value, unit, better, output length or None)] of this process's adapter, or of the host"""
    got = []
    for name in a.profiles:
        p, y = signal(name, a.samples)
        for channels in a.channels:
            if where == "host":
                threads = min(channels, _bench.default_jobs())
                rate, n = max(host_run(p, y, channels, threads) for _ in range(a.repeat))
            else:
                rate, n = device_run(p, y, channels, a.repeat, a.profile)
            got.append((f"{name} x{channels}", rate, "Msample/s", "higher", n))
    if where != "host":
        gpu = rp._accel.gpu()
        got += [(f"filter x{c}", fir_run(gpu, c, a.repeat, a.samples), "Msample/s", "higher", None) for c in a.channels]
    return got

def kernel_rows(a, where):
    """The same for the kernels and operations: times"""
    gpu = None if where == "host" else rp._accel.gpu()
    got = []
    for label, make in (("ldpc 1/2", lambda n: ldpc_case("dvbs2_64800_1_2", n, 0.85)),
                        ("ldpc 3/4", lambda n: ldpc_case("dvbs2_64800_3_4", n, 0.6)),
                        ("bch 1/2", lambda n: bch_case("dvbs2_1_2", n, 0)),
                        ("bch 1/2 +5", lambda n: bch_case("dvbs2_1_2", n, 5)),
                        ("demap 8psk", demap_case)):
        for n in a.batches:
            name, host, dev = timing(*make(n), gpu, a.repeat, host=gpu is None)
            got.append((f"{label} x{n}", 1000*(host if gpu is None else dev)/n, "ms/frame", "lower", None))
    for label, size, host, dev in front_cases(gpu, a.repeat, host=gpu is None):
        v = host if gpu is None else dev
        if v is not None:
            got.append((f"{label} {size}", 1000*v, "ms", "lower", None))
    return got

def cases(a, where):
    run = {"chains": chain_rows, "groups": group_rows, "kernels": kernel_rows}
    return [row for name, rows in run.items() if a.only in (None, name) for row in rows(a, where)]

def adapters(match):
    """The names of this machine's GPUs (not software ones)"""
    import wgpu
    names = [i["device"] for i in (x.info for x in wgpu.gpu.enumerate_adapters_sync())
             if i["adapter_type"] in ("DiscreteGPU", "IntegratedGPU")]
    return [n for n in dict.fromkeys(names) if not match or any(m.lower() in n.lower() for m in match)]

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--adapter", nargs="+", help="only adapters whose name holds one of these")
    ap.add_argument("--profiles", nargs="+", default=list(PROFILES))
    ap.add_argument("--channels", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--samples", type=int, default=1 << 21, help="samples a channel")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--only", choices=("chains", "groups", "kernels"))
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 64], help="kernels: frames a batch")
    ap.add_argument("--no-host", action="store_true", help="the GPUs only")
    ap.add_argument("--profile", action="store_true",
                    help="chains: also submissions, waits and the time in each shader, of one more run")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    _bench.add_args(ap)
    ap.set_defaults(threshold=0.05) # (GPU rates repeat within 2%; a compiler's slow path can cost 6%)
    a = ap.parse_args(argv)
    if a.child:
        print(json.dumps({"adapter": rp._accel.gpu().adapter["device"], "cases": cases(a, "gpu")}))
        return 0
    found = adapters(a.adapter)
    if not found:
        print("no GPU adapter" + (f" named {' or '.join(a.adapter)}" if a.adapter else ""))
        return 2
    rec = _bench.Record("wgpu")
    lengths = {}

    def show(where, rows):
        for name, value, unit, better, n in rows:
            print(f"{where:28s} {name:24s} {value:9.2f} {unit}", flush=True)
            rec.add(f"{where} {name}", value, unit, better)
            if n is not None:
                lengths.setdefault(name, {})[where] = n

    argv = sys.argv[1:] if argv is None else list(argv)
    for device in found:
        env = dict(os.environ, RPPS_GPU="wgpu", WGPUPY_WGPU_ADAPTER_NAME=device)
        run = subprocess.run([sys.executable, __file__, *argv, "--child", device], env=env, capture_output=True,
                             text=True)
        if run.returncode:
            print(run.stderr, file=sys.stderr)
            return 2
        *said, last = run.stdout.strip().splitlines()
        print("".join(line + "\n" for line in said), end="")
        got = json.loads(last)
        show(got["adapter"], got["cases"])
    if not a.no_host:
        show("host", cases(a, "host"))
    differ = {name: n for name, n in lengths.items() if len(set(n.values())) > 1}
    for name, n in differ.items():
        print(f"WARNING: {name}: output lengths differ: {n}")
    code = _bench.finish(a, rec)
    return code or int(bool(differ))

if __name__ == "__main__":
    sys.exit(main())
