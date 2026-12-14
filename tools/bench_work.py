"""The work the library does, counted exactly, and its CPU time: a measure of processing cost that a busy machine does not move

    python tools/bench_work.py                       # every workload, in a process each (cold caches: the counts are repeatable)
    python tools/bench_work.py --only check-btbr scan-rs
    python tools/bench_work.py --update-baseline     # keep it in .benchmarks/work/ (--check compares)
    python tools/bench_work.py --check               # exit 1 when a count grew, or the CPU time rose beyond --threshold

Wall time moves with whatever else the machine runs. This reads two things that do not:
  counters   `rpps._work`: definitions loaded, profiles and steps built, operators copied, scans run, solves made. A
             count is exact for a seeded workload; one that grows is repeated work, whatever the machine is doing.
  memory     the most the process held while the workload ran, and what that is over what it held before (its input): a
             workload a process; --limit-gb (default 1) makes a growth beyond it an error;
             `tools/bench_monitor.py` measures what a monitor's run keeps growing by
  CPU time   `time.process_time` (no waiting, no other process's share) over a calibration loop timed in the same
             process (an FFT, a dict loop and a copy: a slower or busier core moves both), and per input sample where
             the workload has a size.

A count that changes on purpose (a search that tries fewer hypotheses) is a line to review: --update-baseline.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

try:
    import resource
except ImportError: # (Windows: no peak to read)
    resource = None

import numpy as np

import _bench

HERE = Path(__file__).resolve().parent
CHECKS = ("ble/adv", "dect/pp", "ieee80211b/1m", "lte/downlink", "dvbs2/mis", "zwave/r1") # a burst, a block, a branch, an OFDM...

# A workload is `prepare()` -> (run, n, unit): what is made for it (signals, scenes) is not measured or counted; `run()` is

def check_btbr():
    import rpps as rp
    return (lambda: rp.profile.check("btbr/acl", loopback=True, packet="dh5", bytes=300)), None, None

def check_many():
    import rpps as rp
    def run():
        for name in CHECKS:
            rp.profile.check(name, loopback=True)
    return run, None, None

def survey_scenes():
    import bench_boxes as BB
    import rpps as rp
    scenes = [BB.make(kind, 0) for kind in ("standards", "afsk")]
    def run():
        for z, Fs, _ in scenes:
            list(rp.analysis.survey(rp.source.Memory(z, Fs=Fs)))
    return run, sum(len(z) for z, _, _ in scenes), "sample"

def identify_4():
    import bench_ident as BI
    import rpps as rp
    cases = []
    for k, name in enumerate(("dvbs/qpsk_3_4", "ieee80211b/1m", "ax25/afsk1200", "ble/adv")):
        rng = np.random.default_rng(7 + k)
        p, x, Fs, sps, _ = BI.SIGNALS[name](name, rng, 0.2)
        clean, x = BI.on_air(name, p, x, Fs, sps)
        z, Fc, off = BI.place(x, Fs, sps, 15.0, 2, 0.125, 7 + k)
        cases.append((z, Fc, off))
    def run():
        for z, Fc, off in cases:
            mem = rp.source.Memory(z, Fs=Fc)
            sv = list(rp.analysis.survey(mem))
            near = [s for s in sv if abs(s.mid - off) <= 0.5*Fc]
            if near:
                rp.analysis.identify.signals(mem, survey=sv, signals=[min(near, key=lambda s: abs(s.mid - off))], blind=True)
    return run, sum(len(z) for z, _, _ in cases), "sample"

def identify_tdma():
    """30 QPSK bursts (a shared preamble, BCH(63,51) words), each with its own phase and offset: each demodulated alone"""
    import rpps as rp
    from rpps.code.types.bchgf import bchgf
    from rpps.logger import Logger
    rng = np.random.default_rng(1)
    q = rp.symbol.load("qpsk")
    pre = np.asarray(q.points)[rng.integers(0, 4, 32)]
    code = bchgf(Logger().Child("t", 0), 63, 51, 6, 0x43, 2)
    Fs, sps = 1.6e6, 16
    shape = rp.wave.Shape(sps, rp.signal.filters.load("pulse/rrc/0p35"))
    xs = []
    for _ in range(30):
        bits = np.asarray(code.encode(rng.integers(0, 2, 51*16).astype(bool)), np.uint8)
        w = np.asarray((rp.Data(np.concatenate([pre, q.modulate(bits)]).astype(np.complex64), Fs=Fs/sps, sps=1) + shape).data)
        xs += [np.zeros(int(rng.integers(1200, 2400)), np.complex64),
               w*np.exp(1j*(2*np.pi*rng.uniform(-200, 200)/Fs*np.arange(len(w)) + rng.uniform(0, 2*np.pi)))]
    x = np.concatenate(xs + [np.zeros(2000, np.complex64)])
    x = x*np.exp(2j*np.pi*150e3/Fs*np.arange(len(x)))
    y = (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    return (lambda: rp.analysis.identify.signals(rp.source.Memory(y, Fs=Fs))), len(y), "sample"

def rx_bursts():
    import bench_profile as PB
    p, x, Fs, sps, _ = PB.SIGNALS["ble/adv"]("ble/adv", np.random.default_rng(5), 0.26)
    return (lambda: PB.run(p, x, Fs, sps, 1 << 16)), len(x), "sample"

def rx_heavy():
    """The receivers that hold the most (a DVB-S2 frame, an LTE and an NR downlink, 802.11b): their memory is what is measured"""
    import bench_profile as PB
    made = []
    for name, seconds in (("dvbs2/normal", 0.3), ("lte/downlink", 0.05), ("nr/downlink", 0.05), ("ieee80211b/1m", 0.05)):
        if name in PB.SIGNALS:
            made.append(PB.SIGNALS[name](name, np.random.default_rng(9), seconds))
    def run():
        for p, x, Fs, sps, _ in made:
            PB.run(p, x, Fs, sps, 1 << 16)
    return run, sum(len(m[1]) for m in made), "sample"

def scan_rs():
    from rpps.analysis.identify import _scans
    rng = np.random.default_rng(3)
    blocks = [rng.integers(0, 2, 65536, dtype=np.uint8), rng.integers(0, 2, 131072, dtype=np.uint8)]
    def run():
        for bits in blocks:
            _scans.scan_rs(bits)
    return run, sum(map(len, blocks)), "bit"

WORKLOADS = {"check-btbr": check_btbr, "check-many": check_many, "survey-scenes": survey_scenes, "identify-4": identify_4, "identify-tdma": identify_tdma,
             "rx-bursts": rx_bursts, "rx-heavy": rx_heavy, "scan-rs": scan_rs}

def calibrate():
    """Seconds of CPU a fixed mix takes now (an FFT, a dict loop, a copy of nested lists), best of 3"""
    x = np.random.default_rng(0).standard_normal(1 << 16) + 0j
    best = 1e9
    for _ in range(3):
        t = time.process_time()
        for _ in range(40):
            np.fft.fft(x)
        d = {}
        for i in range(200000):
            d[i % 977] = d.get(i % 977, 0) + i
        import copy
        for _ in range(200):
            copy.deepcopy([[i, {"a": i}] for i in range(100)])
        best = min(best, time.process_time() - t)
    return best

def rss():
    """This process's resident memory now [MB]"""
    return int(Path("/proc/self/statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE")/2**20

def reset_peak():
    """Start the process's peak resident memory again from what it holds now (Linux); False where it can't"""
    try:
        Path("/proc/self/clear_refs").write_text("5")
        return True
    except OSError:
        return False

def peak_mb(since_reset):
    """The most the process held [MB]: since `reset_peak` where that worked, else over its whole life (the setup counted)"""
    if since_reset:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])/1024
    return None if resource is None else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024

def one(name):
    """Run a workload in this process: {"cpu", "calib", "n", "unit", "counts"}"""
    from rpps import _work
    import rpps as rp # (imported before the clock: the cost of the library's own import is not the workload's)
    rp.profile.load("btbr/acl")
    rp.analysis.survey # (the packages are imported on first use: not in the workload's time)
    import rpps.analysis.identify, rpps.analysis.burst # noqa: F401
    calib = calibrate()
    run, n, unit = WORKLOADS[name]()
    before, reset = rss(), reset_peak()
    with _work.counting() as c:
        t = time.process_time()
        run()
        cpu = time.process_time() - t
    peak = peak_mb(reset) # (nothing sampled: no cost)
    return {"cpu": cpu, "calib": calib, "n": n, "unit": unit, "counts": dict(c), "peak_mb": peak,
            "grown_mb": None if peak is None else max(peak - before, 0.0)}

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=list(WORKLOADS), default=list(WORKLOADS))
    ap.add_argument("--limit-gb", type=float, default=1.0, help="a workload's memory grown by more than this is an error (a profile's receive: 1 GB)")
    ap.add_argument("--one", choices=list(WORKLOADS), help=argparse.SUPPRESS)
    _bench.add_args(ap)
    a = ap.parse_args(argv)
    if a.one:
        print(json.dumps(one(a.one)))
        return 0
    rec, over = _bench.Record("work"), []
    for name in a.only:
        r = subprocess.run([sys.executable, str(HERE/"bench_work.py"), "--one", name], capture_output=True, text=True,
                           env={**os.environ, "PYTHONHASHSEED": "0"})
        if r.returncode:
            print(f"{name}: failed\n{r.stderr[-2000:]}")
            return 1
        out = json.loads(r.stdout.strip().splitlines()[-1])
        rel = out["cpu"]/out["calib"]
        per = f"  {out['cpu']/out['n']*1e9:,.0f} ns/{out['unit']}" if out["n"] else ""
        held = "" if out["peak_mb"] is None else f"  peak {out['peak_mb']:,.0f} MB (+{out['grown_mb']:,.0f})"
        print(f"{name:<14}{out['cpu']:>7.2f} s cpu  {rel:>6.1f}x calibration{per}{held}")
        if out["peak_mb"] is not None:
            rec.add(f"{name} peak memory", out["peak_mb"], "MB", "lower", tol=max(50.0, 0.15*out["peak_mb"]))
            rec.add(f"{name} memory grown", out["grown_mb"], "MB", "lower", tol=max(50.0, 0.15*out["grown_mb"]))
            if out["grown_mb"] > 1024*a.limit_gb:
                over.append(f"{name}: +{out['grown_mb']:,.0f} MB")
        for k, v in sorted(out["counts"].items()):
            print(f"    {k:<24}{v:>12,}")
        rec.add(f"{name} cpu", rel, "x calibration", "lower")
        for k, v in out["counts"].items():
            rec.add(f"{name} {k}", v, "count", "lower", tol=max(2.0, 0.02*v))
    status = _bench.finish(a, rec)
    if over:
        print(f"over {a.limit_gb:g} GB: {'; '.join(over)}")
        return 1
    return status

if __name__ == "__main__":
    sys.exit(main())
