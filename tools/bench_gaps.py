"""Identification of signals that come and go, whole against with its quiet cut out (rpps.analysis.monitor.channels.trimmed)

    python tools/bench_gaps.py                              # four burst profiles, duty 0.3 / 0.1 / 0.03, 5 seeds, 15 dB
    python tools/bench_gaps.py --only ble/adv --duty 0.05 --seeds 6 --jobs 6

A burst profile's own signal (tools/bench_ident.py's: packets with the gaps its transmitter leaves) has its gaps stretched
until the signal is on `duty` of the time, then put in noise in a channel twice its width (what the monitor cuts for
identify). `analysis.identify.signals(blind=True)` names it from that capture as it is (`whole`) and from `trimmed` of it.
Per duty and mode: the share named as the profile that sent it, the share of its family, what the profile's receive of the
capture reads back, and the seconds."""
import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import rpps as rp
from rpps.analysis.monitor.channels import trimmed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tests"))
import bench_ident as bi

PROFILES = ("ble/adv", "ieee802154g/fsk", "zwave/r2", "zwave/r3") # (those blind identification names at natural duty: bench_ident)
DUTIES = (0.3, 0.1, 0.03)

def stretch(x, duty):
    """x with the gaps between its bursts (runs of nonzero samples) lengthened so that it is on `duty` of the time (never shortened)"""
    on = np.abs(x) > 0
    d = np.diff(np.concatenate(([0], on.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if len(starts) < 2:
        return x
    total = int(on.sum()/duty)
    gap = max((total - int(on.sum()))//(len(starts) - 1), 0)
    out = [x[starts[0]:ends[0]]]
    for a, b, prev in zip(starts[1:], ends[1:], ends[:-1]):
        out += [np.zeros(max(gap, a - prev), x.dtype), x[a:b]]
    return np.concatenate(out)

def case(name, duty, mode, seed, esn0):
    rng = np.random.default_rng(seed)
    p, x, Fs, sps, _ = bi.SIGNALS[name](name, rng, 0.3)
    clean, x = bi.on_air(name, p, x, Fs, sps)
    ref = bi.reference(name, clean, Fs, sps, p)
    x = stretch(x, duty)
    z, Fc, off = bi.place(x, Fs, sps, max(esn0, bi.pb.ESN0_MIN.get(name, 0)), 2, 0.125, seed)
    if mode == "trim":
        z = trimmed(z, Fc)
    t = time.perf_counter()
    sv = list(rp.analysis.survey(rp.source.Memory(z, Fs=Fc)))
    out = {"named": 0, "family": 0, "receives": 0.0, "box": 0}
    near = [s for s in sv if abs(s.mid - off) <= 0.5*Fs]
    if near:
        q = rp.analysis.identify.signals(rp.source.Memory(z, Fs=Fc), survey=sv, signals=[min(near, key=lambda s: abs(s.mid - off))], blind=True)[0]
        named = q.profile_name
        out["box"] = 1
        out["named"] = int(named == name)
        out["family"] = int(bool(named) and named.split("/")[0] == name.split("/")[0])
        if ref and q.demod:
            out["receives"] = bi.received(q.demod, z, Fc, ref)[0]
    out["seconds"] = time.perf_counter() - t
    out["samples"] = len(z)
    return out

def _run(a):
    try:
        os.nice(10)
        return a, case(*a)
    except Exception as e:
        return a, {"error": f"{type(e).__name__}: {e}"}

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", nargs="+", default=PROFILES)
    ap.add_argument("--duty", nargs="+", type=float, default=DUTIES)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--esn0", type=float, default=15.0)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--window", type=float, help="settings.monitor.TRIM_WINDOW [s]")
    ap.add_argument("--margin", type=float, help="settings.monitor.TRIM_MARGIN [s]")
    a = ap.parse_args(argv)
    from rpps.analysis import settings
    for key, value in (("TRIM_WINDOW", a.window), ("TRIM_MARGIN", a.margin)):
        if value is not None:
            setattr(settings.monitor, key, value) # (before the workers fork)
    cases = [(n, d, m, s, a.esn0) for n in a.only for d in a.duty for s in range(a.seeds) for m in ("whole", "trim")]
    with mp.get_context("fork").Pool(a.jobs) as pool:
        results = list(pool.imap_unordered(_run, cases))
    for c, r in results:
        if "error" in r:
            print("error", c, r["error"])
    print(f"{'profile':18}{'duty':>6}{'mode':>7}{'named':>7}{'family':>8}{'reads':>7}{'seconds':>9}{'samples':>10}")
    for n in a.only:
        for d in a.duty:
            for m in ("whole", "trim"):
                rs = [r for c, r in results if c[:3] == (n, d, m) and "error" not in r]
                if rs:
                    f = lambda k: np.mean([r[k] for r in rs])
                    print(f"{n:18}{d:6g}{m:>7}{f('named'):7.2f}{f('family'):8.2f}{f('receives'):7.2f}{f('seconds'):9.1f}{f('samples'):10.0f}")
    for m in ("whole", "trim"):
        rs = [r for c, r in results if c[2] == m and "error" not in r]
        print(f"all {m}: named {np.mean([r['named'] for r in rs]):.2f} reads {np.mean([r['receives'] for r in rs]):.2f} seconds {np.sum([r['seconds'] for r in rs]):.0f}")

if __name__ == "__main__":
    main()
