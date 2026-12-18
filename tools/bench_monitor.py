"""A whole `rpps monitor` run measured: its speed, its memory, and what it keeps as signals come and go

    python tools/bench_monitor.py                          # a minute of stream
    python tools/bench_monitor.py --minutes 60             # a soak (before a release)
    python tools/bench_monitor.py --live                   # paced as a radio: what is lost
    python tools/bench_monitor.py --update-baseline        # keep it in .benchmarks/ (--check compares)

The stream (4 MS/s, made as it is fed, so it takes no memory of its own) holds a carrier that stays (ccsds/tm_rs), one
that comes and goes (dvbs/qpsk_3_4), and short narrow bursts at new places all the time: what a busy band does to the
monitor's lists. Everything the monitor starts (identify's and the receivers' processes) is counted.

Look at: a block's time at the end against the start (work that grows with what has been seen), the memory growing a
minute after the first half (a leak, or lists that are never cut), and how much the monitor holds against the signals
it has made.
"""
import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import _bench
import rpps as rp

FS, BLOCK = 4e6, 65536
STEADY, COMING = -1.35e6, 1.35e6     # [Hz] the two carriers
ON, OFF = 3.0, 4.0                   # [s] ... the second's times
EVERY, LASTS = 0.1, 0.06             # [s] a narrow burst, and how long it is
SPAN = 0.65e6                        # [Hz] ... either side of the centre
SYMBOLS = (160, 320, 640)            # ... samples a symbol: its width
NOISE = 0.05

def carrier(name, seed, seconds=1.0):
    """`seconds` of a 1 MBd signal at unit power, 4 samples a symbol"""
    r = np.random.default_rng(seed)
    p = rp.profile.load(name, sps=4, **({"depth": 2} if name == "ccsds/tm_rs" else {}))
    if name == "ccsds/tm_rs":
        bits = r.integers(0, 2, 8*223*2*(int(seconds*1e6/4080) + 3)).astype(bool)
    else:
        pk = r.integers(0, 256, (int(seconds*1e6*2/1632) + 2, 188)).astype(np.uint8)
        pk[:, 0] = 0x47
        bits = np.unpackbits(pk.ravel()).astype(bool)
    x = np.asarray(p.tx()(rp.Data(bits, Fs=1e6, sps=1, flush=True)).data, np.complex64)[:int(seconds*FS)]
    return x/np.sqrt(np.mean(np.abs(x)**2))

class Scene:
    """The stream, a block at a time, the same for a seed"""
    def __init__(self, seed):
        self.seed = seed
        r = np.random.default_rng(seed)
        self.noise = (NOISE*(r.standard_normal(1 << 20) + 1j*r.standard_normal(1 << 20))).astype(np.complex64)
        self.steady, self.coming = carrier("ccsds/tm_rs", seed + 1), carrier("dvbs/qpsk_3_4", seed + 2)

    def _add(self, y, x, f, a, at):
        """x (its sample 0 at stream index `at`, repeated) at `f` Hz into y, the block that begins at `a`"""
        part = np.take(x, np.arange(a - at, a - at + len(y)), mode="wrap")
        y += part*np.exp(2j*np.pi*((f/FS*np.arange(a, a + len(y))) % 1.0)).astype(np.complex64)

    def _burst(self, k):
        r = np.random.default_rng((self.seed, k))
        sps = int(r.choice(SYMBOLS))
        symbols = np.exp(0.5j*np.pi*(r.integers(0, 4, int(LASTS*FS)//sps) + 0.5))
        return (0.4*np.repeat(symbols, sps)).astype(np.complex64), float(r.uniform(-SPAN, SPAN))

    def block(self, a, n=BLOCK):
        y = np.take(self.noise, np.arange(a, a + n), mode="wrap")
        self._add(y, self.steady, STEADY, a, 0)
        if (a/FS) % (ON + OFF) < ON:
            self._add(y, self.coming, COMING, a, 0)
        period = int(EVERY*FS)
        for k in range(max((a - int(LASTS*FS))//period, 0), (a + n)//period + 1):
            x, f = self._burst(k)
            lo, hi = max(a, k*period), min(a + n, k*period + len(x))
            if lo < hi:
                self._add(y[lo - a:hi - a], x[lo - k*period:hi - k*period], f, lo, lo)
        return y

def shm():
    try:
        return shutil.disk_usage("/dev/shm").used
    except OSError:
        return None

def held(mon):
    """What the monitor keeps, by name"""
    return {"tracks": len(mon.tracks), "entries": len(mon.file.signals), "statuses": len(mon.receiver.status),
            "names": len(mon.names), "known demods": len(mon.identifier.known)}

def run(scene, seconds, out, live, jobs):
    events = {"appeared": 0, "identified": 0, "receiving": 0, "failed": 0}
    first = {}
    def report(event, key, info):
        if event in events:
            events[event] += 1
            first.setdefault(event, info["time"])
    blocks = int(seconds*FS)//BLOCK
    took, rows, lost = np.zeros(blocks), [], 0 # a row: (stream seconds, bytes, what is held)
    shm0, shm_peak = shm(), 0
    with _bench.Peak() as mem:
        mon = rp.analysis.Monitor(FS, out, live=live, jobs=jobs, report=report)
        began = time.perf_counter()
        for i in range(blocks):
            y = scene.block(i*BLOCK)
            if live:
                late = time.perf_counter() - began - (i + 1)*BLOCK/FS
                if late > rp.analysis.settings.monitor.QUEUE: # (a radio's reader drops what it can't hold)
                    lost += BLOCK
                    took[i] = np.nan
                    continue
                time.sleep(max(-late, 0.0))
            t = time.perf_counter()
            mon.feed(y, start=i*BLOCK)
            took[i] = time.perf_counter() - t
            if i % max(blocks//100, 1) == 0 or i == blocks - 1:
                each = _bench.memory_each()
                own = each.pop(os.getpid(), None)
                rows.append(((i + 1)*BLOCK/FS, mem.look(), held(mon), own, sorted(each.values(), reverse=True)))
                if shm0 is not None:
                    shm_peak = max(shm_peak, shm() - shm0)
            if i % max(blocks//10, 1) == 0 and i:
                t_, m, h, own, rest = rows[-1]
                mb = "-" if own is None else (f"{m/2**20:6.0f} MB: {own/2**20:.0f} the monitor's, " +
                                              " ".join(f"{v/2**20:.0f}" for v in rest))
                print(f"  {t_:7.0f} s  {mb}  "
                      f"{1e3*np.nanmedian(took[max(i - blocks//10, 0):i]):6.2f} ms a block  "
                      + "  ".join(f"{v} {k}" for k, v in h.items()), flush=True)
        elapsed = time.perf_counter() - began
        t = time.perf_counter()
        mon.close(finish=False) # (what was not identified by the end is left: the feeding is what is measured)
        closing = time.perf_counter() - t
    good = sum(s.get("received", {}).get("good", 0) for s in mon.file.signals)
    lost += sum(s.get("dropped", 0) for s in mon.status.values())
    return {"took": took, "rows": rows, "elapsed": elapsed, "peak": mem.peak, "events": events, "first": first,
            "lost": lost, "good": good, "closing": closing, "shm": None if shm0 is None else shm_peak, "held": rows[-1][2],
            "seconds": blocks*BLOCK/FS}

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--minutes", type=float, default=1.0, help="of stream")
    ap.add_argument("--live", action="store_true", help="paced as a radio: what falls behind is lost")
    ap.add_argument("--jobs", type=int, default=2, help="signals identified at once (the monitor's)")
    ap.add_argument("--seed", type=int, default=1)
    _bench.add_args(ap)
    a = ap.parse_args()
    scene = Scene(a.seed)
    with tempfile.TemporaryDirectory() as out:
        r = run(scene, 60*a.minutes, Path(out), a.live, a.jobs)
    n = len(r["took"])
    # (the first tenth is the start: processes, caches)
    early, end = np.nanmedian(r["took"][n//10:n*35//100]), np.nanmedian(r["took"][n*3//4:])
    rec = _bench.Record("monitor_live" if a.live else "monitor")
    if not a.live:
        rec.add("real time", r["elapsed"]/r["seconds"], "x", "lower")
    rec.add("block, early", 1e3*early, "ms", "lower")
    rec.add("block, end", 1e3*end, "ms", "lower")
    rec.add("block, end over early", end/early, "x", "lower", tol=0.3)
    later = [(t, m, own) for t, m, _, own, _ in r["rows"] if own is not None and t >= r["seconds"]/2]
    if len(later) > 2:
        rec.add("memory peak", r["peak"]/2**20, "MB", "lower")
        t, m, own = (np.array(v, float) for v in zip(*later))
        rec.add("memory growth", 60*np.polyfit(t, m, 1)[0]/2**20, "MB/min", "lower", tol=50.0)
        rec.add("the monitor's own growth", 60*np.polyfit(t, own, 1)[0]/2**20, "MB/min", "lower", tol=10.0)
    if r["shm"] is not None:
        rec.add("shared memory peak", r["shm"]/2**20, "MB", "lower", tol=64.0)
    for name, v in r["held"].items():
        rec.add(f"{name} held", v, "", "lower")
    rec.add("signals identified", r["events"].get("identified", 0), "", "higher") # (more of them is more work: read the real time with it)
    rec.add("good messages", r["good"], "", "higher")
    rec.add("first identified at", r["first"].get("identified"), "s", "lower")
    if a.live:
        rec.add("samples lost", r["lost"]/(r["seconds"]*FS), "share", "lower", tol=0.02)
    print(f"\n{r['seconds']:.0f} s of stream in {r['elapsed']:.0f} s, then {r['closing']:.0f} s to close; " +
          ", ".join(f"{v} {k}" for k, v in r["events"].items()))
    for name, v in rec.results.items():
        print(f"  {name:<24} {'-' if v['value'] is None else format(v['value'], '.4g')} {v['unit']}")
    return _bench.finish(a, rec)

if __name__ == "__main__":
    sys.exit(main())
