"""The burst tooling (rpps.analysis.burst) against synthetic scenes: speed, recall, grouping, and what the trial reads

    python tools/bench_bursts.py                     # speed over 4 s of noise at 20 MS/s, 8 scene seeds, the trials
    python tools/bench_bursts.py --seeds 16 --skip-trials
    python tools/bench_bursts.py --update-baseline   # keep this machine's numbers in .benchmarks/ (--check compares)

  speed      `find` over noise and bursts at 20 MS/s: Msamples a second (the stream, in blocks of a million)
  recall     the share of the scene's bursts (tests/support/bursts.py: a hopper over 5 channels, QPSK, OOK, LoRa-like
             chirps; the pulses of a keyed packet joined) that an inventory has, a system at a time, and the false bursts
             in noise alone a minute of 20 MS/s would have
  groups     the scenes whose groups are the four systems, only the hopper hopping (share of the seeds)
  carriers   rp.sync.Bursts on 16 and 48 known carriers at 20 MS/s, lightly and heavily loaded: seconds taken for each
             second of air (16 are channelized one by one, 48 read from the filter bank), and the bursts found of those sent
  trials     each system tried: the hopper at its rate (FSK, 100 kBd), QPSK at its rate, the OOK rate, the chirps' SF and
             bandwidth; real LoRa frames (explicit header, both sync words) named by their CRCs; Z-Wave R3 and 802.15.4g
             frames named; seconds each took
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

import rpps as rp
from rpps.analysis import burst, settings

import _bench

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tests")) # (support.bursts, support.lora)
from support.bursts import noise_like, place_bursts, profile_bursts, scene
from support.lora import explicit_frame

def hits(inv, truth, kind):
    T = [t for t in truth if t.kind == kind]
    found = sum(bool(((np.minimum(inv.t1, t.t1) - np.maximum(inv.t0, t.t0) > 0.5*(t.t1 - t.t0))
                      & (np.abs(inv.freq - t.freq) < t.width/2)).any()) for t in T)
    return found, len(T)

def speed(rec, seconds, Fs=20e6):
    rng = np.random.default_rng(0)
    n = int(seconds*Fs)
    x = noise_like(rng, n)
    burst.find(x[:1 << 20], Fs) # (warm up)
    t = time.perf_counter()
    inv = burst.find(x, Fs)
    dt = time.perf_counter() - t
    rec.add("find noise Msamples/s", n/dt/1e6, "MS/s")
    print(f"find, noise alone at 20 MS/s: {n/dt/1e6:.1f} MS/s, {len(inv)} false bursts in {seconds:g} s "
          f"(~{len(inv)*60/seconds:.2g} a minute)")
    rec.add("false bursts a minute", len(inv)*60/seconds, "bursts", "lower", tol=2.0)

def scenes(rec, seeds):
    got = {k: [0, 0] for k in ("gfsk", "qpsk", "ook", "chirp")}
    good, t_find = 0, 0.0
    for seed in range(seeds):
        x, Fs, truth = scene(np.random.default_rng(seed), seconds=1.0, snr_db=0.0)
        t = time.perf_counter()
        inv = burst.find(x, Fs)
        t_find += time.perf_counter() - t
        j = inv.close_gaps(settings.burst.JOIN)
        for k in got:
            a, b = hits(j, truth, k)
            got[k][0] += a
            got[k][1] += b
        gs = inv.groups()
        hop = [g for g in gs if g.hopping]
        ok = len(hop) == 1 and len(hop[0].channels) == 5 and abs(hop[0].spacing - 400e3) < 8e3 and len(gs) == 4
        good += ok
    for k, (a, b) in got.items():
        rec.add(f"recall {k}", a/b, "share", tol=0.05)
        print(f"recall {k:6s} {a}/{b} = {a/b:.2f}")
    rec.add("scenes grouped", good/seeds, "share", tol=0.1)
    print(f"groups: the four systems, only the hopper hopping, in {good} of {seeds} scenes; find {t_find/seeds*1e3:.0f} ms a 1 s, 4 MS/s scene")

def loaded(rng, n, Fs, count, load):
    """(samples, carriers, bursts sent): 2 ms QPSK bursts on `count` carriers, each on the air `load` of the time"""
    spacing = 0.8*Fs/count
    width = 0.7*spacing
    freqs = (np.arange(count) - (count - 1)/2)*spacing
    x = 0.1*(rng.standard_normal(n) + 1j*rng.standard_normal(n)).astype(np.complex64)
    L, sps = int(2e-3*Fs), max(2, int(round(Fs/(0.7*width))))
    sent = 0
    for f in freqs:
        t = int(rng.uniform(2e-3, 6e-3)*Fs)
        while t + L < n:
            s = np.exp(0.5j*np.pi*rng.integers(0, 4, L//sps + 1))
            s = np.interp(np.arange(L), np.arange(len(s))*sps, s)
            x[t:t + L] += (0.5*s*np.exp(2j*np.pi*f/Fs*np.arange(t, t + L))).astype(np.complex64)
            sent += 1
            t += int(L/load)
    return x, [{"freq": f, "width": width} for f in freqs], sent

def carriers(rec, Fs=20e6, seconds=0.25):
    n = int(Fs*seconds)
    for count in (16, 48):
        for load in (0.1, 0.5):
            x, plan, sent = loaded(np.random.default_rng(0), n, Fs, count, load)
            best, found = None, 0
            for _ in range(3): # (the first also warms up)
                op = rp.sync.Bursts(carriers=plan, factor=6, win=32, min_s=0.5e-3)
                t = time.perf_counter()
                found = sum(len(blk + op) for blk in rp.source.Memory(x, Fs=Fs)(1 << 18))
                dt = (time.perf_counter() - t)/seconds
                best = dt if best is None else min(best, dt)
            name = f"{count} carriers {load:.0%}"
            rec.add(f"{name} s per s of air", best, "s", "lower")
            rec.add(f"{name} found", found/sent, "share", tol=0.05)
            print(f"Bursts, {count} carriers {load:4.0%} loaded: {best:5.2f} s a second of air, {found} bursts of {sent}")

def trials(rec, only=None):
    out = []
    x, Fs, _ = scene(np.random.default_rng(1), seconds=1.0, snr_db=0.0)
    gs = burst.find(x, Fs).groups()
    pick = lambda f: [g for g in gs if abs(g.channels[0] - f) < 60e3 and len(g.channels) == 1][0]
    cases = [("hopper FSK", [g for g in gs if g.hopping][0], lambda t: t.kind == "constant" and t.fsk.M == 2 and abs(t.fsk.baud/100e3 - 1) < 0.02),
             ("QPSK", pick(0.9e6), lambda t: t.kind == "linear" and abs(t.linear.baud/50e3 - 1) < 0.01),
             ("OOK", pick(1.4e6), lambda t: t.kind == "ook" and abs(t.ook["rate"]/5e3 - 1) < 0.1),
             ("chirps", pick(-1.6e6), lambda t: t.kind == "chirp" and t.lora["sf"] == 7 and t.lora["bw"] == 125e3)]
    for name, g, ok in cases:
        t0 = time.perf_counter()
        t = burst.trial(g, x, profiles=False)
        dt = time.perf_counter() - t0
        out.append((name, bool(ok(t)), dt))
    rng = np.random.default_rng(7)
    for sf, sync, label, count in ((7, 0x34, "LoRaWAN", 8), (9, 0x2B, "Meshtastic", 5)):
        Fs = 1e6
        y = noise_like(rng, int(Fs*(1.2 if sf == 7 else 1.6)))
        fr = [explicit_frame(bytes(rng.integers(0, 256, 12).tolist()), sf, sync=sync).astype(np.complex64) for _ in range(count)]
        place_bursts(rng, y, Fs, fr, 125e3, [-300e3], 10, t_from=0.003, gap=(0.05, 0.1))
        g = max(burst.find(y, Fs).groups(), key=len)
        t0 = time.perf_counter()
        t = burst.trial(g, y)
        dt = time.perf_counter() - t0
        passed = t.profiles[0][2] if t.profiles else 0
        out.append((f"LoRa SF{sf} {label}: {passed}/{count} CRCs", bool(t.named and t.lora["sync"] == sync and passed >= 0.7*count), dt))
    for name, ch in (("zwave/r3", [-1.2e6, -0.8e6, -0.4e6]), ("ieee802154g/fsk", [0.6e6])):
        rng = np.random.default_rng(5)
        Fs = 4e6
        y = noise_like(rng, int(Fs))
        frames, bFs = profile_bursts(rng, name, 40, nbytes=16)
        place_bursts(rng, y, Fs, frames, bFs, ch, 20, gap=(1e-3, 4e-3))
        g = max(burst.find(y, Fs).groups(), key=len)
        t0 = time.perf_counter()
        t = burst.trial(g, y)
        out.append((f"{name} named", t.named == name, time.perf_counter() - t0))
    for name, ok, dt in out:
        print(f"trial {name:34s} {'ok' if ok else 'WRONG':5s} {dt:6.2f} s")
        rec.add(f"trial {name.split(':')[0]}", float(ok), "ok", tol=0.0)
        rec.add(f"trial {name.split(':')[0]} seconds", dt, "s", "lower")

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seconds", type=float, default=4.0, help="noise for the speed and false-burst count, at 20 MS/s")
    ap.add_argument("--seeds", type=int, default=8, help="scenes for recall and grouping")
    ap.add_argument("--skip-trials", action="store_true", help="no trials (the LoRa ones take a minute)")
    _bench.add_args(ap)
    a = ap.parse_args(argv)
    rec = _bench.Record("bursts")
    print(f"native={rp._accel.available()}\n")
    speed(rec, a.seconds)
    scenes(rec, a.seeds)
    carriers(rec)
    if not a.skip_trials:
        trials(rec)
    return _bench.finish(a, rec)

if __name__ == "__main__":
    sys.exit(main())
