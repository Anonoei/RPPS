"""BER and FER of the main forward error correction codes over BPSK / AWGN: curves, charts and a baseline to catch a
decoder getting worse

    python tools/bench_fec.py                               # every code below; charts in .benchmarks/fec/charts/
    python tools/bench_fec.py --update-baseline             # keep this run as the baseline (curves and thresholds)
    python tools/bench_fec.py --check                       # compare with it; exit 1 on a regression
    python tools/bench_fec.py --only ldpc turbo/lte         # whole families, or codes by any part of a name
    python tools/bench_fec.py --quick                       # a tenth of the bits: a look, not a comparison
    python tools/bench_fec.py --list

Each code sends random words, BPSK, white noise at Eb/N0 [dB] per information bit (the rate counted as sent, tails and
punctured bits included), and decodes them with its definition's own decoder: LLRs where it takes them, hard bits
otherwise (and where a case says hard). Eb/N0 rises from the case's start until the BER is under --floor. A point runs
until --frames words have failed or --bits information bits are sent. The seed, the code and the Eb/N0 fix the noise, so
the same decoder gives the same counts: any difference is the decoder's.

Recorded, per code: the Eb/N0 at which the BER falls to 1e-3 and the FER to 1e-2, read off the curve (log of the rate,
linear in dB). A rise of more than --db dB against the baseline is a regression. Written to .benchmarks/fec/:
curves.json (every point: this run), baseline.json and baseline_curves.json (--update-baseline), and one chart a family,
the baseline's curves dashed behind this run's (needs matplotlib).

The turbo product code (64,57)^2 with chase 5 and 8 iterations is drawn beside AFF3CT's error_rate_references (TURBO_PROD/AWGN/BPSK/BCH1, chase 5,
8 iterations, alpha 0.5): BER 1.2e-2 / 1.2e-3 / 1.2e-5 at 2.5 / 2.75 / 3.0 dB; RPPS is about 0.1 dB from it. Pyndiah's alpha
rising to 1.0 lets words that fail diverge past four iterations, and a bit with no competing candidate must not get an
extrinsic that pushes against the channel (both found 2026-11-20).
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
import zlib
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1") # (each worker one thread)

import numpy as np

import rpps as rp

import _bench

BER_AT, FER_AT = 1e-3, 1e-2 # Where a curve's threshold is read

class Case:
    def __init__(self, family, label, code, start, step=0.5, params=None, bits=None, hard=False, span=8.0, decoder=None):
        self.family, self.label, self.code, self.start, self.step = family, label, code, start, step
        self.params, self.bits, self.hard, self.span = dict(params or {}), bits, hard, span
        self.decoder = dict(decoder or {}) # the decoder's settings, over the definition's

    @property
    def name(self):
        return f"{self.family}/{self.label}"

# family: one chart (at most six curves each). bits: information bits a word, where the code has no length of its own
CASES = [
    Case("convolutional", "K=7 1/2", "conv/k7_171_133/1_2", 1.0, bits=3072),
    Case("convolutional", "K=7 1/2 hard", "conv/k7_171_133/1_2", 3.0, bits=3072, hard=True),
    Case("convolutional", "K=7 3/4", "conv/k7_171_133/3_4", 2.0, bits=3072),
    Case("convolutional", "K=7 7/8", "conv/k7_171_133/7_8", 3.0, bits=3584),
    Case("convolutional", "K=9 1/2", "conv/k9_561_753/1_2", 1.0, bits=3072),
    Case("ldpc", "DVB-S2 64800 1/2", "block/ldpc/dvbs2_64800_1_2", 0.4, 0.2),
    Case("ldpc", "DVB-S2 16200 3/4", "block/ldpc/dvbs2_16200_3_4", 1.6, 0.25),
    Case("ldpc", "802.11n 1944 1/2", "block/ldpc/ieee80211n_1944_1_2", 0.75, 0.25),
    Case("ldpc", "802.11n 648 5/6", "block/ldpc/ieee80211n_648_5_6", 2.5, 0.5),
    Case("ldpc", "CCSDS AR4JA 1024 1/2", "block/ldpc/ccsds_ar4ja_1024_1_2", 0.75, 0.25),
    Case("ldpc", "NR BG2 1000/2000", "block/ldpc/nr_bg2", 0.5, 0.25, {"kp": 1000, "e": 2000}),
    Case("turbo", "LTE K=1024", "block/turbo/lte", 0.25, 0.25, {"K": 1024}),
    Case("turbo", "CCSDS 1/2", "block/turbo/ccsds_1_2", 0.75, 0.25),
    Case("turbo", "DVB-RCS2", "block/turbo/dvbrcs2", 0.75, 0.25),
    Case("turbo", "DVB-SH", "block/turbo/dvbsh", 0.0, 0.2),
    Case("tpc", "chase 4, 4 iterations", "block/product/tpc_64_57_sq", 2.25, 0.25),
    Case("tpc", "chase 5, 8 iterations", "block/product/tpc_64_57_sq", 2.25, 0.25, decoder={"chase": 5, "iters": 8}),
    Case("polar", "128,64 SCL", "block/polar/128_64", 1.0),
    Case("polar", "256,128 CRC-16", "block/polar/256_128_crc16", 1.0),
    Case("short", "Golay 24,12", "block/golay/24_12", 2.0),
    Case("short", "Hamming 7,4", "block/hamming/7_4", 2.0),
    Case("short", "Reed-Muller (2,4)", "block/rm/2_4", 1.0),
    Case("short", "BCH 32,21 POCSAG", "block/bch/pocsag", 2.0),
    Case("algebraic", "RS 204,188", "block/rs/204_188", 4.0, 0.25),
    Case("algebraic", "RS 255,223", "block/rs/ccsds_255_223", 4.0, 0.25),
    Case("algebraic", "BCH DVB-S2 short 1/2", "block/bch/dvbs2_short_1_2", 4.0, 0.25),
]

REFERENCE = {"tpc": ("AFF3CT chase 5, 8 it.", [(2.5, 1.20e-2), (2.75, 1.20e-3), (3.0, 1.19e-5)])}

def qfunc(x):
    return 0.5*math.erfc(x/math.sqrt(2))

def run_case(job):
    """One code's curve: {"name", "rate", "points": [[Eb/N0, BER, FER, bit errors, word errors, words]], "seconds"}"""
    case, opt = job
    t0 = time.time()
    try:
        code = rp.code.load(case.code, **case.params)
        enc, dec = code.encoder, code.decoder
        for key, value in case.decoder.items():
            if not hasattr(dec, key):
                raise ValueError(f"the decoder has no setting {key!r}")
            setattr(dec, key, value)
        k = case.bits or enc.num*getattr(enc, "unit", 1)
        soft = getattr(dec, "soft", False) and not case.hard
        words = max(1, int(math.ceil(20000/k))) # words a batch
        points, eb = [], case.start
        while eb <= case.start + case.span + 1e-9:
            rng = np.random.default_rng([opt["seed"], zlib.crc32(case.name.encode()), int(round(eb*1000))])
            bit_errors = word_errors = sent = 0
            while sent*k < opt["bits"] and word_errors < opt["frames"]:
                msg = rng.integers(0, 2, words*k).astype(bool)
                # a word a call: a code with a tail (convolutional) ends each
                coded = [np.asarray(enc.encode(m), bool) for m in msg.reshape(words, k)] if case.bits else None
                x = np.concatenate(coded) if coded else np.asarray(enc.encode(msg), bool)
                n = len(x)//words
                rate = k/n
                sigma = math.sqrt(1/(2*rate*10**(eb/10)))
                y = (1 - 2.0*x) + rng.normal(0, sigma, len(x))
                llr = (2*y/sigma**2).astype(np.float32)
                rx = llr if soft else llr < 0
                if coded:
                    out = np.concatenate([np.asarray(dec.decode(w), bool)[:k] for w in rx.reshape(words, n)])
                else:
                    out = np.asarray(dec.decode(rx), bool)
                if len(out) != len(msg):
                    raise ValueError(f"{len(out)} bits out of {len(msg)} sent")
                wrong = (out != msg).reshape(words, k)
                bit_errors += int(wrong.sum())
                word_errors += int(wrong.any(axis=1).sum())
                sent += words
                if time.time() - t0 > opt["seconds"]:
                    raise TimeoutError(f"over {opt['seconds']:.0f} s at {eb:g} dB")
            ber = bit_errors/(sent*k)
            points.append([round(eb, 3), ber, word_errors/sent, bit_errors, word_errors, sent])
            if ber < opt["floor"] and word_errors/sent <= FER_AT:
                break
            eb += case.step
        return {"name": case.name, "family": case.family, "label": case.label, "code": case.code, "rate": rate, "k": k,
                "soft": bool(soft), "points": points, "seconds": time.time() - t0}
    except Exception as e:
        return {"name": case.name, "family": case.family, "label": case.label, "error": f"{type(e).__name__}: {e}"}

def threshold(points, column, target, least):
    """Eb/N0 [dB] where the rate in `column` first falls to `target`, between the points either side (log of the rate);
    None: not reached, or already under it at the first point. least: a rate of 0 is taken as half an error in this many"""
    prev = None
    for p in points:
        eb, v = p[0], p[column]
        if v <= target:
            if prev is None:
                return None
            lo, hi = math.log10(prev[1]), math.log10(max(v, 0.5/least(p)))
            return prev[0] + (eb - prev[0])*(lo - math.log10(target))/(lo - hi) if lo > hi else eb
        prev = (eb, v)
    return None

def summarize(curve):
    pts = curve["points"]
    return {"ber": threshold(pts, 1, BER_AT, lambda p: p[5]*curve["k"]), "fer": threshold(pts, 2, FER_AT, lambda p: p[5])}

# ---- charts (colours: a validated categorical order, assigned to a family's cases in their order)

HUES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

def charts(curves, baseline, where):
    """One PNG a family: BER and FER against Eb/N0. Returns the files written"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("no charts: matplotlib is not installed (pip install -e \".[viz]\")")
        return []
    where.mkdir(parents=True, exist_ok=True)
    out = []
    order = {}
    for c in CASES:
        order.setdefault(c.family, []).append(c.name)
    for family, names in order.items():
        have = [n for n in names if n in curves]
        if not have:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), dpi=130, facecolor=SURFACE, sharex=True)
        for ax, column, what, target in ((axes[0], 1, "Bit error rate", BER_AT), (axes[1], 2, "Word error rate", FER_AT)):
            ax.set_facecolor(SURFACE)
            lo, hi = 99.0, -99.0
            for n in have:
                hue = HUES[names.index(n) % len(HUES)] # (a case keeps its colour when others are left out)
                pts = [p for p in curves[n]["points"] if p[column] > 0]
                if not pts:
                    continue
                x, y = [p[0] for p in pts], [p[column] for p in pts]
                lo, hi = min(lo, x[0]), max(hi, x[-1])
                base = baseline.get(n)
                if base:
                    b = [p for p in base["points"] if p[column] > 0]
                    ax.plot([p[0] for p in b], [p[column] for p in b], "--", color=hue, lw=1.2, alpha=0.7, zorder=2)
                ax.plot(x, y, "-", color=hue, lw=2, label=curves[n]["label"], zorder=3)
                for p in pts: # hollow: too few errors to read much into
                    few = (p[3] if column == 1 else p[4]) < 10
                    ax.plot(p[0], p[column], "o", ms=6, mfc=SURFACE if few else hue, mec=hue if few else SURFACE, mew=1.4, zorder=4)
            if column == 1 and lo < hi:
                x = np.linspace(lo, hi, 100)
                ax.plot(x, [qfunc(math.sqrt(2*10**(v/10))) for v in x], ":", color=INK2, lw=1.4, label="uncoded BPSK", zorder=1)
                if family in REFERENCE:
                    label, ref = REFERENCE[family]
                    ax.plot([r[0] for r in ref], [r[1] for r in ref], "x", color=INK, ms=7, mew=1.6, label=label, zorder=5)
            ax.axhline(target, color=INK2, lw=0.8, alpha=0.5, zorder=1)
            ax.set_yscale("log")
            ax.set_ylim(top=1.0 if column == 2 else 0.4)
            ax.set_title(what, color=INK, fontsize=11, loc="left")
            ax.set_xlabel("Eb/N0 [dB]", color=INK2)
            ax.grid(True, which="major", color=GRID, lw=0.8)
            ax.tick_params(colors=INK2, which="both", length=0)
            for s in ax.spines.values():
                s.set_visible(False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), frameon=False, labelcolor=INK, fontsize=9.5)
        note = "solid: this run" + ("; dashed: baseline" if any(n in baseline for n in have) else "") + "; hollow: under 10 errors"
        fig.suptitle(f"{family.upper() if family in ('ldpc', 'tpc') else family.capitalize()} codes, BPSK over AWGN", color=INK, fontsize=13, x=0.01, ha="left")
        fig.text(0.99, 0.965, note, color=INK2, fontsize=9, ha="right")
        fig.tight_layout(rect=(0, 0.1, 1, 0.95))
        file = where / f"{family}.png"
        fig.savefig(file, facecolor=SURFACE)
        plt.close(fig)
        out.append(file)
    return out

def _read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", nargs="+", help="families, or codes by any part of \"family/label\" or the definition's name")
    ap.add_argument("--list", action="store_true", help="the codes measured")
    ap.add_argument("--bits", type=float, default=2e6, help="information bits a point, at most (default 2e6)")
    ap.add_argument("--frames", type=int, default=60, help="failed words that end a point (default 60)")
    ap.add_argument("--floor", type=float, default=2e-5, help="Eb/N0 rises until the BER is under this (default 2e-5)")
    ap.add_argument("--quick", action="store_true", help="a tenth of the bits and failures")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2)*9//16), help="codes at once")
    ap.add_argument("--seconds", type=float, default=1800.0, help="give up on a code after this long")
    ap.add_argument("--db", type=float, default=0.1, help="a threshold this much higher [dB] is a regression (default 0.1)")
    _bench.add_args(ap)
    a = ap.parse_args(argv)
    families = {c.family for c in CASES}
    cases = [c for c in CASES if not a.only or any(c.family == o if o in families else o.lower() in f"{c.name} {c.code}".lower()
                                                  for o in a.only)]
    if a.list or not cases:
        for c in CASES:
            print(f"{c.name:34s} {c.code}" + (f"  {c.params}" if c.params else "") + ("  hard" if c.hard else ""))
        return 0 if a.list else 2
    scale = 0.1 if a.quick else 1.0
    opt = {"bits": a.bits*scale, "frames": max(5, int(a.frames*scale)), "floor": a.floor*(5 if a.quick else 1),
           "seed": a.seed, "seconds": a.seconds}
    jobs = [(c, opt) for c in cases]
    curves = {}
    print(f"{len(jobs)} codes, {min(a.jobs, len(jobs))} at once; Eb/N0 [dB] at BER {BER_AT:g} / FER {FER_AT:g}")
    with mp.get_context("spawn").Pool(min(a.jobs, len(jobs))) as pool:
        for r in pool.imap_unordered(run_case, jobs):
            if "error" in r:
                print(f"  {r['name']:34s} ERROR {r['error']}", flush=True)
                continue
            curves[r["name"]] = r
            t = summarize(r)
            fmt = lambda v: "   -  " if v is None else f"{v:6.2f}"
            print(f"  {r['name']:34s} {fmt(t['ber'])} {fmt(t['fer'])}   rate {r['rate']:.3f}  {len(r['points'])} points  {r['seconds']:.0f} s", flush=True)
    failed = len(cases) - len(curves)
    rec = _bench.Record("fec")
    for c in cases:
        t = summarize(curves[c.name]) if c.name in curves else {"ber": None, "fer": None}
        rec.add(f"{c.name} Eb/N0 at BER {BER_AT:g}", t["ber"], "dB", "lower", tol=a.db)
        rec.add(f"{c.name} Eb/N0 at FER {FER_AT:g}", t["fer"], "dB", "lower", tol=a.db)
    where = _bench.DIR / "fec"
    base_curves = _read(where / "baseline_curves.json")
    where.mkdir(parents=True, exist_ok=True)
    (where / "curves.json").write_text(json.dumps(curves, indent=1))
    if a.only: # the codes not run keep their baseline, and are not "gone" in a comparison
        kept = _read(Path(a.compare) if a.compare else where / "baseline.json").get("results", {})
        for name, r in kept.items():
            rec.results.setdefault(name, r)
    if a.update_baseline:
        base_curves = {**(base_curves if a.only else {}), **curves}
        (where / "baseline_curves.json").write_text(json.dumps(base_curves, indent=1))
    files = charts(curves, {} if a.update_baseline else base_curves, where / "charts")
    if files:
        print("charts: " + ", ".join(str(f.relative_to(_bench.ROOT)) for f in files))
    code = _bench.finish(a, rec)
    return code or (1 if failed else 0)

if __name__ == "__main__":
    sys.exit(main())
