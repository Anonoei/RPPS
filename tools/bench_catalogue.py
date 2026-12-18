"""Blind identification against a closed catalog: which of a user's own profiles a signal is, with the shipped definitions off

    python tools/bench_catalogue.py                                 # every signal, Es/N0 15, 10 and 8 dB
    python tools/bench_catalogue.py --esn0 15 6 --closed --jobs 4   # only verify the profiles (blind off), harder noise
    python tools/bench_catalogue.py --update-baseline               # keep it in .benchmarks/ (--check compares)

The catalog is a user's: four profiles in a directory of their own with `RPPS_CONFIG_SHIPPED=0`, and only the shipped
definitions they use copied in (their parents too), so a blind search tries those and nothing else:

  blk_rs        Reed-Solomon (255,223) behind the CCSDS attached sync marker: a block code with a sync word
  blk_dvbs2     LDPC and BCH behind DVB-S2's start-of-frame word: a second block code with a sync word (its roll-off a
                choice of the transmit pulse, its modulation the MODCOD: QPSK or 8PSK)
  cv_hdlc_x25   a K=7 rate 1/2 convolutional code with HDLC frames, FCS CRC-16/X-25
  cv_hdlc_ccitt the same code and frames, FCS CRC-16/CCITT-FALSE: told apart from the one above by the check alone

Each signal has at least `rp.analysis.settings.streams.MIN_SYMBOLS` (65536) symbols: the fewest a search decides on, and the
window AcquireFEC starts with; a signal shorter than that is not what this measures and is at one of two modulations (QPSK, BPSK; DVB-S2: QPSK, 8PSK) and one of three roll-offs (0.20, 0.35, 0.50),
24 in all, sent through the profile's own transmitter, given a carrier offset, a phase and a timing offset, placed in a capture
twice its rate with white noise over all of it at `--esn0` dB a symbol, and profiled by `rp.analysis.identify.signals` with no hint
(the survey's box nearest where it was placed). A case scores `named` when it names the profile that sent it, and records
the seconds the profile call took. The builds of the catalog and the signals use the shipped config of this checkout
(a source checkout: `config/` next to `src/`).

Results (`--save` etc., see tools/_bench.py): per Es/N0 the share named right, the median and the slowest seconds, and the
share per profile. `-v` lists each case and what it was named as.
"""
import argparse
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tests"))

MODS = ("qpsk", "bpsk", "8psk", "16qam")
ROLL = ("0p35", "0p20", "0p50")
FAMILIES = ("blk_rs", "blk_dvbs2", "cv_hdlc_x25", "cv_hdlc_ccitt")

# ---- the catalog (built in a process of its own: it uses the shipped config, the benchmark runs without it)

def build(dst, only=None):
    """Write the user's profiles (the four, or those of `only`) and the definitions they use below `dst`"""
    import rpps as rp
    from rpps import _config
    work = Path(dst + "_src")
    for d in (Path(dst), work):
        shutil.rmtree(d, ignore_errors=True)

    def write(ref, obj):
        f = work / f"{ref}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(obj, indent=1))

    mods = {"qpsk": {"constellation": "psk/qpsk", "order": 4}, "bpsk": {"constellation": "psk/bpsk", "order": 2},
            "8psk": {"constellation": "psk/8psk", "order": 8}, "16qam": {"constellation": "qam/16qam", "order": 4}}
    roll = {"0p35": {"pulse": "rrc/0p35"}, "0p20": {"pulse": "rrc/0p20"}, "0p50": {"pulse": "rrc/0p50"}}
    params = {"sps": {"default": 4}, "modulation": {"default": "qpsk", "from": "mod", "choices": mods},
              "rolloff": {"default": "0p35", "from": "rolloff", "choices": roll}}
    front = [{"wave": "shape", "pulse": {"param": "rolloff.pulse"}, "sps": {"param": "sps"}}, {"sync": "timing"},
             {"sync": "carrier", "order": {"param": "modulation.order"}, "constellation": {"param": "modulation.constellation"}},
             {"symbol": "constellation", "name": {"param": "modulation.constellation"}}]
    req = {"baud": None, "Fs": "baud*sps", "bw": "1.5*baud", "min_samples": "4*sps*4000", "comment": "any symbol rate"}

    want = lambda f: not only or f in only
    tm = json.loads((_config.PATH_CONFIG / "profile/ccsds/tm_rs.json").read_text())
    # (what follows the symbols, whatever it is called: the word search and the codes, kept as the shipped profile has them)
    mapped = max(i for i, s in enumerate(tm["steps"]) if s.get("symbol") == "constellation")
    tail = tm["steps"][mapped + 1:]
    if want("blk_rs"):
        write("profile/mine/blk_rs", {"comment": "RS(255,223) behind the ASM", "params": {**params, "depth": tm["params"]["depth"], "rs": tm["params"]["rs"]},
                                  "requires": {**req, "min_samples": "4*sps*(32 + 8*255*depth)"}, "steps": front + tail})
    (work / "profile/mine").mkdir(parents=True, exist_ok=True)
    if want("blk_dvbs2"):
        shutil.copy(_config.PATH_CONFIG / "profile/dvbs2/normal.json", work / "profile/mine/blk_dvbs2.json")
    for tag, crc in (("x25", "crc16_x25"), ("ccitt", "crc16_ccitt_false")):
        if not want(f"cv_hdlc_{tag}"):
            continue
        hdlc = json.loads((_config.PATH_CONFIG / "frame/hdlc.json").read_text())
        hdlc["fcs"] = crc
        write(f"frame/hdlc_{tag}", hdlc)
        write(f"profile/mine/cv_hdlc_{tag}", {"comment": f"K=7 1/2 convolutional code, HDLC with {crc}", "params": params,
              "loopback": {"bytes": 300, "frames": 40}, "requires": {**req, "min_samples": "sps*20000"},
              "steps": front + [{"sync": "puncture_phase", "conv": "k7_171_133/1_2"}, {"code": "fec", "name": "k7_171_133/1_2"},
                                {"link": "framing", "name": f"hdlc_{tag}"}]})

    # only what these use: select their directory (the shipped one still on) and copy what a blind search would try
    rp.add_config_path(work, "mine")
    rp.select_paths("mine")
    def real(f):
        f = Path(f)
        if not f.exists() and str(f) in _config.current._VARIANTS:  # (a variant a parent's rows hold: its parent file)
            f = _config.current._VARIANTS[str(f)][0]
        return f
    todo, files = [real(f) for f in sorted(_config._in_selected_paths())], set()
    while todo:  # (and what each extends, whether or not a blind search tries it)
        f = todo.pop()
        if f in files:
            continue
        files.add(f)
        if ext := _config.read_raw(f).get("extends"):
            todo.append(real(_config._parent(f, ext)))
    for f in sorted(files):
        for root in (work, _config.PATH_CONFIG):
            if f.is_relative_to(root):
                dest = Path(dst) / f.relative_to(root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, dest)
                break
    shutil.copy(_config.PATH_CONFIG / "tags.json", Path(dst) / "tags.json")
    shutil.rmtree(work, ignore_errors=True)
    return len(files)

# ---- the cases

def cases(only, mods=MODS):
    out = [("mine/blk_rs", dict(modulation=m, rolloff=r)) for m in mods for r in ROLL]
    out += [(f"mine/cv_hdlc_{k}", dict(modulation=m, rolloff=r)) for k in ("x25", "ccitt") for m in mods for r in ROLL]
    out += [("mine/blk_dvbs2", dict(pulse=f"rrc/{r}", modcod=mc)) for mc in (4, 12) for r in ROLL]
    return [c for c in out if not only or c[0].split("/")[1] in only]

def signal(name, params, seed):
    import numpy as np

    import rpps as rp
    from rpps.profile import _check
    if name == "mine/blk_dvbs2":
        p = rp.profile.load(name, pulse=params["pulse"])
        table = rp.profile.table("dvbs2/modcod")
        frames = [{"modcod": params["modcod"], "pilots": 1, "sis": 0, "isi": 0}]*4
        n = sum(table.row({**f, "short": 0})["kbch"] - 80 for f in frames)
        bits = np.random.default_rng(seed).integers(0, 2, n).astype(bool)
        o = p.tx()(rp.Data(bits, Fs=1e6, sps=1, flush=True), fields=frames)
        return np.asarray(o.data), o.Fs, o.meta.sps
    spec = rp.profile.load(name, **params).obj.get("loopback", {})
    frames = max(3, spec.get("frames", 3))
    while True:  # (more frames until there are the symbols a search starts with)
        parts = list(_check.send(name, params, {**spec, "frames": frames}, 1e6, []))
        x = np.concatenate([np.asarray(q.data).reshape(-1) for q in parts])
        if len(x)/parts[0].meta.sps >= getattr(rp.analysis.settings.streams, "MIN_SYMBOLS", 2**16) or frames >= 4096:
            return x, parts[0].Fs, parts[0].meta.sps
        frames *= 2

def one(args):
    """One signal through the survey and the profile: what it was named as, and the seconds"""
    (name, params), esn0, blind, seed, from_configs = args
    import rpps as rp
    if hasattr(rp.sync, "settings") and hasattr(rp.sync.settings.acquire_fec, "FROM_CONFIGS"):  # (an older checkout has no such switch)
        rp.sync.settings.acquire_fec.FROM_CONFIGS = from_configs
    import bench_ident as bi
    x, Fs, sps = signal(name, params, seed)
    z, Fc, off = bi.place(x, Fs, sps, esn0, 2, 0.125, seed)
    out = {"name": name, "params": params, "esn0": esn0, "got": None, "seconds": None, "named": False}
    sv = list(rp.analysis.survey(rp.source.Memory(z, Fs=Fc)))
    near = [s for s in sv if abs(s.mid - off) <= 0.5*Fs]
    if near:
        t = time.perf_counter()
        q = rp.analysis.identify.signals(rp.source.Memory(z, Fs=Fc), survey=sv, blind=blind,
                                signals=[min(near, key=lambda s: abs(s.mid - off))])[0]
        out["seconds"] = time.perf_counter() - t
        out["got"] = q.profile_name
        out["named"] = bool(q.profile_name) and q.profile_name.split("/")[-1] == name.split("/")[-1]
    return out

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--esn0", nargs="*", type=float, default=[15.0, 10.0, 8.0], help="Es/N0 [dB] a symbol")
    ap.add_argument("--only", nargs="*", choices=FAMILIES, help="these profiles only")
    ap.add_argument("--mods", nargs="*", choices=MODS, default=("qpsk", "bpsk"), help="the modulations of blk_rs and the HDLC profiles")
    ap.add_argument("--closed", action="store_true", help="verify the catalogue's profiles only (blind=False), the unknown not looked for")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--first-window", choices=("configs", "fixed"), default="configs",
                    help="the symbols the first window holds: what the usable profiles ask, 65536 or more (default; a half of 65536 when "
                         "all ask for less), or always 65536 (sync.settings.acquire_fec.FROM_CONFIGS)")
    import _bench
    ap.add_argument("--jobs", type=int, default=_bench.default_jobs(), help="cases at once")
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds a case")
    ap.add_argument("--build", metavar="DIR", help=argparse.SUPPRESS)
    ap.add_argument("-v", "--verbose", action="store_true", help="every case and what it was named as")
    _bench.add_args(ap)
    a = ap.parse_args(argv)
    if a.build:  # (the catalog, in a process of its own)
        print(build(a.build, a.only))
        return 0
    cfg = tempfile.mkdtemp(prefix="rpps_catalogue_")
    try:
        n = int(subprocess.run([sys.executable, __file__, "--build", cfg, *(["--only", *a.only] if a.only else [])], check=True, capture_output=True, text=True).stdout.split()[-1])
        os.environ.update(RPPS_CONFIG=cfg, RPPS_CONFIG_SHIPPED="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        import numpy as np

        import rpps as rp
        rp.add_config_path(cfg)  # (rpps may be imported already, by _bench's job count: the environment is read at import)
        rp.use_shipped(False)
        work = [(c, e, not a.closed, a.seed, a.first_window == "configs") for e in a.esn0 for c in cases(a.only, a.mods)]
        print(f"native={rp._accel.available()}  {n} definition files, shipped off, {len(work)} signals, "
              f"{'closed set (blind off)' if a.closed else 'blind'}, {a.jobs} at once\n")
        rows = []
        with mp.get_context("fork").Pool(a.jobs, maxtasksperchild=1) as pool:
            pending = [(w, pool.apply_async(one, (w,))) for w in work]
            for w, r in pending:
                try:
                    rows.append(r.get(a.timeout))
                except Exception as e:
                    if a.verbose:
                        import traceback
                        traceback.print_exception(e)
                    rows.append({"name": w[0][0], "params": w[0][1], "esn0": w[1], "got": f"{type(e).__name__}", "seconds": None, "named": False})
        rec = _bench.Record("catalogue")
        if a.verbose:
            for r in rows:
                took = "" if r["seconds"] is None else "%.1f s" % r["seconds"]
                print(f"  {r['name']:16s} {json.dumps(r['params']):52s} @ {r['esn0']:g} dB -> {str(r['got']):20s} "
                      f"{'ok' if r['named'] else 'NO'} {took}")
            print()
        mode = ("closed" if a.closed else "blind") + ("" if a.first_window == "configs" else " fixed-window")
        for e in a.esn0:
            rs = [r for r in rows if r["esn0"] == e]
            secs = sorted(r["seconds"] for r in rs if r["seconds"] is not None)
            ok = sum(r["named"] for r in rs)
            per = {f: [r["named"] for r in rs if r["name"].endswith(f)] for f in FAMILIES}
            print(f"Es/N0 {e:>4g} dB  named {ok:2d} / {len(rs)}  " + "  ".join(f"{f} {sum(v)}/{len(v)}" for f, v in per.items() if v) +
                  (f"   {np.median(secs):.1f} s median, {secs[-1]:.1f} s slowest" if secs else ""))
            rec.add(f"{mode} @ {e:g} dB named", ok/len(rs), "share", "higher", tol=0.05)
            for f, v in per.items():
                if v:
                    rec.add(f"{mode} @ {e:g} dB {f} named", sum(v)/len(v), "share", "higher", tol=0.2)
            if secs:
                rec.add(f"{mode} @ {e:g} dB median seconds", float(np.median(secs)), "s", "lower")
                rec.add(f"{mode} @ {e:g} dB slowest seconds", secs[-1], "s", "lower", tol=10.0)
        wrong = [r for r in rows if not r["named"]]
        if wrong:
            from collections import Counter
            print("\n  named wrong:", ", ".join(f"{k} x{v}" for k, v in Counter(f"{r['name'].split('/')[-1]} as {r['got']}" for r in wrong).most_common(8)))
        return _bench.finish(a, rec)
    finally:
        shutil.rmtree(cfg, ignore_errors=True)

if __name__ == "__main__":
    sys.exit(main())
