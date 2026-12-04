"""survey, profile, solve, identify: unknown signals (rpps.cli)"""
import json
import os
import re
import sys
from pathlib import Path
from rpps._terminal import EventView, ProfileTable, outcome
from .common import _configured, _json_line, _capture_args, _options, _source

def cmd_survey(args):
    """Survey a capture or a radio and print each signal found; --watch follows them as it reads"""
    import rpps as rp
    try:
        configured = _configured(rp, args)
        src, said = _source(rp, args)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    if args.watch:
        return _watch(rp, args, src, said)
    with configured:
        sv = rp.analysis.survey(src, samples=args.samples, more=args.more, baud=not args.no_baud,
                                **({} if args.pfa is None else {"pfa": args.pfa}))
    print(f"{args.file or args.device}: {sv.Fs/1e6:g} MS/s at {sv.cf/1e6:g} MHz, {len(sv)} signals, {sv.bin_hz:.0f} Hz bins, "
          f"floor {sv.floor:.1f} dB")
    for i, sig in enumerate(sv):
        print(f"  {i:>2}  {sig.describe()}")
        _json_line(args.json, {"file": args.file or args.device, "index": i, "mid": sig.mid, "freq": sv.cf + sig.mid,
                               "width": sig.width, "snr": sig.snr, "baud": sig.baud_est})
    if args.plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("--plot needs matplotlib (pip install rpps[viz])", file=sys.stderr)
            return 1
        sv.plot()
        plt.show()
    return 0

def _watch(rp, args, src, said, nfft=4096):
    """`survey --watch`: the signals a rpps.analysis.spectrum.boxes.Finder holds over about half a second, as the source is read"""
    from rpps._terminal import SignalList
    from rpps.analysis.spectrum.boxes import Finder
    finder = Finder(src.Fs, nfft=nfft, frames=max(32, min(256, int(src.Fs/nfft/2))), hold=args.hold,
                                **({} if args.pfa is None else {"pfa": args.pfa}))
    view = SignalList(cf=float(getattr(src, "cf", 0.0) or 0.0))
    print(said)
    n, sv = 0, None
    try:
        for block in src(65536):
            x = block.data
            n += len(x)
            sv = finder.step(x)
            if sv is not None:
                view(sv, n/src.Fs)
            if args.seconds is not None and n >= args.seconds*src.Fs:
                break
    except KeyboardInterrupt:
        pass
    if sv is not None:
        view(sv, n/src.Fs, last=True)
        for sig in sv:
            _json_line(args.json, {"file": args.file or args.device, "id": sig.id, "freq": view.cf + sig.mid,
                                   "width": sig.width, "snr": sig.snr, "stale": bool(sig.stale)})
    return 0

def _timing(times, ev, top=3):
    """The longest of what was tried on the signal a "done" event is of: [(what, seconds until the next)]"""
    seen = times.get((ev.signal, ev.freq), [])
    took = {}
    for (what, t), (_, after) in zip(seen, seen[1:] + [("", ev.elapsed)]):
        took[what] = took.get(what, 0.0) + after - t
    return sorted(took.items(), key=lambda kv: -kv[1])[:top]

def _summary(profiles):
    """A line a signal within 80 columns, profiles alike (rate, modulation, code, outcome) together"""
    rows = {}
    for p in profiles:
        det = p.det
        code, end = outcome(p)
        key = ("-" if det is None else f"{det.baud/1e3:.4g}", "-" if det is None else det.mod, code[:22], end[:22])
        rows.setdefault(key, []).append(p)
    out = [f"{'n':>3} {'MHz':>11} {'kBd':>8} {'mod':<7} {'code':<22} {'profile / stop':<22}"]
    for (baud, mod, code, end), ps in sorted(rows.items(), key=lambda kv: -len(kv[1])):
        s = ps[0].signal
        mhz = f"{s.freq/1e6:+.4f}" if s is not None else "-"
        out.append(f"{len(ps):>3} {mhz:>11} {baud:>8} {mod:<7} {code:<22} {end:<22}"[:79])
    out.append(_totals(profiles))
    return "\n".join(out)

def _totals(profiles):
    secs = sum(p.seconds for p in profiles)
    return (f"{len(profiles)} profiles, {sum(p.solved and p.carries_data for p in profiles)} solved, "
            f"{sum(bool(p.profile_name) for p in profiles)} named, {secs:.0f} s of work")

def cmd_profile(args):
    """Profile every signal (or the chosen ones) of a capture: each step that processes it, what it might be where not"""
    import rpps as rp
    paths = None
    try:
        if args.only and not args.config:
            raise ValueError("--only takes the directories --config names")
        for d in args.config or ():
            rp.add_config_path(d)
        if args.only:
            paths = args.config
        if args.effort:
            rp.set_effort(args.effort)
        src, said = _source(rp, args)
        if args.device is not None: # (the chains run slower than a radio does: held first)
            if args.out:
                raise ValueError("--out resumes from a file: not with --device")
            src = rp.source.Memory.capture(src, int(args.capture*src.Fs))
            said += f", {args.capture:g} s captured" + (f", {src.dropped} samples dropped" if src.dropped else "")
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    what = args.file or args.device
    print(said)
    sv = rp.analysis.survey(src, samples=args.samples)
    idx = None if not args.signals else [int(x) for x in args.signals.split(",")]
    print(f"{len(sv)} signals")
    if not args.table:
        for i, s in enumerate(sv):
            print(f"  {i:>2}  {s.describe()}")
    sys.stdout.flush()
    count = 1 if args.freq is not None else len(sv) if idx is None else len(idx)
    jobs = args.jobs or max(1, min(count, (os.cpu_count() or 1)*9//16))
    view = None if args.quiet or args.table else EventView()
    table, notes = None, [] # (--table: what would break it, said after)
    say = notes.append if args.table else lambda line: print(line, flush=True)
    out = open(args.json, "a") if args.json else None
    shown, kept = [], None
    if args.out:
        kept = Path(args.out)
        kept.mkdir(parents=True, exist_ok=True)
        # (what makes a signal's profile: a rerun with the same of these skips those written)
        stat = Path(args.file).stat()
        run = [str(Path(args.file).resolve()), stat.st_size, stat.st_mtime_ns, args.fs, args.fmt, args.cf, args.seconds,
               args.no_blind, args.config, args.only, args.budget, args.max_seconds, args.symbols, args.tags, args.effort,
               rp.__version__]
        idx = list(range(len(sv))) if idx is None else idx
        if args.freq is None:
            done = {i for i in idx if (f := kept/f"signal_{i}.json").exists() and json.loads(f.read_text())["run"] == run}
            if done:
                print(f"{len(done)} signals already in {kept}, skipped")
            idx = [i for i in idx if i not in done]
            count = len(idx)
            if not idx:
                return 0

    if args.table:
        if args.freq is not None:
            picked = [min(range(len(sv)), key=lambda i: abs(sv[i].mid - args.freq))] if len(sv) else []
        else:
            picked = range(len(sv)) if idx is None else idx
        table = ProfileTable(sv, picked, cf=float(getattr(src, "cf", 0.0) or 0.0))
        if args.quiet:
            table.out.tty = False

    def progress(ev):
        if table is not None:
            table(ev)
        if view is not None:
            view.clear()
        if ev.kind == "done": # Each profile as soon as it is final
            p, k = ev.profile, len(shown)
            shown.append(p)
            if view is not None:
                view(ev)
            if table is None:
                print(f"\n{p.text(short=not args.verbose)}", flush=True)
            if args.timing:
                who = "     " if table is None else f"{p.name.split(':')[0]}: "
                say(who + f"{p.seconds:.1f} s: " + ", ".join(f"{w} {t:.1f} s" for w, t in _timing(times, ev)))
            if kept is not None:
                at = re.match(r"signal (\d+)((?:\.\d+)?)", p.name)
                stem = f"signal_{at[1]}{at[2]}" if at else f"extra_{k}"
                (kept/f"{stem}.txt").write_text(f"{p}\n")
                (kept/f"{stem}.json").write_text(json.dumps({"run": run, "profile": p.to_dict()}, default=str) + "\n")
            if args.save and p.fec is not None and p.fec.found and not p.fec.profile_name:
                at = re.match(r"signal (\d+)", p.name) # (its survey index)
                try:
                    say(f"wrote {p.fec.save(f'{args.save}_{at[1] if at else k}', args.dest)}")
                except (FileExistsError, rp.errors.ConfigError) as e:
                    print(f"profile --save: {e}", file=sys.stderr)
            if out:
                out.write(json.dumps({"file": str(what), "mid": p.signal.mid, "profile": p.to_dict()}, default=str) + "\n")
                out.flush()
            if view is not None:
                view.draw()
        else:
            if ev.kind == "trying" and ev.freq is not None:
                times.setdefault((ev.signal, ev.freq), []).append((ev.what, ev.elapsed))
            if view is not None:
                view(ev)

    times = {}
    try:
        rp.analysis.profile(src, signals=idx, freq=args.freq, survey=sv, seconds=args.seconds, blind=not args.no_blind,
                            jobs=jobs, progress=progress, paths=paths, budget=args.budget,
                            tags=None if not args.tags else args.tags.split(","), max_seconds=args.max_seconds,
                            symbols=args.symbols, gpu=args.gpu)
        if shown:
            if table is not None:
                if table.out.tty: # (the last frame stays: nothing more that would scroll it away)
                    table.draw()
                    table.out.keep()
                    print("\n".join([*notes, _totals(shown)]))
                else:
                    print("\n".join([table.text(), *notes]))
                    print("\n" + _summary(shown))
            else:
                print("\n" + _summary(shown))
    finally:
        if view is not None:
            view.clear()
        if table is not None:
            table.out.keep() # (an interrupted run leaves its table)
        if out:
            out.close()
    return 0

def _read_bits(path, fmt):
    import numpy as np
    if fmt == "npy" or path.endswith(".npy"):
        return np.load(path)
    raw = np.fromfile(path, dtype=np.uint8)
    if fmt == "bytes":
        return np.unpackbits(raw)
    return (raw & 1).astype(np.uint8) # One bit a byte (0/1), as rpps rx --out writes unpacked

def _watched(args, work):
    """Run `work()` with --config, --only, --tags and --effort taken up, saying on stderr what is being tried"""
    import rpps as rp
    from rpps import events
    try:
        configured = _configured(rp, args)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    view = None if args.quiet else EventView()
    def progress(ev):
        view.clear()
        view(ev)
    try:
        with configured, events.watching(None if view is None else progress):
            return work()
    finally:
        if view is not None:
            view.clear()

def cmd_solve(args):
    """What a demodulated stream carries (`_solve`), saying what is being tried"""
    return _watched(args, lambda: _solve(args))

def cmd_identify(args):
    """Which configured code symbols carry (rp.analysis.identify.identify), with --blind what no definition covers"""
    return _watched(args, lambda: _identify(args))

def _identify(args):
    import numpy as np
    import rpps as rp
    x = np.load(args.file)
    if not np.iscomplexobj(x):
        print(f"{args.file}: identify takes complex symbols (a .npy); bits go to `rpps solve`", file=sys.stderr)
        return 1
    d = rp.analysis.identify.identify(x.ravel(), args.mod, blind=args.blind, baud=args.baud)
    if not d.found:
        print(f"{len(x.ravel())} symbols: no code found" + ("" if args.blind else " (--blind looks past the definitions)"))
    else:
        print(f"{len(x.ravel())} symbols: {d.kind} {d.name}" + (f", profile {d.profile_name}" if d.profile_name else "")
              + (f", spectrum inverted" if d.inverted else ""))
    layers = [(h.kind, h.name, h.z) for h in d.inner]
    if layers:
        print(_layers(layers))
    _json_line(args.json, {"file": args.file, "found": d.found, "kind": d.kind, "name": d.name, "profile": d.profile_name,
                           "inner": [{"kind": k, "name": n, "z": z} for k, n, z in layers]})
    return 0

def _layers(layers):
    """[(kind, name, z)], outermost first, as a table"""
    rows = [f"  {'layer':>5} {'kind':<20} {'name':<44} {'z':>7}"]
    rows += [f"  {i:>5} {kind:<20} {str(name):<44} {z:>7.1f}" for i, (kind, name, z) in enumerate(layers, 1)]
    return "\n".join(rows)

def _solve(args):
    """What a demodulated stream carries: blind codes, Reed-Solomon, scramblers and PRBS on bits (rpps.analysis.identify.solve,
    scrambler.additive_search); symbols (a complex .npy) are framed first (rpps.analysis.framing.frames)"""
    import numpy as np
    import rpps as rp
    A = rp.analysis
    x = _read_bits(args.file, args.format)
    framed = None
    if np.iscomplexobj(x):
        fr = A.framing.frames.find(x, args.mod)
        print(f"{len(x)} symbols: " + (str(fr) if fr else "no frame structure (no unique word repeats)"))
        if fr is None:
            c = rp.symbol.load_or_generate(args.mod)
            pts = np.asarray(c.points)/np.sqrt(np.mean(np.abs(c.points)**2))
            lab = np.asarray(c.mapping.arr)[np.argmin(np.abs(x[:, None]/np.sqrt(np.mean(np.abs(x)**2)) - pts[None]), axis=1)]
            bits = ((lab[:, None] >> np.arange(c.bits_per_symbol - 1, -1, -1)) & 1).ravel().astype(np.uint8)
        else:
            framed = A.identify.solve_framed(x, fr, args.mod)
            fb = framed.bits.reshape(len(framed.frames), -1)
            rep, same = A.framing.frames.repeats(fb, agree=0.95)
            print(f"  payload {fb.shape[1]} bits a frame, {len(fb)} frames" + (f"; frames repeat every {rep}" if rep else ""))
            if framed.turn:
                print(f"  payload turned {np.degrees(framed.turn):.0f} degrees onto the constellation")
            for h, g in framed.aligned:
                print(f"  frame-aligned block code: {h.name}  (z {h.z:.1f})")
            bits = framed.bits
    else:
        bits = np.asarray(x, dtype=np.uint8).ravel()
    print(f"{len(bits)} bits, {bits.mean()*100:.1f}% ones")
    found = framed.layers if framed is not None else A.identify.solve(
        bits, rs_lengths=None if not args.rs_lengths else [int(v) for v in args.rs_lengths.split(",")],
        max_taps=args.max_taps, exhaustive=args.exhaustive, block=not args.no_block, frame=args.frame)
    if not found:
        print("  nothing found: no code, RS, scrambler or PRBS (white under every test: encrypted, compressed, or too short)")
    if found:
        print(_layers([(h.kind, h.name, h.z) for h, _ in found]))
    for i, (h, g) in enumerate(found, 1):
        if g is not None:
            print(f"  layer {i}, save to decode with it: {g!r}")
    _json_line(args.json, {"file": args.file, "bits": len(bits),
                           "layers": [{"kind": h.kind, "name": h.name, "z": h.z, "params": h.params} for h, _ in found]})
    if args.save:
        frames, mod = None, args.mod if np.iscomplexobj(x) else None
        if framed is not None: # (the layers are of the frames' payload bits, turned as they were found)
            frames = (framed.frames[:, :fr.uw_length].mean(axis=0), fr.period)
        try:
            files, why = A.identify.save(found, args.save, args.dest, mod, frames=frames)
        except (FileExistsError, rp.errors.ConfigError) as e:
            print(f"solve --save: {e}", file=sys.stderr)
            return 1
        for f in files:
            print(f"wrote {f}")
        if why:
            print(f"no profile: {why}")
        else:
            root = files[-1].parents[2]
            rp.add_config_path(root)
            rp.profile.load(f"guess/{args.save.lower()}")
            print(f"profile guess/{args.save.lower()} loads (RPPS_CONFIG={root})")
    return 0

def add_survey(sub):
    p_sv = sub.add_parser("survey", help="find and list the signals in a capture, or watch them")
    _capture_args(p_sv, radio=True)
    p_sv.add_argument("--samples", type=int, default=2**17, help="samples to read (default: 131072)")
    p_sv.add_argument("--more", type=int, default=2**20, help="samples read where a narrow signal needs them (default: 1048576)")
    p_sv.add_argument("--no-baud", action="store_true", help="no symbol rate estimates")
    p_sv.add_argument("--pfa", type=float, help="the detector's false-alarm rate (default: 1e-3)")
    p_sv.add_argument("--watch", action="store_true", help="keep reading, the signals redrawn as they are (Ctrl-C stops)")
    p_sv.add_argument("--seconds", type=float, help="--watch: stop after this much of the source")
    p_sv.add_argument("--hold", type=float, default=2.0, help="--watch: seconds a signal not found again stays, -1: for good")
    p_sv.add_argument("--plot", action="store_true", help="show the survey plot (needs matplotlib)")
    p_sv.add_argument("--json", help="also append each signal as a JSON line here")
    _options(p_sv, search=True)
    p_sv.set_defaults(fn=cmd_survey)

def add_profile(sub):
    p_pr = sub.add_parser("profile", help="every step that processes each signal of a capture, and what is unknown")
    _capture_args(p_pr, radio=True)
    p_pr.add_argument("--capture", type=float, default=1.0, help="--device: seconds captured, then profiled (default: 1)")
    p_pr.add_argument("--samples", type=int, default=2**17, help="samples the survey reads (default: 131072)")
    p_pr.add_argument("--signals", help="only these, by survey index: 0,3")
    p_pr.add_argument("--freq", type=float, help="instead, only the one nearest this frequency (Hz from the centre)")
    p_pr.add_argument("--seconds", type=float, help="how much of the capture each chain runs over (default: 7372800 samples)")
    p_pr.add_argument("--jobs", type=int, default=0, help="signals at once, each a process (default: one a signal, up to "
                      "about 60%% of the cores)")
    p_pr.add_argument("--quiet", action="store_true", help="no progress on stderr")
    p_pr.add_argument("--table", action="store_true", help="a row a signal, redrawn in place, instead of each profile's "
                      "steps (--out and --json keep those)")
    p_pr.add_argument("-v", "--verbose", action="store_true", help="each step's notes too")
    _options(p_pr, search=True)
    p_pr.add_argument("--max-seconds", type=float, help="a signal with no code decided yet reads on up to here "
                      "(default: 8 x --seconds)")
    p_pr.add_argument("--symbols", type=int, default=2**18, help="... while it has fewer symbols than this (default: 262144)")
    p_pr.add_argument("--gpu", action="store_true", help="the channel bank on a GPU")
    p_pr.add_argument("--out", metavar="DIR", help="write each profile here as it finishes; a rerun skips those done")
    p_pr.add_argument("--budget", type=float, help="seconds of work a signal, then it is left unfinished")
    p_pr.add_argument("--timing", action="store_true", help="after each profile, what took it longest")
    p_pr.add_argument("--no-blind", action="store_true", help="skip the blind tools where no definition fits (faster)")
    p_pr.add_argument("--json", help="also append each profile as a JSON line here")
    p_pr.add_argument("--save", metavar="NAME", help="save the profile of each signal decoded with no shipped profile as "
                      "guess/NAME_<index>")
    p_pr.add_argument("--dest", help="--save: the config directory, or a config path's name (default: the first of $RPPS_CONFIG)")
    p_pr.set_defaults(fn=cmd_profile)

def add_solve(sub):
    p_so = sub.add_parser("solve", help="what a demodulated bit or symbol stream carries: codes, RS, scramblers, frames")
    p_so.add_argument("file", help="bits (one a byte, or packed with --format bytes), or a .npy of bits or complex symbols")
    p_so.add_argument("--format", choices=["bits", "bytes", "npy"], default="bits", help="how the file holds the bits")
    p_so.add_argument("--mod", default="qpsk", help="constellation of a symbol file (default: qpsk)")
    p_so.add_argument("--save", metavar="NAME", help="save what was found as definitions guess/NAME and, where every layer "
                      "runs as found, a profile guess/NAME")
    p_so.add_argument("--dest", help="--save: the config directory, or a config path's name (default: the first of $RPPS_CONFIG)")
    p_so.add_argument("--rs-lengths", help="Reed-Solomon codeword lengths to try: 204,255 (default: the common ones)")
    p_so.add_argument("--exhaustive", action="store_true", help="every Reed-Solomon length")
    p_so.add_argument("--max-taps", type=int, default=2, help="feedthrough scrambler taps searched (default: 2)")
    p_so.add_argument("--no-block", action="store_true", help="no binary block code search")
    p_so.add_argument("--frame", type=int, help="bits a frame, for an additive scrambler that restarts with each")
    p_so.add_argument("--quiet", action="store_true", help="no progress on stderr")
    p_so.add_argument("--json", help="also append what was found as a JSON line here")
    _options(p_so, search=True)
    p_so.set_defaults(fn=cmd_solve)

def add_identify(sub):
    p_id = sub.add_parser("identify", help="which code timed, carrier-corrected symbols carry")
    p_id.add_argument("file", help="a .npy of complex symbols")
    p_id.add_argument("--mod", default="qpsk", help="their constellation (default: qpsk)")
    p_id.add_argument("--baud", type=float, help="the symbol rate, when known")
    p_id.add_argument("--blind", action="store_true", help="also look for what no definition covers (tens of seconds)")
    p_id.add_argument("--quiet", action="store_true", help="no progress on stderr")
    p_id.add_argument("--json", help="also append what was found as a JSON line here")
    _options(p_id, search=True)
    p_id.set_defaults(fn=cmd_identify)
