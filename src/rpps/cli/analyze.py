"""survey, profile, solve, identify: unknown signals (rpps.cli)"""
import argparse
import json
import os
import re
import sys
from pathlib import Path
from rpps._sentinel import SENTINEL
from rpps._terminal import EventView, ProfileTable, outcome
from .common import (_configured, _json_line, _capture_args, _options, _source, _hz, _time, _count, _hold, _baud,
                     _bits_format_arg)
from .. import _strings
_s = _strings.of(__name__)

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
        if args.out:
            print(_s.survey_o_with_watch_is_not(), file=sys.stderr)
            return 1
        return _watch(rp, args, src, said)
    try:
        with configured:
            sv = rp.analysis.survey(src, samples=args.samples, more=args.more, baud=not args.no_baud, bin_hz=args.bin_hz, band=args.band,
                                    **({} if args.pfa is None else {"pfa": args.pfa}))
    except ValueError as e: # (too few samples: a short file, a device lost before it gave any)
        print(f"{args.file or args.device}: {getattr(src, 'lost', None) or e}", file=sys.stderr)
        return 1
    if args.out == "-": # (the file to stdout: the list to stderr)
        print(_signal_file(rp, args, src, sv).text(), end="")
        return 0
    if args.out:
        try:
            _signal_file(rp, args, src, sv).save()
        except ValueError as e:
            print(_s.survey_o(e=e), file=sys.stderr)
            return 1
    from pysdrlib import units
    print(_s.at_signals_hz_bins_floor_db(args_file_or=args.file or args.device, units_format_sv=units.format(sv.Fs, 'S/s'), units_format_sv_2=units.format(sv.cf, 'Hz'), len_sv=len(sv), sv_bin_hz=sv.bin_hz, sv_floor=sv.floor))
    for i, sig in enumerate(sv):
        print(f"  {i:>2}  {sig.describe()}")
        _json_line(args.json, {"file": args.file or args.device, "index": i, "mid": sig.mid, "freq": sv.cf + sig.mid,
                               "width": sig.width, "snr": sig.snr, "baud": sig.baud_est})
    if getattr(sv, "lines", None):
        print(_s.lines_not_signals(len_sv_lines=len(sv.lines)))
        for g in sv.lines:
            print(f"   -  {g.describe()}")
    if args.plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print(_s.plot_needs_matplotlib_pip_install_rpps(), file=sys.stderr)
            return 1
        sv.plot()
        plt.show()
    return 0

def _messages(t):
    """The messages of a trial's bursts: their types, fields and check (rpps.analysis.framing.messages)"""
    from rpps.analysis.framing import messages
    rows = t.payloads or t.bits
    if not rows:
        print(_s.messages_no_bits_were_demodulated())
        return
    print("\n".join("      " + line for line in str(messages.read(rows)).splitlines()))

def cmd_bursts(args):
    """Every burst of a capture or a radio, grouped into systems and tried: the width, channels, rate, modulation"""
    import rpps as rp
    try:
        configured = _configured(rp, args)
        src, said = _source(rp, args)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    from rpps.analysis import burst
    name = args.file or args.device
    kw = {} if args.nfft is None else {"nfft": args.nfft}
    with configured:
        if args.device is not None: # (a radio can't be read again for the trial: --seconds of it are kept in memory)
            if args.seconds is None:
                print(_s.bursts_device_needs_seconds_kept_in(), file=sys.stderr)
                return 1
            import numpy as np
            fs, cf = float(src.Fs), float(getattr(src, "cf", 0.0) or 0.0)
            blocks, want = [], int(args.seconds*fs)
            for b in src(1 << 20):
                blocks.append(np.asarray(getattr(b, "data", b)))
                if sum(len(q) for q in blocks) >= want:
                    break
            if hasattr(src, "close"):
                src.close()
            held = np.concatenate(blocks)[:want] if blocks else np.zeros(0, np.complex64)
            src, kw = held, {**kw, "Fs": fs, "cf": cf}
        try:
            inv = burst.find(src, seconds=args.seconds, **kw)
        except ValueError as e:
            print(f"{name}: {getattr(src, 'lost', None) or e}", file=sys.stderr)
            return 1
        print(f"{name}: {inv}")
        if args.list:
            for i, r in enumerate(inv.rows()):
                print(f"  {i:>5}  {r['t0']*1e3:12.3f} ms  {r['t1'] - r['t0']:.6f} s  {r['freq']/1e6:11.5f} MHz  "
                      f"{r['width']/1e3:8.1f} kHz  {r['snr']:5.1f} dB  {r['level']:6.1f} dBFS" +
                      ("" if not r["artifact"] else f"  artifact {r['artifact']}"))
                _json_line(args.json, {"file": name, "burst": i, **r})
        extra = {} if args.min_bursts is None else {"min_bursts": args.min_bursts}
        groups = inv.groups(**extra)
        if not groups:
            print(_s.no_group_of_bursts())
        for i, g in enumerate(groups):
            print(f"  {i:>2}  {g}")
            t = None
            if not args.no_trial:
                try:
                    t = burst.trial(g, src, **({} if args.max_bursts is None else {"max_bursts": args.max_bursts}))
                except (ValueError, OSError) as e:
                    print(_s.trial(e=e))
                else:
                    print(f"      {t}")
                    if args.messages:
                        _messages(t)
            _json_line(args.json, {"file": name, "group": i, **g.describe(), **({} if t is None else {"trial": t.describe()})})
    return 0

def _relative(path, folder):
    """path as text from folder, up out of it where needed (Path.relative_to does that from 3.12)"""
    return os.path.relpath(Path(path).resolve(), folder)


def _signal_file(rp, args, src, sv):
    """The SignalFile of a survey: -o's, with its ids and what was filled in kept when it is of the same source"""
    path = None if args.out == "-" else Path(args.out)
    here = Path.cwd() if path is None else path.parent.resolve()
    rel = lambda p: _relative(p, here) if path is not None else str(Path(p).resolve())
    source = {"file": None if args.file is None else rel(args.file), "device": args.device, "format": args.fmt,
              "Fs": float(sv.Fs), "cf": float(sv.cf), "gain": args.gain}
    config = [rel(d) for d in args.config or ()]
    if path is not None and path.exists():
        f = rp.analysis.SignalFile.load(path)
        same = ("file", "device", "Fs", "cf")
        if any(f.source[k] != source[k] for k in same):
            raise ValueError(_s.is_of_another_source_not_overwritten(path=path, join_f_k=', '.join((f'{k} {f.source[k]}' for k in same))))
        f.source, f.config = source, f.config + [c for c in config if c not in f.config]
    else:
        f = rp.analysis.SignalFile(source, config=config, path=None)
        f.path = path
    return f.update(sv)

def _watch(rp, args, src, said):
    """`survey --watch`: the signals a survey `Finder` holds over about half a second, as the source is read"""
    from rpps._terminal import SignalList
    from rpps.analysis.survey import Finder
    from rpps.analysis.monitor.monitor import survey_nfft
    nfft = survey_nfft(src.Fs)
    finder = Finder(src.Fs, nfft=nfft, frames=max(32, min(256, int(src.Fs/nfft/2))), hold=args.hold,
                                **({} if args.pfa is None else {"pfa": args.pfa}))
    view = SignalList(cf=float(getattr(src, "cf", 0.0) or 0.0))
    print(said)
    n, sv, regained = 0, None, None
    try:
        for block in src(65536):
            if block.meta.stream.gain_at != regained: # (the radio's gain moved: the floor with it)
                finder.refloor()
                regained = block.meta.stream.gain_at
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

def _signals(args):
    """Identify every signal (or the chosen ones) of a capture: each step that processes it, what it might be where not"""
    import rpps as rp
    paths = None
    try:
        if args.only and not args.config:
            raise ValueError(_s.only_takes_the_directories_config_names())
        for d in args.config or ():
            rp.add_config_path(d)
        if args.only:
            paths = args.config
        if args.effort:
            rp.set_effort(args.effort)
        src, said = _source(rp, args)
        if args.device is not None: # (the chains run slower than a radio does: held first)
            if args.out:
                raise ValueError(_s.out_resumes_from_a_file_not())
            src = rp.source.Memory.capture(src, int(args.capture*src.Fs))
            said += f", {args.capture:g} s captured" + (f", {src.dropped} samples dropped" if src.dropped else "")
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    what = args.file or args.device
    print(said)
    sv = rp.analysis.survey(src, samples=args.samples)
    idx = None if not args.signals else [int(x) for x in args.signals.split(",")]
    print(_s.signals(len_sv=len(sv)))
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
    shown, kept, run = [], None, None
    if args.out:
        kept = Path(args.out)
        kept.mkdir(parents=True, exist_ok=True)
        # (what makes a signal's profile: a rerun with the same of these skips those written)
        from pysdrlib.file import sigmf
        read = sigmf.paths(args.file)[0] if sigmf.is_sigmf(args.file) else Path(args.file) # (a recording: its data)
        stat = read.stat()
        run = [str(read.resolve()), stat.st_size, stat.st_mtime_ns, args.fs, args.fmt, args.cf, args.seconds,
               args.no_blind, args.config, args.only, args.budget, args.max_seconds, args.symbols, args.tags, args.effort,
               rp.__version__]
        idx = list(range(len(sv))) if idx is None else idx
        if args.freq is None:
            done = {i for i in idx if (f := kept/f"signal_{i}.json").exists() and json.loads(f.read_text())["run"] == run}
            if done:
                print(_s.signals_already_in_skipped(len_done=len(done), kept=kept))
            idx = [i for i in idx if i not in done]
            count = len(idx)
            if not idx:
                return 0

    if args.table:
        if args.freq is not None:
            from rpps.analysis.identify import nearest
            picked = [nearest(sv, args.freq)] if len(sv) else []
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
                    print(_s.identify_save(e=e), file=sys.stderr)
            if args.save and not p.profile_name and not (p.fec is not None and p.fec.found):
                from rpps.analysis.identify import save_product
                at = re.match(r"signal (\d+)", p.name)
                try:
                    wrote = save_product(p.steps, f"{args.save}_{at[1] if at else k}", args.dest, p.det)
                except (FileExistsError, ValueError, rp.errors.ConfigError) as e:
                    wrote = []
                    print(_s.identify_save(e=e), file=sys.stderr)
                for f in wrote:
                    say(f"wrote {f}")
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
        rp.analysis.identify.signals(src, signals=idx, freq=args.freq, survey=sv, seconds=args.seconds, blind=not args.no_blind,
                            jobs=jobs, progress=progress, paths=paths, budget=args.budget,
                            tags=None if not args.tags else args.tags.split(","), max_seconds=args.max_seconds,
                            symbols=args.symbols)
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

# What a signals file says itself, so not given beside it
IN_FILE = ("input", "fs", "cf", "fmt", "device", "gain", "freq", "table", "save", "dest", "mod", "baud", "blind", "format",
           "rs_lengths", "exhaustive", "max_taps", "no_block", "frame")

def _signal_file_identify(args):
    """`identify signals.json`: fill in each signal's "demod", the file rewritten after each (-: stdin to stdout)"""
    import rpps as rp
    piped = args.file == "-"
    given = [d for d in IN_FILE if getattr(args, d) != args.identify_parser.get_default(d)]
    if given:
        print(_s.identify_not_with_a_signals_file(join_d_replace=', '.join(('--' + d.replace('_', '-') for d in given))), file=sys.stderr)
        return 1
    try:
        f = (rp.analysis.SignalFile.from_dict(json.loads(sys.stdin.read())) if piped
             else rp.analysis.SignalFile.load(args.file))
        here = Path.cwd() if f.path is None else f.path.parent.resolve()
        f.config += [c for d in args.config or () if (c := _relative(d, here)) not in f.config]
        for d in args.config or ():
            rp.add_config_path(d)
        if args.only and not args.config:
            raise ValueError(_s.only_takes_the_directories_config_names())
        if args.effort:
            rp.set_effort(args.effort)
        ids = None if not args.signals else [int(x) for x in args.signals.split(",")]
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    kept = Path(args.out) if args.out else None
    if kept is not None:
        kept.mkdir(parents=True, exist_ok=True)
    say = (lambda line: print(line, file=sys.stderr, flush=True)) if piped else (lambda line: print(line, flush=True))
    view = None if args.quiet else EventView()

    def progress(ev):
        if view is not None:
            view.clear()
            view(ev)

    def report(i, p):
        if view is not None:
            view.clear()
        say(f"{i:>3}  {p.profile_name or ('solved, no profile' if p.solved else 'unknown')}"
            + ("" if p.unsolved is None else f"  ({p.unsolved.kind}: {p.unsolved.what})")[:90])
        if p.summary and not args.verbose:
            say(f"       {p.summary}")
        if args.verbose:
            say(p.text())
        if kept is not None:
            (kept/f"signal_{i}.txt").write_text(f"{p}\n")
        _json_line(args.json, {"id": i, "profile": p.to_dict()})

    count = sum(not s.get("skip") and (args.redo or s.get("demod") is None) and (ids is None or s["id"] in ids)
                for s in f.signals)
    try:
        done = f.identify(ids=ids, redo=args.redo, samples=args.samples, capture=args.capture, report=report,
                          progress=progress, jobs=args.jobs or max(1, min(count, (os.cpu_count() or 1)*9//16)),
                          seconds=args.seconds, max_seconds=args.max_seconds, symbols=args.symbols, budget=args.budget,
                          blind=not args.no_blind, paths=args.config if args.only else None,
                          tags=None if not args.tags else args.tags.split(","))
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    finally:
        if view is not None:
            view.clear()
    if piped:
        print(f.text(), end="")
    else:
        f.save() # (--config alone changes it too)
        say(f"{len(done)} identified, {sum(f.demod(s) is not None for s in f.signals)} of {len(f.signals)} signals can be "
            f"received: {f.path}")
        from .streams import _groups
        for line in _groups(f):
            say(line)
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

# The options only some kinds of input take: dest -> kinds (the others: every kind)
ONLY = {**{d: ("signals",) for d in ("fs", "cf", "device", "gain", "capture", "samples", "signals", "freq",
                                     "seconds", "jobs", "table", "verbose", "max_seconds", "symbols", "out",
                                     "budget", "timing", "no_blind")},
        **{d: ("symbols",) for d in ("blind", "baud")},
        **{d: ("bits",) for d in ("format", "rs_lengths", "exhaustive", "max_taps", "no_block", "frame")},
        "mod": ("symbols", "bits"), "save": ("signals", "bits"), "dest": ("signals", "bits")}

def kind(args):
    """What `rpps identify` was given: "signals" (a capture, or a radio), "symbols" or "bits". --as says it; else a
    radio, --fs or a SigMF recording is a capture, --format is bits, --fmt (without --fs) is symbols, a .npy is symbols
    if complex and bits if not, and anything else is a capture"""
    if args.input:
        return args.input
    name = str(args.file or "")
    if name == "-" or name.endswith(".json"):
        return "file"
    from pysdrlib.file.sigmf import is_sigmf
    if args.device is not None or args.fs is not None or is_sigmf(name):
        return "signals"
    if args.format is not None:
        return "bits"
    if args.fmt is not None:
        from rpps.source import formats
        return "signals" if "Fs" in formats.recorded(name) else "symbols"
    if name.endswith(".npy") and Path(name).is_file():
        import numpy as np
        return "symbols" if np.iscomplexobj(np.load(name, mmap_mode="r")) else "bits"
    return "signals"

def cmd_identify(args):
    """Identify a capture's signals, a symbol stream or a bit stream (`kind`)"""
    what = kind(args)
    if what == "file":
        return _signal_file_identify(args)
    if args.redo:
        print(_s.identify_redo_is_for_a_signals(), file=sys.stderr)
        return 1
    given = [d for d, kinds in ONLY.items() if what not in kinds and getattr(args, d) != args.defaults[d]]
    if given:
        print(_s.identify_not_for_as_says_what(join_d_replace=', '.join(('--' + d.replace('_', '-') for d in given)), what=what),
              file=sys.stderr)
        return 1
    if what == "signals":
        return _signals(args)
    if args.file is None:
        print(_s.identify_are_read_from_a_file(what=what), file=sys.stderr)
        return 1
    args.mod = args.mod or "qpsk"
    if what == "symbols" and not args.input: # (a capture without --fs would land here)
        print(_s.read_as_symbols_a_capture_needs(args_file=args.file), file=sys.stderr)
    return _watched(args, lambda: (_symbols if what == "symbols" else _bits)(args))

def _read_samples(rp, path, fmt):
    """Every sample of a file of symbols: a .npy, a SigMF recording, or raw in `fmt` (default: by its extension, else cf32)"""
    import numpy as np
    if path.endswith(".npy"):
        return np.load(path)
    from pysdrlib.file.sigmf import is_sigmf
    if is_sigmf(path):
        src = rp.source.SigMF(path)
    else:
        src = rp.source.File(rp.source.formats.of(path, fmt), path)
    with src:
        return np.array(src.read(src.max_samp))

def _symbols(args):
    """Which configured code symbols carry (rp.analysis.identify.symbols), with --blind what no definition covers"""
    import numpy as np
    import rpps as rp
    A = rp.analysis.identify
    try:
        x = _read_samples(rp, args.file, args.fmt)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    if not np.iscomplexobj(x):
        print(_s.symbols_are_complex_as_bits_for(args_file=args.file), file=sys.stderr)
        return 1
    d = A.symbols(x.ravel(), args.mod, blind=args.blind, baud=args.baud)
    if not d.found:
        print(f"{len(x.ravel())} symbols: no code found" + ("" if args.blind else " (--blind looks past the definitions)"))
    else:
        print(f"{len(x.ravel())} symbols: {d.kind} {d.name}" + (f", profile {d.profile_name}" if d.profile_name else "")
              + (", spectrum inverted" if d.inverted else ""))
        if said := d.summary():
            print(f"  {said}")
    layers = [(h.kind, h.name, h.z) for h in d.inner]
    if layers:
        print(_layers(layers))
    _json_line(args.json, {"file": args.file, "found": d.found, "kind": d.kind, "name": d.name, "profile": d.profile_name,
                           "summary": d.summary(), "inner": [{"kind": k, "name": n, "z": z} for k, n, z in layers]})
    return 0

def _layers(layers):
    """[(kind, name, z)], outermost first, as a table"""
    rows = [f"  {'layer':>5} {'kind':<20} {'name':<44} {'z':>7}"]
    rows += [f"  {i:>5} {kind:<20} {str(name):<44} {z:>7.1f}" for i, (kind, name, z) in enumerate(layers, 1)]
    return "\n".join(rows)

def _bits(args):
    """What a demodulated stream carries: blind codes, Reed-Solomon, scramblers and PRBS on bits (rpps.analysis.identify.bits,
    scrambler.additive_search); symbols (a complex .npy) are framed first (rpps.analysis.framing.frames)"""
    import numpy as np
    from pysdrlib.file.sigmf import is_sigmf
    import rpps as rp
    A = rp.analysis
    # (--fmt, or a SigMF recording: complex symbols, to be framed)
    if args.fmt is not None or is_sigmf(args.file):
        x = _read_samples(rp, args.file, args.fmt)
    else:
        x = _read_bits(args.file, args.format or "bits")
    framed = None
    fr = None
    if np.iscomplexobj(x):
        fr = A.framing.frames.find(x, args.mod)
        print(f"{len(x)} symbols: " + (str(fr) if fr else "no frame structure (no unique word repeats)"))
        if fr is None:
            c = rp.symbol.load_or_generate(args.mod)
            pts = np.asarray(c.points)/np.sqrt(np.mean(np.abs(c.points)**2))
            lab = np.asarray(c.mapping.arr)[np.argmin(np.abs(x[:, None]/np.sqrt(np.mean(np.abs(x)**2)) - pts[None]), axis=1)]
            bits = ((lab[:, None] >> np.arange(c.bits_per_symbol - 1, -1, -1)) & 1).ravel().astype(np.uint8)
        else:
            framed = A.identify.bits_framed(x, fr, args.mod)
            fb = framed.bits.reshape(len(framed.frames), -1)
            rep, same = A.framing.frames.repeats(fb, agree=0.95)
            print(f"  payload {fb.shape[1]} bits a frame, {len(fb)} frames" + (f"; frames repeat every {rep}" if rep else ""))
            if framed.turn:
                print(_s.payload_turned_degrees_onto_the_constellation(degrees_framed_turn=np.degrees(framed.turn)))
            for h, g in framed.aligned:
                print(_s.frame_aligned_block_code_z(h_name=h.name, h_z=h.z))
            bits = framed.bits
    else:
        bits = np.asarray(x, dtype=np.uint8).ravel()
    print(_s.bits_ones(len_bits=len(bits), bits_mean=bits.mean() * 100))
    found = framed.layers if framed is not None else A.identify.bits(
        bits, rs_lengths=None if not args.rs_lengths else [int(v) for v in args.rs_lengths.split(",")],
        max_taps=2 if args.max_taps is None else args.max_taps, exhaustive=args.exhaustive, block=not args.no_block, frame=args.frame)
    if not found:
        print(_s.nothing_found_no_code_rs_scrambler())
    if found:
        print(_layers([(h.kind, h.name, h.z) for h, _ in found]))
    for i, (h, g) in enumerate(found, 1):
        if g is not None:
            print(_s.layer_save_to_decode_with_it(i=i, g=g))
    _json_line(args.json, {"file": args.file, "bits": len(bits),
                           "layers": [{"kind": h.kind, "name": h.name, "z": h.z, "params": h.params} for h, _ in found]})
    if args.save:
        frames, mod = None, args.mod if np.iscomplexobj(x) else None
        if framed is not None: # (the layers are of the frames' payload bits, turned as they were found)
            frames = (framed.frames[:, :fr.uw_length].mean(axis=0), fr.period)
        try:
            files, why = A.identify.save(found, args.save, args.dest, mod, frames=frames)
        except (FileExistsError, rp.errors.ConfigError) as e:
            print(_s.identify_save(e=e), file=sys.stderr)
            return 1
        for f in files:
            print(_s.wrote(f=f))
        if why:
            print(_s.no_profile(why=why))
        else:
            root = files[-1].parents[2]
            rp.add_config_path(root)
            rp.profile.load(f"guess/{args.save.lower()}")
            print(_s.profile_guess_loads_rpps_config(args_save_lower=args.save.lower(), root=root))
    return 0

def add_survey(sub):
    p_sv = sub.add_parser("survey", help=_s.find_and_list_the_signals_in())
    _capture_args(p_sv, radio=True)
    p_sv.add_argument("--samples", type=_count, default=SENTINEL, help=_s.samples_to_read_default_settings_capture())
    p_sv.add_argument("--bin-hz", type=float, default=SENTINEL, help=_s.the_spectrum_s_bin_width_hz())
    p_sv.add_argument("--more", type=_count, default=0, help=_s.samples_read_at_most_up_to())
    p_sv.add_argument("--no-baud", action="store_true", help=_s.no_symbol_rate_estimates())
    p_sv.add_argument("--band", type=_hz, nargs=2, metavar=("LOW", "HIGH"), help=_s.look_only_from_low_to_high())
    p_sv.add_argument("--pfa", type=float, help=_s.the_detector_s_false_alarm_rate())
    p_sv.add_argument("--watch", action="store_true", help=_s.keep_reading_the_signals_redrawn_as())
    p_sv.add_argument("--seconds", type=_time, help=_s.watch_stop_after_this_much_of())
    p_sv.add_argument("--hold", type=_hold, default=2.0, help=_s.watch_seconds_a_signal_not_found())
    p_sv.add_argument("--plot", action="store_true", help=_s.show_the_survey_plot_needs_matplotlib())
    p_sv.add_argument("--json", help=_s.also_append_each_signal_as_a())
    p_sv.add_argument("-o", "--out", metavar="FILE", help=_s.write_a_signals_file_for_identify())
    _options(p_sv, search=True)
    p_sv.set_defaults(fn=cmd_survey)

def _word_bits(text):
    """A sync word argument's length in bits: 0x hex, 0s and 1s, or the length itself"""
    t = text.lower().replace("_", "")
    try:
        if t.startswith("0x"):
            int(t, 16)
            return 4*(len(t) - 2)
        if len(t) > 4 and not t.strip("01"):
            return len(t)
        return int(t)
    except ValueError:
        raise argparse.ArgumentTypeError(_s.a_length_in_bits_0x_hex(text=text)) from None

def cmd_syncword(args):
    from ..sync import solve_word
    try:
        print(solve_word(args.word, ber=args.ber, positions=args.places, false_alarm=args.false_alarm,
                                 polarity=args.polarity, burst=args.burst))
    except ValueError as e:
        print(_s.rpps_syncword(e=e), file=sys.stderr)
        return 2
    return 0

def add_syncword(sub):
    p = sub.add_parser("syncword", help=_s.how_many_bits_of_a_sync())
    p.add_argument("word", type=_word_bits, help=_s.the_word_0x1acffc1d_or_0s_and())
    p.add_argument("--ber", type=float, default=0.01, help=_s.the_bit_error_rate_the_word())
    p.add_argument("--places", type=_count, default=1, metavar="N", help=_s.places_a_search_tries_the_word())
    p.add_argument("--false-alarm", type=float, default=1e-3, metavar="P", help=_s.matches_noise_may_give_a_search())
    p.add_argument("--polarity", action="store_true", help=_s.the_inverted_word_matches_too())
    p.add_argument("--burst", type=float, default=1.0, metavar="L", help=_s.mean_length_of_a_run_of())
    p.set_defaults(fn=cmd_syncword)

def add_bursts(sub):
    p = sub.add_parser("bursts", help=_s.every_burst_of_a_capture_grouped())
    _capture_args(p, radio=True)
    p.add_argument("--seconds", type=_time, help=_s.read_this_much_of_the_source())
    p.add_argument("--nfft", type=_count, help=_s.frame_length_samples_default_about())
    p.add_argument("--list", action="store_true", help=_s.list_every_burst_too())
    p.add_argument("--min-bursts", type=_count, help=_s.bursts_a_group_has_at_least())
    p.add_argument("--max-bursts", type=_count, help=_s.bursts_of_a_group_each_trial())
    p.add_argument("--no-trial", action="store_true", help=_s.the_groups_only_no_modulation_tried())
    p.add_argument("--messages", action="store_true", help=_s.after_each_trial_its_bursts_as())
    p.add_argument("--json", help=_s.also_append_each_burst_list_and())
    _options(p)
    p.set_defaults(fn=cmd_bursts)

def add_identify(sub):
    p = sub.add_parser("identify", help=_s.how_to_receive_a_capture_s())
    p.add_argument("--as", dest="input", choices=("signals", "symbols", "bits"), help=_s.what_the_input_is_default_by())
    _capture_args(p, radio=True)
    for action in p._actions:
        if action.dest == "file":
            action.help = "a capture, symbols or bits: raw, .npy, or a SigMF recording (or --device)"
        if action.dest == "fmt":
            action.help = "sample format of a capture, symbols or a tcpiq:// or udpiq:// stream, see rp.source.formats.ls() (default: cf32)"
    p.set_defaults(cf=0.0)
    p.epilog = ("A .json (or -) is a signals file (`rpps survey -o`), filled in; --out keeps each signal's report. "
                "A radio, --fs or a SigMF recording is a capture (signals); --format is bits; --fmt without --fs is "
                "symbols; a .npy is symbols if complex, bits if not; anything else is a capture. Symbols: a .npy, SigMF "
                "(--as symbols) or raw in --fmt.")
    p.add_argument("--quiet", action="store_true", help=_s.no_progress_on_stderr())
    p.add_argument("--json", help=_s.also_append_what_was_found_as())
    p.add_argument("--save", metavar="NAME", help=_s.save_what_no_definition_covers_as())
    p.add_argument("--dest", help=_s.save_the_config_directory_or_a())
    _options(p, search=True)
    p.add_argument("--redo", action="store_true", help=_s.a_signals_file_also_the_signals())
    g = p.add_argument_group("signals (a capture)")
    g.add_argument("--capture", type=_time, default=1.0, help=_s.device_seconds_captured_then_identified_default())
    g.add_argument("--samples", type=_count, default=SENTINEL, help=_s.samples_the_survey_reads_default_settings())
    g.add_argument("--signals", help=_s.only_these_by_survey_index_a())
    g.add_argument("--freq", type=_hz, help=_s.instead_only_the_one_nearest_this())
    g.add_argument("--seconds", type=_time, help=_s.how_much_of_the_capture_each())
    g.add_argument("--max-seconds", type=_time, help=_s.a_signal_with_no_code_decided())
    g.add_argument("--symbols", type=_count, default=2**18, help=_s.while_it_has_fewer_symbols_than())
    g.add_argument("--jobs", type=int, default=0, help=_s.signals_at_once_each_a_process())
    g.add_argument("--table", action="store_true", help=_s.a_row_a_signal_redrawn_in())
    g.add_argument("-v", "--verbose", action="store_true", help=_s.each_step_s_notes_too())
    g.add_argument("--out", metavar="DIR", help=_s.write_each_signal_here_as_it())
    g.add_argument("--budget", type=_time, help=_s.seconds_of_work_a_signal_then())
    g.add_argument("--timing", action="store_true", help=_s.after_each_signal_what_took_it())
    g.add_argument("--no-blind", action="store_true", help=_s.skip_the_blind_tools_where_no())
    g = p.add_argument_group("symbols")
    g.add_argument("--mod", help=_s.their_constellation_default_qpsk())
    g.add_argument("--baud", type=_baud, help=_s.the_symbol_rate_when_known())
    g.add_argument("--blind", action="store_true", help=_s.also_look_for_what_no_definition())
    g = p.add_argument_group("bits (one a byte, packed, or a .npy)")
    _bits_format_arg(g, "bits")
    g.add_argument("--rs-lengths", help=_s.reed_solomon_codeword_lengths_to_try())
    g.add_argument("--exhaustive", action="store_true", help=_s.every_reed_solomon_length())
    g.add_argument("--max-taps", type=int, help=_s.feedthrough_scrambler_taps_searched_default())
    g.add_argument("--no-block", action="store_true", help=_s.no_binary_block_code_search())
    g.add_argument("--frame", type=_count, help=_s.bits_a_frame_for_an_additive())
    p.set_defaults(fn=cmd_identify, defaults={d: p.get_default(d) for d in ONLY}, identify_parser=p)
