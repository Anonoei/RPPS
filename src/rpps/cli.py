"""
RPPS command line interface

    python -m rpps ls [category ...] [--tag dvb-s2] [--tags] [--all]
    python -m rpps steps
    python -m rpps survey <file> --fs <Hz> [--fmt <format>] [--cf <Hz>] [--plot]
    python -m rpps profile <file> --fs <Hz> [--fmt <format>] [--signals 0,3] [--no-blind] [--json out.jsonl]
    python -m rpps solve <bits or symbols file> [--format bits|bytes|npy] [--mod qpsk]
    python -m rpps wireshark [--install [dir]]
    python -m rpps fmt [--check] [dir]
    python -m rpps gen-ldpc <dvb_s2_tables.hh> [table ids ...] [--out dir]
"""
import argparse
import json
import os
import re
import shutil
import sys
import textwrap
import time
from pathlib import Path


# name -> (title, function of the rpps module giving {group: [names]}). Static, so --help needs no import of rpps
CATEGORIES = {
    "constellation": ('Constellations  (rp.symbol.load("<group>/<name>"[, "<mapping>"]); shapes: rp.symbol.generate("16QAM"))', lambda rp: rp.symbol.ls()),
    "pulse": ('Pulses  (rp.signal.filters.load("pulse/<family>/<name>"))', lambda rp: rp._config.ls("pulse")),
    "filter": ('Filters  (rp.signal.filters.load("<kind>/<family>/<name>"))', lambda rp: rp._config.ls("filter")),
    "cpm": ('Continuous-phase modulations and precoders  (rp.wave.cpm.load("<group>/<name>"))', lambda rp: rp._config.ls("cpm")),
    "sequence": ('Sequences  (rp.sequence.load("<name>"))', lambda rp: rp.sequence.ls()),
    "scramble": ('Scramblers  (rp.code.scram.load("<name>"))', lambda rp: rp.code.scram.ls()),
    "fec": ('FEC  (rp.code.load("<kind>/<family>/<name>"))', lambda rp: rp._config.ls("fec")),
    "multilevel": ('Multilevel coded modulations  (rp.symbol.load_multilevel("<group>/<name>", ...))', lambda rp: rp._config.ls("multilevel")),
    "interleave": ('Interleavers  (rp.code.load("interleave/<type>/<name>"))', lambda rp: rp._config.ls("interleave")),
    "crc": ('CRCs  (rp.link.load("crc/<name>"))', lambda rp: rp._config.ls("crc")),
    "frame": ('Frames  (rp.link.load("frame/<name>"))', lambda rp: rp._config.ls("frame")),
    "compression": ('Packet compression  (rp.link.load("compression/<name>"), {"link": "compression"})', lambda rp: rp._config.ls("compression")),
    "ofdm": ('OFDM resource maps  (rp.symbol.load_map("<group>/<name>"))', lambda rp: rp._config.ls("ofdm")),
    "layout": ('Known-symbol layouts  (rp.symbol.load_layout("<group>/<name>"))', lambda rp: rp._config.ls("layout")),
    "spacetime": ('Space-time block codes  (rp.symbol.load_spacetime("<name>"))', lambda rp: rp._config.ls("spacetime")),
    "layers": ('Layer maps  (rp.symbol.load_layers("<name>"))', lambda rp: rp._config.ls("layers")),
    "header": ('Headers  (rp.symbol.load_header("<name>"), rp.link.load("header/<name>"))', lambda rp: rp._config.ls("header")),
    "alphabet": ('Alphabets  (rp.link.alphabet("<name>"): character codes, {"link": "text"})', lambda rp: rp._config.ls("alphabet")),
    "table": ('Tables  (rp.profile.table("<family>/<name>"))', lambda rp: rp._config.ls("table")),
    "profile": ('Profiles  (rp.profile.load("<family>/<mode>"))', lambda rp: rp.profile.ls()),
    "plan": ('Burst time plans  (rp.plan.load("<family>/<name>"); builders, "base": "builder": rp.plan.builder("<family>/<name>"))', lambda rp: rp.plan.ls()),
    "linktype": ("Link types  (rp.link.linktype(<name>): packets for Wireshark and interfaces, a profile's \"capture\")",
                 lambda rp: rp._config.ls("linktype")),
    "system": ('Systems  (rp.analysis.catalogue.systems(): what catalogue.match scores against)', lambda rp: rp._config.ls("system")),
    "windows": ("Built-in Windows  (rp.signal.filters.Window.get(<name>))", lambda rp: {"windows": rp.signal.filters.Window.s()}),
}


def _show(title, groups, width):
    """Print a title, then one wrapped, aligned line per group"""
    print(f"\n{title}")
    if not groups:
        print("  (none)")
        return
    pad = max(len(k) for k in groups)
    for k, names in groups.items():
        lead = f"  {k:<{pad}}  "
        print(textwrap.fill(", ".join(names), width - len(lead), initial_indent=lead, subsequent_indent=" " * len(lead)))


def cmd_ls(args):
    import rpps as rp
    width = min(shutil.get_terminal_size((100, 20)).columns, 120)
    if not rp._config._SHIPPED:
        print(f"Only the user's definitions ($RPPS_CONFIG_SHIPPED=0): {', '.join(str(r) for r in rp._config.roots()) or 'none'}")
    if len(rp.config_paths()) > rp._config._SHIPPED: # (the user's own: their names)
        print("Config paths: " + ", ".join(f"{n} ({r})" for n, r in rp.config_paths()))
    if rp.selected_paths():
        print(f"The blind tools try only the paths {', '.join(rp.selected_paths())} and what their definitions use "
              "($RPPS_CONFIG_BLIND)")
    if args.path:
        try:
            found = rp._config.in_path(args.path, all=args.all)
        except rp.errors.ConfigError as e:
            print(e, file=sys.stderr)
            return 1
        _show(f"In {args.path}", found, width)
        return 0
    if rp._config.selected_tags():
        print(f"The blind tools try only tags {', '.join(rp._config.selected_tags())} and untagged definitions ($RPPS_CONFIG_TAGS)")
    if args.tags:
        used = rp.tagged()
        _show("Tags  (python -m rpps ls --tag <tag>)", {t: [f"{v.get('comment', '')} ({sum(len(r) for r in used.get(t, {}).values())})"]
                                                      for t, v in rp.tags().items()}, width)
        return 0
    if args.tag:
        _show(f"Tagged {args.tag}  (rp.tagged({args.tag!r}))", rp.tagged(args.tag, all=args.all), width)
        return 0
    if args.all or args.blind:
        for name in args.category or [c for c in CATEGORIES if c in rp._config.domains()]:
            _show(name, rp._config.ls(name, all=args.all, blind=args.blind), width)
        return 0
    for name in args.category or CATEGORIES:
        title, fn = CATEGORIES[name]
        _show(title, fn(rp), width)
    return 0


def cmd_steps(args):
    """The step kinds a profile's "steps" can name, by category, and the methods of the sync kinds that have them; with a
    category (a kind, a method), what each takes"""
    from rpps.profile import steps
    width = min(shutil.get_terminal_size((100, 20)).columns, 120)
    if args.category:
        from rpps.errors import ConfigError
        try:
            print(steps.describe(args.category, args.kind, args.method, width), end="")
        except ConfigError as e:
            print(e, file=sys.stderr)
            return 1
        return 0
    print("A profile step is {\"<category>\": \"<kind>\", ...}, in receive order (python -m rpps show profile/<family>/<mode> for examples):")
    _show("Step kinds", steps.kinds(), width)
    _show("Sync methods  (\"method\" on the step, or \"defaults\": {\"timing\": {\"method\": ...}})",
          {k: steps.methods(k) for k in sorted(steps.METHODS)}, width)
    return 0


def cmd_keys(args):
    """The keys a resource's definitions take, by type (rpps._config.declare_definition)"""
    import rpps as rp
    from rpps import _definitions_doc as D
    if args.resource is None:
        print("Resources (rpps keys <resource> [<type>]):  " + ", ".join(D._title(*k) for k in D.kinds()))
        return 0
    try:
        print(D.text(args.resource, args.type, min(shutil.get_terminal_size((100, 20)).columns, 120)), end="")
    except rp.errors.ConfigError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


def cmd_schema(args):
    """A JSON Schema of profile definitions (the step kinds and the keys they declare: rpps.profile.schema), or of a
    resource's ("fec/block": its declared keys). --all DIR writes every one"""
    import rpps as rp
    from rpps import _definitions_doc as D
    if args.all:
        out = Path(args.all)
        out.mkdir(parents=True, exist_ok=True)
        for domain, base in D.kinds():
            name = D._title(domain, base)
            (out / f"{name.replace('/', '-')}.schema.json").write_text(json.dumps(D.schema(name), indent=1) + "\n")
        (out / "profile.schema.json").write_text(json.dumps(rp.profile.schema(), indent=1) + "\n")
        print(out)
        return 0
    try:
        schema = rp.profile.schema() if args.resource in (None, "profile") else D.schema(args.resource)
    except rp.errors.ConfigError as e:
        print(e, file=sys.stderr)
        return 1
    text = json.dumps(schema, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n")
        print(args.out)
    else:
        print(text)
    return 0


def cmd_show(args):
    """Print a definition: its file and its JSON (any resource, by path: fec/block/rs/204_188)"""
    from rpps import _config
    domain, _, rest = args.ref.strip("/").partition("/")
    if domain not in _config.domains() or not rest:
        print(f"{args.ref}: give <resource>/<name>, resource one of {_config.domains()}", file=sys.stderr)
        return 1
    file = _config.find(domain, rest)
    if file is None:
        print(f"{args.ref}: not found{_config.hint(domain, rest, _config.ls(domain))}", file=sys.stderr)
        return 1
    v = _config._variant(file)
    where = f"a variant in {v[0]}" if v is not None else str(file)
    extended = "  (extends applied)" if "extends" in _config.read_raw(file) else ""
    obj = _config.expand(file)
    base = obj.get("base")
    if args.param:
        try:
            obj = _config.resolve_file(file, _params(args.param), args.ref)
        except _config.ConfigError as e:
            print(e, file=sys.stderr)
            return 1
    obj.pop("define", None) # (its values are put where they are used)
    obj.pop("base", None) # (the folder says it: what is printed can be saved as a file)
    print(f"# {where}{extended}  (loader: {base})")
    print(_config.format_json(obj))
    return 0


def _check_folder(rp, root):
    """Every definition of a config directory at once: what is wrong, and the profiles a blind search never names"""
    rp.add_config_path(root)
    files = [f for f in sorted(root.rglob("*.json")) if len(f.relative_to(root).parts) > 1]
    bad = 0
    for f in files:
        rel = f.relative_to(root).with_suffix("")
        ref = "/".join(rel.parts[1:]) if rel.parts[0] == "profile" else rel.as_posix()
        try:
            r = rp.profile.check(ref)
        except (FileNotFoundError, rp.errors.ConfigError) as e:
            bad += 1
            print(f"{rel.as_posix()}: error: {e}")
            continue
        bad += not r.ok
        for kind, items in (("error", r.errors), ("warning", r.warnings)):
            for x in items:
                print(f"{rel.as_posix()}: {kind}: {x}")
        if r.unreachable:
            print(f"{rel.as_posix()}: note: a blind search never names it: {r.unreachable}")
    print(f"{len(files)} definitions, {bad} with errors")
    return 1 if bad else 0


def cmd_check(args):
    """Whether a definition is right: every variant's errors and unused keys, the steps, and with --loopback what a
    transmission of random bytes gives back (rpps.profile.check)"""
    import rpps as rp
    if Path(args.ref).is_dir():
        return _check_folder(rp, Path(args.ref))
    try:
        r = rp.profile.check(args.ref, loopback=args.loopback, data_bytes=args.bytes, **_params(args.param))
    except (FileNotFoundError, rp.errors.ConfigError) as e:
        print(e, file=sys.stderr)
        return 1
    print(r.text())
    return 0 if r.ok else 1


def cmd_graph(args):
    """A definition's flow chart (rp.profile.chart): a tree, or --mermaid, --html FILE, --json"""
    import rpps as rp
    try:
        c = rp.profile.chart(args.ref, **_params(args.param))
    except (FileNotFoundError, rp.errors.ConfigError) as e:
        print(e, file=sys.stderr)
        return 1
    if args.html:
        Path(args.html).write_text(c.html())
        print(args.html)
    elif args.mermaid:
        print(c.mermaid(), end="")
    elif args.json:
        print(c.json())
    else:
        print(c.text(min(shutil.get_terminal_size((110, 20)).columns, 130)), end="")
    return 0


def cmd_rx(args):
    """Receive a capture (or a radio, --device) with a profile: the data bits out, as bytes (most significant bit first)
    to --out; --messages: every frame decoded, one JSON line each (rp.profile.Message); --pcap: every frame as a packet of
    its link type (the profile's capture rules), pcapng to a file, a FIFO, "-" (stdout: `| wireshark -k -i -`) or
    pipe:NAME (a Windows named pipe); --tun / --tap: onto a Linux interface"""
    import numpy as np
    import rpps as rp
    params = _params(args.param)
    sync = {}
    for kv in args.sync:
        kind, method = kv.split("=", 1)
        sync[kind] = {"method": method}
    if (args.file is None) == (args.device is None):
        raise SystemExit("rx: a capture file or --device, one of them")
    if args.messages and args.pcap == "-":
        raise SystemExit("rx: --messages and --pcap - both write to stdout")
    rp.set_effort(args.effort)
    p = rp.profile.load(args.profile, sync=sync or None, **params)
    rx = p.rx(kinds=args.kinds.split(",") if args.kinds else None)
    sps = args.sps or p.params.get("sps", 0.0)
    if args.device:
        src = rp.source.Device(args.device, cf=args.cf, Fs=args.fs, rx_gain=args.gain, sps=sps)
    else:
        src = rp.source.File(args.fmt, args.file, Fs=args.fs, cf=args.cf, sps=sps)
    sinks = []
    if args.pcap:
        sinks.append(rp.source.PcapSink(args.pcap, rpps=args.pcap_rpps, clock=args.pcap_clock))
    for spec, mode in [(t, "tun") for t in args.tun] + [(t, "tap") for t in args.tap]:
        name, _, lt = spec.partition(":")
        sinks.append(rp.source.Tun(name, mode=mode, linktype=lt or None))
    report = sys.stderr if args.pcap == "-" else sys.stdout
    bits = []
    n_msgs = 0
    try:
        for block in src(args.block):
            out = rx(block)
            if args.messages or sinks:
                msgs = rx.take_messages()
                n_msgs += len(msgs)
                if args.messages:
                    for m in msgs:
                        print(json.dumps(m.to_dict()))
                if sinks:
                    packets = p.capture.packets(msgs)
                    for s in sinks:
                        packets >> s
            if isinstance(out, dict): # A profile that branches: one branch's output
                name = args.branch or list(out)[-1]
                if name not in out:
                    raise SystemExit(f"{args.profile} has no branch {name!r} (has {', '.join(out)})")
                out = out[name]
            for o in out if isinstance(out, list) else [out]: # (a profile with a burst step: one output per burst)
                x = np.asarray(o.data)
                bits.append(x < 0 if x.dtype.kind == "f" else x.astype(bool))
    except BrokenPipeError: # The reader (Wireshark) went away
        print("rx: the packet reader closed its end", file=sys.stderr)
    finally:
        for s in sinks:
            s.close()
    bits = np.concatenate(bits) if bits else np.zeros(0, bool)
    what = args.file or args.device
    if args.messages:
        print(f"{what}: {n_msgs} messages, {len(bits)} bits out of {args.profile}", file=sys.stderr)
    else:
        print(f"{what}: {len(bits)} bits out of {args.profile}" + (f" ({args.branch})" if args.branch else "")
              + (f", {n_msgs} messages" if sinks else ""), file=report)
    for s in sinks:
        if isinstance(s, rp.source.Tun) and s.skipped:
            print(f"{s.name}: packets of other link types not written: {s.skipped}", file=report)
    if args.out:
        Path(args.out).write_bytes(np.packbits(bits).tobytes())
        print(f"wrote {args.out}", file=report)
    return 0


def _params(pairs):
    """NAME=VALUE pairs: values as JSON where they parse (numbers, lists, true / false), else as names"""
    out = {}
    for kv in pairs:
        k, v = kv.split("=", 1)
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out

def _fields(pairs):
    """--field NAME=VALUE, a STEP.NAME one under its step (a profile that ends in branches)"""
    out = {}
    for k, v in _params(pairs).items():
        step, dot, name = k.partition(".")
        if dot:
            out.setdefault(step, {})[name] = v
        else:
            out[k] = v
    return out

def cmd_tx(args):
    """Transmit with a profile: data (a file's bytes, or random) or packets (from a Linux TUN/TAP interface or a pcap, each
    undone by the profile's capture rule) through its transforms to samples, in a file or out of a radio (--device)

    --packet N splits the data into packets of N bytes, each sent as a burst of its own (its pulses complete), --gap
    seconds apart; otherwise it is one stream. A profile with a burst step places the bursts itself (rpps.sync.BurstTx):
    --gap overrides its gap_s, --hop its carrier offsets, --rate-out its output rate (MF-TDMA, hopping). --field
    NAME=VALUE sets the fields of every frame's header (the profile's schedule or defaults otherwise).

    A profile that ends in branches sends each packet, or --packet bytes, as a frame of --kind's branch; its other
    fields are --field STEP.NAME=VALUE (what a sync step would find too: dmr/burst's fs.word=bs_data)."""
    import numpy as np
    import rpps as rp
    if (args.out is None) == (args.device is None):
        raise SystemExit("tx: a sample file or --device, one of them")
    p = rp.profile.load(args.profile, **_params(args.param))
    packets = args.from_tun or args.from_tap or args.from_pcap
    from_lt = (args.from_tun or "").partition(":")[2] or ("raw" if args.from_tun else "ethernet" if args.from_tap else None)
    enc = rp.profile.Encoder(p, args.rate, kind=args.kind, fields=_fields(args.field) or None, gap=args.gap,
                             hop=[float(f) for f in args.hop.split(",")] if args.hop else None, rate_out=args.rate_out,
                             linktype=from_lt)
    if not enc.bursts and not (args.packet or packets):
        enc.gap = None # (one stream: no silence after it)
    sink, n_out, n_in = None, 0, 0
    def put(o):
        nonlocal sink, n_out
        if sink is None:
            sink = (rp.source.DeviceSink(args.device, cf=args.cf, Fs=o.meta.Fs, tx_gain=args.gain) if args.device
                    else rp.source.Sink(args.fmt, args.out))
        sink.write(o)
        n_out += len(o)
    try:
        if packets:
            if args.from_pcap: # (each packet of its own link type: one the rule's converts from, or the rule's)
                from rpps.link.capture import by_dlt
                items = ((r.data, by_dlt(r.dlt)) for r in rp.source.Pcap(args.from_pcap))
            else:
                name, _, lt = (args.from_tun or args.from_tap).partition(":")
                tun = rp.source.Tun(name, mode="tun" if args.from_tun else "tap", linktype=lt or None)
                items = ((pkt, None) for pkt in tun.packets(timeout=args.timeout))
            for pkt, lt in items:
                put(enc.packet(pkt, linktype=lt))
                n_in += len(pkt)
            put(enc.flush())
        else:
            if args.input:
                data = np.frombuffer(Path(args.input).read_bytes(), np.uint8)
            else:
                data = np.random.default_rng(args.seed).integers(0, 256, args.random, dtype=np.uint8)
            bits = np.unpackbits(data).astype(bool)
            size = 8*args.packet if args.packet else len(bits)
            starts = list(range(0, len(bits), max(size, 1)))
            for k, a in enumerate(starts):
                put(enc.bits(bits[a:a + size], last=k == len(starts) - 1))
            n_in = len(data)
    finally:
        if sink is not None:
            sink.close()
    print(f"{args.out or args.device}: {n_out} samples at {enc.Fs:g} Hz ({n_in} bytes"
          + (f" in {enc.count} packets" if packets else "") + f" through {args.profile})")
    return 0

def _wireshark_plugins():
    """Wireshark's personal Lua plugins folder"""
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "Wireshark" / "plugins"
    return Path.home() / ".local" / "lib" / "wireshark" / "plugins"


def cmd_wireshark(args):
    from rpps.source.pcap import DISSECTOR
    if args.install is None:
        print(DISSECTOR) # (alone on its line: wireshark -X lua_script:"$(rpps wireshark)")
        return 0
    folder = Path(args.install) if args.install else _wireshark_plugins()
    folder.mkdir(parents=True, exist_ok=True)
    print(f"wrote {shutil.copy(DISSECTOR, folder / DISSECTOR.name)}")
    return 0


def cmd_fmt(args):
    """Rewrite config/**/*.json in the house style; with --check only list the files that would change. A "base" the
    folder says too is taken out (one the folder contradicts is an error: move the file)"""
    import rpps # noqa: F401 (registers every resource's loaders)
    from rpps._config import PATH_CONFIG, format_json, join_comments, domains, file_obj
    root = Path(args.dir) if args.dir else PATH_CONFIG
    changed, bad, why = [], [], {}
    for f in sorted(root.rglob("*.json")):
        obj = json.loads(f.read_text())
        rel = f.relative_to(root).with_suffix("").parts
        if isinstance(obj, dict) and "base" in obj and len(rel) > 1 and rel[0] in domains():
            try:
                obj = file_obj(rel[0], rel[1:], obj)
            except Exception as e:
                bad.append(f"{f.relative_to(root)}: {e}")
                continue
        text = format_json(obj) + "\n"
        assert join_comments(json.loads(text)) == join_comments(obj), f # (a long comment is cut into lines)
        if text != f.read_text():
            changed.append(f)
            why[f] = 'has "base" (the folder says it)' if '"base"' in f.read_text() and "base" not in obj else "style"
            if not args.check:
                f.write_text(text)
    for f in changed:
        print(f"{f.relative_to(root)}" + (f": {why[f]}" if args.check else ""))
    for b in bad:
        print(b, file=sys.stderr)
    return 1 if bad or (changed and args.check) else 0


def cmd_survey(args):
    """Survey a capture and print each signal found; --plot also shows the spectrum (needs matplotlib)"""
    import rpps as rp
    src = rp.source.File(args.fmt, args.file, Fs=args.fs, cf=args.cf)
    sv = rp.analysis.survey(src, samples=args.samples)
    print(f"{src.path}: {sv.Fs/1e6:g} MS/s at {sv.cf/1e6:g} MHz, {len(sv)} signals, {sv.bin_hz:.0f} Hz bins, floor {sv.floor:.1f} dB")
    for i, s in enumerate(sv):
        print(f"  {i:>2}  {s.describe()}")
    if args.plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("--plot needs matplotlib (pip install rpps[viz])", file=sys.stderr)
            return 1
        sv.plot()
        plt.show()
    return 0


def _redraws(stream):
    """Whether lines already written to `stream` can be redrawn: a terminal that takes ANSI cursor codes. A Windows
    console does once told to (Windows Terminal already does); one that can't be gets the plain output"""
    if not stream.isatty():
        return False
    if os.name != "nt":
        return True
    try:
        import ctypes
        import msvcrt
        from ctypes import wintypes
        kernel32 = ctypes.windll.kernel32
        handle, mode = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno())), wintypes.DWORD()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004)) # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except (ImportError, OSError, ValueError):
        return False


class _ProfileView:
    """`rpps profile`'s progress, on stderr: on a terminal a line for the capture and one for each signal being worked on,
    redrawn in place; else a line for each thing found or tried"""
    def __init__(self, stream=None):
        self.stream = stream or sys.stderr
        self.tty = _redraws(self.stream)
        self.lines, self.drawn, self.tenth = {}, 0, None

    def __call__(self, ev):
        if ev.kind == "survey":
            return
        key = None if ev.freq is None else (ev.signal, ev.freq)
        if ev.kind == "done":
            self.lines.pop(key, None)
            self.lines.pop(None, None)
        elif self.tty:
            self.lines[key] = " ".join(str(ev).split("\n")[0:2])
            self.clear()
            self.draw()
        elif ev.kind == "read": # (a line a tenth of the way)
            tenth = (ev.what, 10*ev.done//ev.total)
            if tenth != self.tenth:
                self.tenth = tenth
                print(ev, file=self.stream, flush=True)
        else:
            print(ev, file=self.stream, flush=True)

    def clear(self):
        if self.drawn:
            self.stream.write(f"\x1b[{self.drawn}F\x1b[J")
            self.drawn = 0

    def draw(self):
        width = shutil.get_terminal_size().columns - 1
        for line in self.lines.values():
            self.stream.write(line.split("\n")[0][:width] + "\n")
        self.drawn = len(self.lines)
        self.stream.flush()


class _ProfileTable:
    """`rpps profile --table`: a row a signal, redrawn in place on a terminal while the run goes (never taller than it,
    so nothing scrolls), and `text()` the whole of it at the end"""
    HEAD = f"{'#':>4} {'MHz':>11} {'kHz':>6} {'kBd':>8} {'mod':<7} {'code':<22} state"

    def __init__(self, signals, picked, cf=0.0, stream=None, every=0.1):
        """signals: the survey's; picked: the indices profiled; every: seconds between redraws, at least"""
        self.stream = stream or sys.stderr
        self.tty = _redraws(self.stream)
        self.every, self.last, self.drawn, self.head = every, 0.0, 0, ""
        self.cf = cf
        self.rows = {str(i): self._row(str(i), cf + signals[i].mid, signals[i].width) for i in picked}

    @staticmethod
    def _row(name, hz, width):
        return {"name": name, "hz": hz, "width": width, "kbd": "-", "mod": "-", "code": "-", "state": "waiting", "rank": 2}

    def __call__(self, ev):
        """ranks: 0 being worked on, 1 done and solved, 2 waiting, 3 done unsolved: the order rows are kept on screen"""
        if ev.kind == "done":
            self._done(ev)
        elif ev.signal is not None and str(ev.signal) in self.rows:
            row = self.rows[str(ev.signal)]
            row["state"], row["rank"] = ev.what, 0
            at = re.match(r"(\S+) at ([\d.eE+]+) kBd", ev.what) if ev.kind == "acquired" else None
            if at:
                row["mod"], row["kbd"], row["state"] = at[1].lower(), f"{float(at[2]):.4g}", "acquired"
        percent = int(ev.percent)
        done = sum(r["rank"] in (1, 3) for r in self.rows.values())
        solved = sum(r["rank"] == 1 for r in self.rows.values())
        self.head = f"{percent:3d}% {ev.elapsed:6.1f}s  {done}/{len(self.rows)} done, {solved} solved"
        if ev.signal is None and ev.kind != "done":
            self.head += f"  {ev.what}" + (f" {ev.done}/{ev.total}" if ev.total else "")
        if self.tty and (ev.kind == "done" or time.monotonic() - self.last >= self.every):
            self.draw()

    def _done(self, ev):
        p = ev.profile
        at = re.match(r"signal (\d+(?:\.\d+)?)", p.name)
        name = at[1] if at else p.name
        sig = p.signal
        row = self.rows.get(name)
        if row is None: # (a carrier of a box that was split)
            row = self.rows[name] = self._row(name, self.cf + sig.mid, sig.width)
        det = p.det
        row["hz"], row["width"] = self.cf + sig.mid, sig.width
        row["kbd"], row["mod"] = ("-", "-") if det is None else (f"{det.baud/1e3:.4g}", det.mod)
        row["code"], row["state"] = _outcome(p)
        row["rank"] = 1 if p.solved and p.carries_data else 3

    @staticmethod
    def _line(r):
        return (f"{r['name']:>4} {r['hz']/1e6:>+11.4f} {r['width']/1e3:>6.0f} {r['kbd']:>8} {r['mod']:<7} "
                f"{r['code'][:22]:<22} {r['state']}")

    def _ordered(self, rows):
        return sorted(rows, key=lambda r: [int(x) if x.isdigit() else 0 for x in r["name"].split(".")])

    CELL = 30 # The narrowest column of several: number, frequency and the start of a status

    @staticmethod
    def _cell(r):
        """A row in short, for one of several columns: number, frequency, status (what matters most first)"""
        about = "" if r["kbd"] == "-" else f"{r['kbd']}k {r['mod']}"
        if r["rank"] == 1:
            status = f"SOLVED {r['code'] if r['code'] != '-' else r['state']} {about}"
        elif r["rank"] == 3:
            status = f"{r['state']}  {about}"
        elif r["rank"] == 0:
            status = f"> {about if r['state'] == 'acquired' else r['state']}"
        else:
            status = r["state"]
        return f"{r['name']:>4} {r['hz']/1e6:>+11.4f} {status}"

    def lines(self, height=None, width=None):
        """The head and a row a signal. Where they don't fit in `height` lines, columns of short rows side by side in
        `width` characters; where those don't either, the rows shown are the ones worked on, then solved, waiting,
        unsolved. height None: one column of full rows, all of them"""
        rows = self._ordered(self.rows.values())
        room = len(rows) if height is None else max(1, height - 2) # (the head and the column names)
        if len(rows) <= room:
            return [self.head, self.HEAD] + [self._line(r) for r in rows]
        width = width or 80
        most = max(1, (width + 2)//(self.CELL + 2))
        n = min(most, -(-len(rows)//room))
        more = []
        if len(rows) > n*room:
            room = max(1, room - 1)
            kept = sorted(rows, key=lambda r: r["rank"])[:n*room]
            more = [f"     ... {len(rows) - len(kept)} more"]
            rows = self._ordered(kept)
        tall = -(-len(rows)//n)
        cell = (width - 2*(n - 1))//n
        join = lambda parts: "  ".join(f"{x[:cell]:<{cell}}" for x in parts).rstrip()
        names = join([f"{'#':>4} {'MHz':>11} status"]*n)
        return [self.head, names] + [join([self._cell(r) for r in rows[i::tall]]) for i in range(tall)] + more

    def clear(self):
        if self.drawn:
            self.stream.write(f"\x1b[{self.drawn}F\x1b[J")
            self.drawn = 0

    def draw(self):
        size = shutil.get_terminal_size()
        lines = [line.replace("\n", " ")[:size.columns - 1] for line in self.lines(size.lines - 1, size.columns - 1)]
        up = f"\x1b[{self.drawn}F" if self.drawn else ""
        # (over what is there, a line at a time, so it doesn't flicker)
        self.stream.write(up + "".join(f"{line}\x1b[K\n" for line in lines) + "\x1b[J")
        self.stream.flush()
        self.drawn, self.last = len(lines), time.monotonic()

    def text(self):
        return "\n".join([self.HEAD] + [self._line(r) for r in self._ordered(self.rows.values())])


def _capture(rp, args):
    """The source `rpps profile` reads, and what it took it to be, in words"""
    name = str(args.file)
    if name.endswith((".sigmf-meta", ".sigmf-data", ".sigmf")):
        src = rp.source.SigMF(name)
        return src, f"{name}: SigMF, {src.Fs/1e6:g} MS/s at {src.cf/1e6:g} MHz, {src.datatype} (its metadata)"
    if args.fs is None:
        raise ValueError(f"{name}: give --fs (only a SigMF recording says its own sample rate)")
    if name.endswith(".npy"):
        import numpy as np
        src = rp.source.Memory(np.load(name), Fs=args.fs, cf=args.cf)
        return src, f"{name}: {len(src.samples)} {src.samples.dtype} samples, {args.fs/1e6:g} MS/s (--fs) at {args.cf/1e6:g} MHz"
    return (rp.source.File(args.fmt, name, Fs=args.fs, cf=args.cf),
            f"{name}: {args.fmt} (--fmt), {args.fs/1e6:g} MS/s (--fs) at {args.cf/1e6:g} MHz (--cf)")


def _timing(times, ev, top=3):
    """The longest of what was tried on the signal a "done" event is of: [(what, seconds until the next)]"""
    seen = times.get((ev.signal, ev.freq), [])
    took = {}
    for (what, t), (_, after) in zip(seen, seen[1:] + [("", ev.elapsed)]):
        took[what] = took.get(what, 0.0) + after - t
    return sorted(took.items(), key=lambda kv: -kv[1])[:top]


def _outcome(p):
    """(the code a profile names or "-", how it ended)"""
    code = next((s.what.split()[1] if s.what.startswith("conv ") else s.what.split()[-1] for s in p.steps
                 if s.kind == "fec" and s.status != "unsolved" and s.what), "-")
    end = p.profile_name or ("no data" if not p.carries_data else "solved" if p.solved else
                             f"at {p.unsolved.kind}" if p.unsolved is not None else "?")
    return code, end


def _summary(profiles):
    """A line a signal within 80 columns, profiles alike (rate, modulation, code, outcome) together"""
    rows = {}
    for p in profiles:
        det = p.det
        code, end = _outcome(p)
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
    if args.jobs != 1: # (one BLAS thread a worker; before numpy is loaded)
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(v, "1")
    import rpps as rp
    paths = None
    if args.config:
        for d in args.config:
            rp.add_config_path(d)
        if args.only:
            paths = args.config
    elif args.only:
        print("--only takes the directories --config names", file=sys.stderr)
        return 1
    try:
        src, said = _capture(rp, args)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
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
    view = None if args.quiet or args.table else _ProfileView()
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
               args.no_blind, args.config, args.only, args.budget, rp.__version__]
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
        table = _ProfileTable(sv, picked, cf=float(getattr(src, "cf", 0.0) or 0.0))
        if args.quiet:
            table.tty = False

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
                out.write(json.dumps({"file": str(args.file), "mid": p.signal.mid, "profile": p.to_dict()}, default=str) + "\n")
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
                            jobs=jobs, progress=progress, paths=paths, budget=args.budget)
        if shown:
            if table is not None:
                if table.tty: # (the last frame stays: nothing more that would scroll it away)
                    table.draw()
                    table.drawn = 0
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
            table.drawn = 0 # (an interrupted run leaves its table)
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


def cmd_solve(args):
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
    found = framed.layers if framed is not None else A.identify.solve(bits)
    if not found:
        print("  nothing found: no code, RS, scrambler or PRBS (white under every test: encrypted, compressed, or too short)")
    for h, g in found:
        print(f"  {h.kind}: {h.name}  (z {h.z:.1f})" + (f"\n      save to decode with it: {g!r}" if g is not None else ""))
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


_LDPC_RATES = {"B1": "1_4", "B2": "1_3", "B3": "2_5", "B4": "1_2", "B5": "3_5", "B6": "2_3", "B7": "3_4", "B8": "4_5",
               "B9": "5_6", "B10": "8_9", "B11": "9_10"}


def _ldpc_parse(text):
    out = {}
    for m in re.finditer(r"struct DVB_S2_TABLE_(\w+)\s*\{(.*?)\n\};", text, re.S):
        body = m.group(2)

        def arr(name):
            a = re.search(name + r"\[\]\s*=\s*\{(.*?)\};", body, re.S)
            return [int(x) for x in re.findall(r"\d+", a.group(1))] if a else None

        def const(n):
            return int(re.search(rf"static const int {n} = (\d+);", body).group(1))

        out[m.group(1)] = dict(M=const("M"), N=const("N"), K=const("K"), DEG=arr("DEG"), LEN=arr("LEN"), POS=arr("POS"))
    return out


def _ldpc_rows(t):
    pos, out = iter(t["POS"]), []
    for deg, n in zip(t["DEG"], t["LEN"]):
        if deg == 0:
            break
        for _ in range(n):
            out.append([next(pos) for _ in range(deg)])
    return out


def cmd_gen_ldpc(args):
    """Turn DVB-S2 LDPC parity address tables (EN 302 307 annex B/C) into config/fec/block/ldpc files

    The input is xdsopl/LDPC's dvb_s2_tables.hh (https://github.com/xdsopl/LDPC). It is read as data, never executed.
    """
    from rpps._config import PATH_CONFIG, format_json
    tables = _ldpc_parse(Path(args.tables).read_text())
    root = Path(args.out) if args.out else PATH_CONFIG / "fec" / "block" / "ldpc"
    root.mkdir(parents=True, exist_ok=True)
    for i in args.ids or ["B5", "B7"]:
        t = tables[i]
        r = _ldpc_rows(t)
        assert len(r) * t["M"] == t["K"], (i, len(r), t["K"])
        name = f"dvbs2_64800_{_LDPC_RATES[i]}"
        obj = {"extends": "dvbs2_64800",
               "comment": f"DVB-S2 normal frame LDPC rate {_LDPC_RATES[i].replace('_', '/')}: parity address table B.{i[1:]} of EN 302 307",
               "k": t["K"], "table": r}
        obj.update({key: v for key, v, parent in (("n", t["N"], 64800), ("group", t["M"], 360)) if v != parent})
        (root / f"{name}.json").write_text(format_json(obj) + "\n")
        print(name, "rows", len(r), "k", t["K"])
    return 0


def cmd_cache(args):
    """Build ahead what a run builds at its start: the config tree as one local file (rp.config_cache(disk=True)) and the
    package's bytecode, so the next runs do not read every definition file or compile a module"""
    import time
    import rpps as rp
    from rpps import _config
    if args.clear:
        print(f"Removed {_config.clear_snapshots()} snapshot(s) from {_config.cache_dir()}")
        return 0
    if args.status:
        st = _config.snapshot_status()
        if not st["exists"]:
            print(f"No snapshot of these config directories yet ({st['file']}): python -m rpps cache builds it")
            return 1
        print(f"{st['file']}: {st['files']} definition files, {st['bytes']/1e6:.2f} MB, built {st['age']/3600:.1f} h ago")
        for what in ("changed", "added", "removed"):
            if st[what]:
                print(f"  {what} since: {len(st[what])} (e.g. {st[what][0]})")
        stale = any(st[w] for w in ("changed", "added", "removed"))
        print("  stale: python -m rpps cache --rebuild" if stale else "  up to date")
        return 1 if stale else 0
    t = time.perf_counter()
    f, n = _config.snapshot(rebuild=args.rebuild)
    print(f"Config: {n} definition files of {', '.join(str(r) for r in _config.roots_all())}\n  in {f} ({time.perf_counter() - t:.2f} s)")
    if not args.no_bytecode:
        import compileall
        pkg = Path(rp.__file__).parent
        t = time.perf_counter()
        try:
            ok = compileall.compile_dir(pkg, quiet=2, workers=0)
            print(f"Bytecode: {pkg} {'compiled' if ok else 'compiled, with errors'} ({time.perf_counter() - t:.2f} s)")
        except OSError as e:
            print(f"Bytecode: not written ({e})")
    print("Use it: rp.config_cache(True, disk=True) or RPPS_CONFIG_CACHE=disk (python -m rpps cache --status says when it is stale)")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rpps", description="RF Parameter Processor Suite")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ls = sub.add_parser("ls", help="list the definitions there are, by resource")
    p_ls.add_argument("category", nargs="*", choices=list(CATEGORIES), help="limit output to these categories (default: all)")
    p_ls.add_argument("--tag", help="only the definitions with this tag (a standard or system: dvb-s2, ccsds, ...), across every resource")
    p_ls.add_argument("--path", help="only the definitions of this config path (its name; builtin: the shipped ones)")
    p_ls.add_argument("--tags", action="store_true", help="list the tags and how many definitions carry each")
    p_ls.add_argument("--all", action="store_true", help="also the abstract parents other definitions extend")
    p_ls.add_argument("--blind", action="store_true",
                      help="only what the blind tools (survey, identify, solve) try: no examples, only the selected tags ($RPPS_CONFIG_TAGS)")
    p_ls.set_defaults(fn=cmd_ls)

    p_steps = sub.add_parser("steps", help="list the step kinds and sync methods a profile can use")
    p_steps.add_argument("category", nargs="?", help="show the keys of this category's kinds (signal, sync, wave...)")
    p_steps.add_argument("kind", nargs="?", help="of this kind")
    p_steps.add_argument("method", nargs="?", help="of this method of a sync kind")
    p_steps.set_defaults(fn=cmd_steps)

    p_k = sub.add_parser("keys", help="the keys a resource's definitions take: fec/block rs, crc, sequence word")
    p_k.add_argument("resource", nargs="?", help="a resource, or resource/folder (default: list them)")
    p_k.add_argument("type", nargs="?", help="one type of it")
    p_k.set_defaults(fn=cmd_keys)

    p_sc = sub.add_parser("schema", help="JSON Schemas of definition files, for an editor's completion and hover help")
    p_sc.add_argument("resource", nargs="?", help="profile (default), or a resource: crc, fec/block...")
    p_sc.add_argument("-o", "--out", help="write it here (default: stdout)")
    p_sc.add_argument("--all", metavar="DIR", help="write every resource's schema into this directory")
    p_sc.set_defaults(fn=cmd_schema)

    p_show = sub.add_parser("show", help="print a definition, e.g. fec/block/rs/204_188")
    p_show.add_argument("ref", help="<resource>/<name>")
    p_show.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                        help="fill the params in, this one so (repeatable; the others their defaults)")
    p_show.set_defaults(fn=cmd_show)

    p_ck = sub.add_parser("check", help="whether a definition or profile is right: every error at once, a loopback")
    p_ck.add_argument("ref", help="a profile's name, <resource>/<name>, a .json file, or a config directory")
    p_ck.add_argument("--param", action="append", default=[], metavar="NAME=VALUE", help="a parameter (repeatable)")
    p_ck.add_argument("--loopback", action="store_true", help="transmit random bytes through the profile and receive them")
    p_ck.add_argument("--bytes", type=int, help="--loopback: bytes a send (default: what the profile's \"loopback\" says, "
                      "else 4096)")
    p_ck.set_defaults(fn=cmd_check)

    p_gr = sub.add_parser("graph", help="what a definition does and needs, as a flow chart: gsm/downlink, crc/crc32_ieee")
    p_gr.add_argument("ref", help="a profile's name, or <resource>/<name>")
    p_gr.add_argument("--param", action="append", default=[], metavar="NAME=VALUE", help="a parameter (repeatable)")
    out = p_gr.add_mutually_exclusive_group()
    out.add_argument("--mermaid", action="store_true", help="a Mermaid flowchart")
    out.add_argument("--html", metavar="FILE", help="write a self-contained page")
    out.add_argument("--json", action="store_true", help="the chart's data")
    p_gr.set_defaults(fn=cmd_graph)

    p_rx = sub.add_parser("rx", help="receive a capture file with a profile")
    p_rx.add_argument("profile", help="profile, e.g. dvbs2/normal")
    p_rx.add_argument("file", nargs="?", help="capture file (or --device)")
    p_rx.add_argument("--device", help="receive from a radio instead: a pysdrlib driver or target (hackrf, hackrf@SERIAL)")
    p_rx.add_argument("--gain", type=float, default=None, help="--device: receive gain, a fraction 0-1 of its range")
    p_rx.add_argument("--fs", type=float, required=True, help="sample rate [Hz]")
    p_rx.add_argument("--fmt", default="cf32", help="sample format (default: cf32)")
    p_rx.add_argument("--cf", type=float, default=0.0, help="centre frequency [Hz]")
    p_rx.add_argument("--sps", type=float, default=0.0, help="samples per symbol (default: the profile's sps parameter)")
    p_rx.add_argument("--block", type=int, default=1 << 16, help="samples per block (default: 65536)")
    p_rx.add_argument("--param", action="append", default=[], metavar="NAME=VALUE", help="a profile parameter (repeatable)")
    p_rx.add_argument("--sync", action="append", default=[], metavar="KIND=METHOD", help="a sync method, e.g. timing=known (repeatable)")
    p_rx.add_argument("--effort", default="balanced", choices=("fast", "balanced", "max"),
                      help="speed against recovered SNR (default: balanced; see rpps._effort)")
    p_rx.add_argument("--out", help="write the bits out as bytes here")
    p_rx.add_argument("--branch", help="a profile that branches: the branch whose bits go out (default: the last)")
    p_rx.add_argument("--messages", action="store_true", help="print every frame decoded, one JSON line each (to stdout)")
    p_rx.add_argument("--kinds", metavar="KIND,...", help="only these message kinds, and only the steps they need "
                      "(default: all; rp.profile.info(name).kinds lists them)")
    p_rx.add_argument("--pcap", metavar="TARGET", help="every frame as a packet (the profile's capture rules), pcapng to a "
                      "file, a FIFO, - (stdout: | wireshark -k -i -) or pipe:NAME (Windows: wireshark -k -i \\\\.\\pipe\\NAME)")
    p_rx.add_argument("--pcap-rpps", action="store_true", help="--pcap: every packet in RPPS's header for the dissector `rpps wireshark` names")
    p_rx.add_argument("--pcap-clock", default="message", choices=("message", "wall"),
                      help="--pcap: stamp packets with their message's time (default) or the time they are written")
    p_rx.add_argument("--tun", action="append", default=[], metavar="NAME[:LINKTYPE]",
                      help="write packets of this link type (default raw IP) onto a Linux TUN interface (repeatable)")
    p_rx.add_argument("--tap", action="append", default=[], metavar="NAME", help="write Ethernet packets onto a Linux TAP interface")
    p_rx.set_defaults(fn=cmd_rx)

    p_tx = sub.add_parser("tx", help="transmit data or packets with a profile into a sample file or out of a radio")
    p_tx.add_argument("profile", help="profile, e.g. ble/adv")
    p_tx.add_argument("out", nargs="?", help="sample file to write (or --device)")
    p_tx.add_argument("--device", help="transmit with a radio instead: a pysdrlib driver or target")
    p_tx.add_argument("--cf", type=float, default=None, help="--device: transmit frequency [Hz]")
    p_tx.add_argument("--gain", type=float, default=None, help="--device: transmit gain, a fraction 0-1 of its range")
    p_tx.add_argument("--rate", type=float, required=True, help="rate of the data at the profile's first step (bits or symbols a second)")
    p_tx.add_argument("--fmt", default="cf32", help="sample format (default: cf32)")
    src = p_tx.add_mutually_exclusive_group(required=True)
    src.add_argument("--in", dest="input", help="the data: this file's bytes")
    src.add_argument("--random", type=int, help="the data: this many random bytes")
    src.add_argument("--from-tun", metavar="NAME[:LINKTYPE]", help="packets the system sends on a Linux TUN interface")
    src.add_argument("--from-tap", metavar="NAME", help="Ethernet frames the system sends on a Linux TAP interface")
    src.add_argument("--from-pcap", metavar="FILE", help="the packets of a pcap or pcapng capture (a FIFO is read as written)")
    p_tx.add_argument("--kind", help="packets: the message kind whose capture rule they follow (default: the profile's one)")
    p_tx.add_argument("--timeout", type=float, default=None, help="--from-tun/tap: stop after this many seconds with no packet")
    p_tx.add_argument("--seed", type=int, default=0, help="seed of --random")
    p_tx.add_argument("--packet", type=int, default=0, help="bytes a packet, each sent as a burst of its own")
    p_tx.add_argument("--gap", type=float, default=None, help="seconds between packets (a burst profile: its gap_s otherwise)")
    p_tx.add_argument("--hop", default="", metavar="F1,F2,...", help="a burst profile: carrier offsets [Hz] cycled burst by burst")
    p_tx.add_argument("--rate-out", type=float, default=None, help="a burst profile: output sample rate (the bursts' own otherwise)")
    p_tx.add_argument("--param", action="append", default=[], metavar="NAME=VALUE", help="a profile parameter (repeatable)")
    p_tx.add_argument("--field", action="append", default=[], metavar="[STEP.]NAME=VALUE", help="a header field of every frame (repeatable)")
    p_tx.set_defaults(fn=cmd_tx)

    p_sv = sub.add_parser("survey", help="find and list the signals in a capture file")
    p_sv.add_argument("file", help="capture file")
    p_sv.add_argument("--fs", type=float, required=True, help="sample rate [Hz]")
    p_sv.add_argument("--fmt", default="cf32", help="sample format, see rp.source.formats.ls() (default: cf32, complex float32 pairs)")
    p_sv.add_argument("--cf", type=float, default=0.0, help="centre frequency [Hz] (default: 0)")
    p_sv.add_argument("--samples", type=int, default=2**17, help="samples to read (default: 131072)")
    p_sv.add_argument("--plot", action="store_true", help="show the survey plot (needs matplotlib)")
    p_sv.set_defaults(fn=cmd_survey)

    p_pr = sub.add_parser("profile", help="every step that processes each signal of a capture, and what is unknown")
    p_pr.add_argument("file", help="capture: raw samples, .npy, or a SigMF recording")
    p_pr.add_argument("--fs", type=float, help="sample rate [Hz] (a SigMF recording says its own)")
    p_pr.add_argument("--fmt", default="cf32", help="sample format (default: cf32); a gqrx .cs16 is ci16t")
    p_pr.add_argument("--cf", type=float, default=0.0, help="centre frequency [Hz] (default: 0)")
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
    p_pr.add_argument("--config", action="append", metavar="DIR", help="a directory of definitions of your own (repeatable)")
    p_pr.add_argument("--only", action="store_true", help="try only --config's definitions (what they use is still found)")
    p_pr.add_argument("--out", metavar="DIR", help="write each profile here as it finishes; a rerun skips those done")
    p_pr.add_argument("--budget", type=float, help="seconds of work a signal, then it is left unfinished")
    p_pr.add_argument("--timing", action="store_true", help="after each profile, what took it longest")
    p_pr.add_argument("--no-blind", action="store_true", help="skip the blind tools where no definition fits (faster)")
    p_pr.add_argument("--json", help="also append each profile as a JSON line here")
    p_pr.add_argument("--save", metavar="NAME", help="save the profile of each signal decoded with no shipped profile as "
                      "guess/NAME_<index>")
    p_pr.add_argument("--dest", help="--save: the config directory, or a config path's name (default: the first of $RPPS_CONFIG)")
    p_pr.set_defaults(fn=cmd_profile)

    p_so = sub.add_parser("solve", help="what a demodulated bit or symbol stream carries: codes, RS, scramblers, frames")
    p_so.add_argument("file", help="bits (one a byte, or packed with --format bytes), or a .npy of bits or complex symbols")
    p_so.add_argument("--format", choices=["bits", "bytes", "npy"], default="bits", help="how the file holds the bits")
    p_so.add_argument("--mod", default="qpsk", help="constellation of a symbol file (default: qpsk)")
    p_so.add_argument("--save", metavar="NAME", help="save what was found as definitions guess/NAME and, where every layer "
                      "runs as found, a profile guess/NAME")
    p_so.add_argument("--dest", help="--save: the config directory, or a config path's name (default: the first of $RPPS_CONFIG)")
    p_so.set_defaults(fn=cmd_solve)

    p_ws = sub.add_parser("wireshark", help="where RPPS's Wireshark dissector is (rpps rx --pcap-rpps), or install it")
    p_ws.add_argument("--install", nargs="?", const="", metavar="DIR", help="copy it into Wireshark's personal Lua "
                      "plugins folder (or DIR)")
    p_ws.set_defaults(fn=cmd_wireshark)

    p_ca = sub.add_parser("cache", help="build the config snapshot and bytecode ahead, so later runs start faster")
    p_ca.add_argument("--rebuild", action="store_true", help="read the config files again (after a change); else a snapshot already there stays")
    p_ca.add_argument("--status", action="store_true", help="whether the snapshot is there and still matches the files (exit 1 if not)")
    p_ca.add_argument("--clear", action="store_true", help="delete the snapshots")
    p_ca.add_argument("--no-bytecode", action="store_true", help="only the config snapshot")
    p_ca.set_defaults(fn=cmd_cache)

    p_fmt = sub.add_parser("fmt", help="rewrite config json files in one style")
    p_fmt.add_argument("dir", nargs="?", help="config directory (default: the shipped config)")
    p_fmt.add_argument("--check", action="store_true", help="only list files that would change, exit 1 if any")
    p_fmt.set_defaults(fn=cmd_fmt)

    p_gen = sub.add_parser("gen-ldpc", help="generate DVB-S2 LDPC config files from dvb_s2_tables.hh")
    p_gen.add_argument("tables", help="path to xdsopl/LDPC dvb_s2_tables.hh")
    p_gen.add_argument("ids", nargs="*", help="table ids, e.g. B5 B7 (default: B5 B7)")
    p_gen.add_argument("--out", help="output directory (default: the shipped config/fec/block/ldpc)")
    p_gen.set_defaults(fn=cmd_gen_ldpc)

    args = parser.parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
