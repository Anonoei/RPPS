"""
RPPS command line interface

    python -m rpps ls [category ...] [--tag dvb-s2] [--tags] [--all]
    python -m rpps steps
    python -m rpps rx <profile> <capture> --fs <Hz> [--out bits.bin] [--messages] [--status]
    python -m rpps tx <profile> <out> --rate <Hz> --in <file> [--status]
    python -m rpps survey <capture> --fs <Hz> [--watch]
    python -m rpps profile <capture> --fs <Hz> [--table] [--signals 0,3] [--no-blind] [--json out.jsonl]
    python -m rpps solve <bits or symbols file> [--format bits|bytes|npy] [--mod qpsk]
    python -m rpps identify <symbols.npy> [--mod qpsk] [--blind]
    python -m rpps optimize [compute | storage | status | clear]
    python -m rpps cache [build | status | clear]
    python -m rpps wireshark [--install [dir]]
    python -m rpps fmt [--check] [dir]
    python -m rpps gen-ldpc <dvb_s2_tables.hh> [table ids ...] [--out dir]
"""
import argparse
import contextlib
import json
import os
import re
import shutil
import sys
import textwrap
from pathlib import Path

from rpps._terminal import EventView, ProfileTable, RxStatus, TxStatus, outcome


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
        print(f"Searches try only the paths {', '.join(rp.selected_paths())} and what their definitions use "
              "($RPPS_SELECT_PATHS)")
    if args.path:
        try:
            found = rp._config.in_path(args.path, all=args.all)
        except rp.errors.ConfigError as e:
            print(e, file=sys.stderr)
            return 1
        _show(f"In {args.path}", found, width)
        return 0
    if rp._config.selected_tags():
        print(f"Searches try only tags {', '.join(rp._config.selected_tags())} and untagged definitions ($RPPS_SELECT_TAGS)")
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
    try:
        _configured(rp, args)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    params = _params(args.param)
    sync = {}
    for kv in args.sync:
        kind, method = kv.split("=", 1)
        sync[kind] = {"method": method}
    if (args.file is None) == (args.device is None):
        raise SystemExit("rx: a capture file or --device, one of them")
    if args.messages and args.pcap == "-":
        raise SystemExit("rx: --messages and --pcap - both write to stdout")
    p = rp.profile.load(args.profile, sync=sync or None, **params)
    rx = p.rx(kinds=args.kinds.split(",") if args.kinds else None)
    sps = args.sps or p.params.get("sps", 0.0)
    if args.device:
        if args.fs is None:
            raise SystemExit("rx: --device needs --fs")
        src = rp.source.Device(args.device, cf=args.cf, Fs=args.fs, rx_gain=args.gain, sps=sps)
    if args.device is None:
        try:
            src, _ = _capture(rp, args, sps=sps)
        except (ValueError, FileNotFoundError, KeyError) as e:
            print(e, file=sys.stderr)
            return 1
    sinks = []
    if args.pcap:
        sinks.append(rp.source.PcapSink(args.pcap, rpps=args.pcap_rpps, clock=args.pcap_clock))
    for spec, mode in [(t, "tun") for t in args.tun] + [(t, "tap") for t in args.tap]:
        name, _, lt = spec.partition(":")
        sinks.append(rp.source.Tun(name, mode=mode, linktype=lt or None))
    report = sys.stderr if args.pcap == "-" else sys.stdout
    out_bits = _BitFile(args.out)
    status = RxStatus(src) if args.status else None
    if status is not None:
        rx.watch(status.event)
    n_msgs, stopped = 0, False
    try:
        for block in src(args.block, progress=None if status is None else status.event):
            out = rx(block)
            msgs = rx.take_messages() if args.messages or sinks else []
            if status is not None:
                status(block)
            if args.messages or sinks:
                n_msgs += len(msgs)
                if args.messages:
                    if status is not None and msgs:
                        status.clear()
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
                out_bits.add(x < 0 if x.dtype.kind == "f" else x.astype(bool))
    except KeyboardInterrupt: # How a radio is stopped: what was received is kept
        stopped = True
    except BrokenPipeError: # The reader (Wireshark) went away
        print("rx: the packet reader closed its end", file=sys.stderr)
    finally:
        for s in sinks:
            s.close()
        out_bits.close()
        if status is not None:
            status.close()
    if stopped:
        print("rx: stopped", file=sys.stderr)
    what = args.file or args.device
    if args.messages:
        print(f"{what}: {n_msgs} messages, {out_bits.count} bits out of {args.profile}", file=sys.stderr)
    else:
        print(f"{what}: {out_bits.count} bits out of {args.profile}" + (f" ({args.branch})" if args.branch else "")
              + (f", {n_msgs} messages" if sinks else ""), file=report)
    for s in sinks:
        if isinstance(s, rp.source.Tun) and s.skipped:
            print(f"{s.name}: packets of other link types not written: {s.skipped}", file=report)
    if args.out:
        print(f"wrote {args.out}", file=report)
    return 130 if stopped and not args.device else 0 # (a file's run cut short is not done)


class _BitFile:
    """`rx --out`: bits written to a file as they come, MSB first, the last byte padded; path None: only counted"""
    def __init__(self, path):
        self.f = None if path is None else open(path, "wb")
        self.count, self.rest = 0, None

    def add(self, bits):
        import numpy as np
        self.count += len(bits)
        if self.f is None:
            return
        if self.rest is not None:
            bits = np.concatenate((self.rest, bits))
        whole = len(bits)//8*8
        self.f.write(np.packbits(bits[:whole]).tobytes())
        self.f.flush()
        self.rest = bits[whole:].copy()

    def close(self):
        import numpy as np
        if self.f is not None and not self.f.closed:
            if self.rest is not None and len(self.rest):
                self.f.write(np.packbits(self.rest).tobytes())
            self.f.close()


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
    try:
        _configured(rp, args)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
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
    status = TxStatus() if args.status else None
    def put(o):
        nonlocal sink, n_out
        if sink is None:
            sink = (rp.source.DeviceSink(args.device, cf=args.cf, Fs=o.meta.Fs, tx_gain=args.gain) if args.device
                    else rp.source.Sink(args.fmt, args.out))
        sink.write(o)
        n_out += len(o)
        if status is not None:
            status.sent(o)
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
                if status is not None:
                    status.bytes, status.packets = status.bytes + len(pkt), status.packets + 1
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
                if status is not None:
                    status.bytes = min(a + size, len(bits))//8
                put(enc.bits(bits[a:a + size], last=k == len(starts) - 1))
            n_in = len(data)
    finally:
        if sink is not None:
            sink.close()
        if status is not None:
            status.close()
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
    """`survey --watch`: the signals a rpps.analysis.spectrum.find.Finder holds over about half a second, as the source is read"""
    from rpps._terminal import SignalList
    from rpps.analysis.spectrum.find import Finder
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


def _capture_args(p, optional=False, radio=False):
    """The options of a command that reads a capture; radio: or a radio instead (--device)"""
    p.add_argument("file", **({"nargs": "?"} if optional or radio else {}),
                   help="capture: raw samples, .npy, or a SigMF recording" + (" (or --device)" if radio else ""))
    p.add_argument("--fs", type=float, help="sample rate [Hz] (a SigMF recording says its own)")
    p.add_argument("--fmt", default="cf32", help="sample format, see rp.source.formats.ls() (default: cf32; a gqrx .cs16 is ci16t)")
    p.add_argument("--cf", type=float, default=0.0, help="centre frequency [Hz] (default: 0)")
    if radio:
        p.add_argument("--device", help="read a radio instead: a pysdrlib driver or target (hackrf, hackrf@SERIAL)")
        p.add_argument("--gain", type=float, default=None, help="--device: receive gain, a fraction 0-1 of its range")


def _options(p, search=False):
    """The options every command that loads definitions takes; search: it also looks through them"""
    p.add_argument("--config", action="append", metavar="DIR", help="a directory of definitions of your own (repeatable)")
    if search:
        p.add_argument("--only", action="store_true", help="try only --config's definitions (what they use is still found)")
        p.add_argument("--tags", help="try only definitions with these tags, and untagged ones: dvb-s2,ccsds")
    p.add_argument("--effort", choices=("fast", "balanced", "max"),
                   help="speed against recovered SNR (default: $RPPS_EFFORT, else balanced; see rpps._effort)")


def _configured(rp, args):
    """Take up --config, --effort, --only and --tags: a context to run the command in (rp.selecting where --only or
    --tags narrow). ValueError: --only without --config"""
    only = getattr(args, "only", False)
    if only and not args.config:
        raise ValueError("--only takes the directories --config names")
    for d in args.config or ():
        rp.add_config_path(d)
    if args.effort:
        rp.set_effort(args.effort)
    narrow = {}
    if only:
        from rpps.analysis.signal_profile._run import _path_name
        narrow["paths"] = [_path_name(d) for d in args.config]
    if getattr(args, "tags", None):
        narrow["tags"] = args.tags.split(",")
    return rp.selecting(**narrow) if narrow else contextlib.nullcontext()


def _source(rp, args):
    """The source of a command: a radio (--device) or the capture file"""
    if args.device is None:
        return _capture(rp, args)
    if args.file is not None:
        raise ValueError("a capture file or --device, one of them")
    if args.fs is None:
        raise ValueError("--device needs --fs")
    src = rp.source.Device(args.device, cf=args.cf, Fs=args.fs, rx_gain=args.gain)
    return src, f"{args.device}: {args.fs/1e6:g} MS/s at {args.cf/1e6:g} MHz"


def _json_line(path, obj):
    """--json: one more line"""
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(obj, default=str) + "\n")


def _capture(rp, args, sps=0.0):
    """The source `rpps survey`, `profile` and `rx` read from a file, and what it took it to be, in words"""
    if args.file is None:
        raise ValueError("a capture file or --device, one of them")
    name = str(args.file)
    if name.endswith((".sigmf-meta", ".sigmf-data", ".sigmf")):
        src = rp.source.SigMF(name, sps=sps)
        return src, f"{name}: SigMF, {src.Fs/1e6:g} MS/s at {src.cf/1e6:g} MHz, {src.datatype} (its metadata)"
    if args.fs is None:
        raise ValueError(f"{name}: give --fs (only a SigMF recording says its own sample rate)")
    if name.endswith(".npy"):
        import numpy as np
        src = rp.source.Memory(np.load(name), Fs=args.fs, cf=args.cf, sps=sps)
        return src, f"{name}: {len(src.samples)} {src.samples.dtype} samples, {args.fs/1e6:g} MS/s (--fs) at {args.cf/1e6:g} MHz"
    return (rp.source.File(args.fmt, name, Fs=args.fs, cf=args.cf, sps=sps),
            f"{name}: {args.fmt} (--fmt), {args.fs/1e6:g} MS/s (--fs) at {args.cf/1e6:g} MHz (--cf)")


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
    if args.jobs != 1: # (one BLAS thread a worker; before numpy is loaded)
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(v, "1")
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
                            symbols=args.symbols, device=args.gpu)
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
    """Build ahead what a run builds at its start: the config tree as one local file, used by itself from then on, and
    the package's bytecode, so the next runs do not read every definition file or compile a module"""
    import time
    import rpps as rp
    from rpps import _config
    if args.what == "clear":
        print(f"Removed {_config.clear_snapshots()} snapshot(s) from {_config.cache_dir()}")
        return 0
    if args.what == "status":
        st = _config.snapshot_status()
        if not st["exists"]:
            print(f"No snapshot of these config directories ({st['file']}): python -m rpps cache builds it")
            return 1
        used = "used" if os.environ.get("RPPS_CONFIG_CACHE", "disk") == "disk" else "NOT used (RPPS_CONFIG_CACHE)"
        print(f"{st['file']}: {st['files']} definition files, {st['bytes']/1e6:.2f} MB, built {st['age']/3600:.1f} h ago, {used}")
        for what in ("changed", "added", "removed"):
            if st[what]:
                print(f"  {what} since: {len(st[what])} (e.g. {st[what][0]})")
        stale = any(st[w] for w in ("changed", "added", "removed"))
        print("  stale: the next run builds it again" if stale else "  up to date")
        return 1 if stale else 0
    t = time.perf_counter()
    f, n = _config.snapshot(rebuild=True)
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
    print("Used from now on (python -m rpps cache status / clear)")
    return 0


def cmd_optimize(args):
    """Measure this machine and keep the tuning values that suit it; they apply by themselves from then on"""
    import time
    from rpps import _optimized
    if args.what == "clear":
        print(f"Removed {_optimized.path()}" if _optimized.clear() else "Nothing to remove")
        return 0
    if args.what == "status":
        obj = _optimized.load()
        if obj is None:
            print(f"Not optimized ({_optimized.path()}" + (" is for another machine or version)"
                  if _optimized.path().exists() else " does not exist)") + ": python -m rpps optimize")
            return 1
        print(f"{_optimized.path()}, measured {obj.get('when', '?')}: "
              + ("applied" if _optimized.enabled() else "NOT applied (RPPS_OPTIMIZE=off)"))
        print(f"  GPU: {obj.get('adapter') or 'none'}")
        from rpps._optimize import NEVER
        for key, value in obj.get("settings", {}).items():
            print(f"  {key.replace('rpps.', '').replace('.settings', '')}: "
                  f"{'never' if value == NEVER else value} (default {obj['defaults'].get(key)})")
        for s in obj.get("storage", []):
            print(f"  storage {s['directory']}: writes {s['write']} MB/s, reads {s['read']} MB/s")
        return 0
    from rpps import _optimize
    old = _optimized.load() or {}
    off, os.environ["RPPS_OPTIMIZE"] = os.environ.get("RPPS_OPTIMIZE"), "off" # (measure against the defaults)
    try:
        obj = {k: v for k, v in old.items() if k not in ("version", "machine")}
        if args.what in (None, "compute"):
            obj.update(_optimize.compute())
        if args.what in (None, "storage"):
            obj["storage"] = [_optimize.storage(args.path or ".")]
    finally:
        os.environ.pop("RPPS_OPTIMIZE") if off is None else os.environ.__setitem__("RPPS_OPTIMIZE", off)
    obj["when"] = time.strftime("%Y-%m-%d %H:%M")
    print(f"Saved to {_optimized.save(obj)}; applied from now on (python -m rpps optimize status / clear)")
    return 0


def parser():
    """The command line's argparse parser"""
    parser = argparse.ArgumentParser(prog="rpps", description="RF Parameter Processor Suite")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ls = sub.add_parser("ls", help="list the definitions there are, by resource")
    p_ls.add_argument("category", nargs="*", choices=list(CATEGORIES), help="limit output to these categories (default: all)")
    p_ls.add_argument("--tag", help="only the definitions with this tag (a standard or system: dvb-s2, ccsds, ...), across every resource")
    p_ls.add_argument("--path", help="only the definitions of this config path (its name; builtin: the shipped ones)")
    p_ls.add_argument("--tags", action="store_true", help="list the tags and how many definitions carry each")
    p_ls.add_argument("--all", action="store_true", help="also the abstract parents other definitions extend")
    p_ls.add_argument("--blind", action="store_true",
                      help="only what the blind tools (survey, identify, solve) try: no examples, only the selected tags ($RPPS_SELECT_TAGS)")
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
    p_rx.add_argument("file", nargs="?", help="capture: raw samples, .npy, or a SigMF recording (or --device)")
    p_rx.add_argument("--device", help="receive from a radio instead: a pysdrlib driver or target (hackrf, hackrf@SERIAL)")
    p_rx.add_argument("--gain", type=float, default=None, help="--device: receive gain, a fraction 0-1 of its range")
    p_rx.add_argument("--fs", type=float, help="sample rate [Hz] (a SigMF recording says its own)")
    p_rx.add_argument("--fmt", default="cf32", help="sample format (default: cf32)")
    p_rx.add_argument("--cf", type=float, default=0.0, help="centre frequency [Hz]")
    p_rx.add_argument("--sps", type=float, default=0.0, help="samples per symbol (default: the profile's sps parameter)")
    p_rx.add_argument("--block", type=int, default=1 << 16, help="samples per block (default: 65536)")
    p_rx.add_argument("--param", action="append", default=[], metavar="NAME=VALUE", help="a profile parameter (repeatable)")
    p_rx.add_argument("--sync", action="append", default=[], metavar="KIND=METHOD", help="a sync method, e.g. timing=known (repeatable)")
    p_rx.add_argument("--out", help="write the bits out as bytes here")
    p_rx.add_argument("--branch", help="a profile that branches: the branch whose bits go out (default: the last)")
    p_rx.add_argument("--status", action="store_true", help="on stderr as it goes: samples read, messages, failed checks, "
                      "drops")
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
    _options(p_rx)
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
    p_tx.add_argument("--status", action="store_true", help="on stderr as it goes: bytes and packets in, samples out")
    _options(p_tx)
    p_tx.set_defaults(fn=cmd_tx)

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

    p_id = sub.add_parser("identify", help="which code timed, carrier-corrected symbols carry")
    p_id.add_argument("file", help="a .npy of complex symbols")
    p_id.add_argument("--mod", default="qpsk", help="their constellation (default: qpsk)")
    p_id.add_argument("--baud", type=float, help="the symbol rate, when known")
    p_id.add_argument("--blind", action="store_true", help="also look for what no definition covers (tens of seconds)")
    p_id.add_argument("--quiet", action="store_true", help="no progress on stderr")
    p_id.add_argument("--json", help="also append what was found as a JSON line here")
    _options(p_id, search=True)
    p_id.set_defaults(fn=cmd_identify)

    p_ws = sub.add_parser("wireshark", help="where RPPS's Wireshark dissector is (rpps rx --pcap-rpps), or install it")
    p_ws.add_argument("--install", nargs="?", const="", metavar="DIR", help="copy it into Wireshark's personal Lua "
                      "plugins folder (or DIR)")
    p_ws.set_defaults(fn=cmd_wireshark)

    p_ca = sub.add_parser("cache", help="build the config snapshot and bytecode ahead, so later runs start faster")
    p_ca.add_argument("what", nargs="?", choices=["build", "status", "clear"], default="build",
                      help="build (default): used from then on; status: is it there and current (exit 1 if not); clear")
    p_ca.add_argument("--no-bytecode", action="store_true", help="only the config snapshot")
    p_ca.set_defaults(fn=cmd_cache)

    p_op = sub.add_parser("optimize", help="measure this machine (CPU, GPUs, storage) and tune RPPS to it")
    p_op.add_argument("what", nargs="?", choices=["compute", "storage", "status", "clear"],
                      help="one part only; status: what is applied; clear: remove it (default: measure everything)")
    p_op.add_argument("--path", help="storage: the directory to measure (default: here)")
    p_op.set_defaults(fn=cmd_optimize)

    p_fmt = sub.add_parser("fmt", help="rewrite config json files in one style")
    p_fmt.add_argument("dir", nargs="?", help="config directory (default: the shipped config)")
    p_fmt.add_argument("--check", action="store_true", help="only list files that would change, exit 1 if any")
    p_fmt.set_defaults(fn=cmd_fmt)

    p_gen = sub.add_parser("gen-ldpc", help="generate DVB-S2 LDPC config files from dvb_s2_tables.hh")
    p_gen.add_argument("tables", help="path to xdsopl/LDPC dvb_s2_tables.hh")
    p_gen.add_argument("ids", nargs="*", help="table ids, e.g. B5 B7 (default: B5 B7)")
    p_gen.add_argument("--out", help="output directory (default: the shipped config/fec/block/ldpc)")
    p_gen.set_defaults(fn=cmd_gen_ldpc)
    return parser


def main(argv=None):
    args = parser().parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
