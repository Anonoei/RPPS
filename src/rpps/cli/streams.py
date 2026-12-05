"""rx, tx, wireshark: a profile run on samples (rpps.cli)"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from rpps._terminal import RxStatus, TxStatus
from rpps.profile.runner import outputs
from .common import (_params, _configured, _options, _capture, _capture_args, _device, _hz, _time, _count, _size, _rate,
                     _hold, _gain, _units)

def cmd_rx(args):
    """Receive a capture (or a radio, --device) with a profile: the data bits out, as bytes (most significant bit first)
    to --out; --messages: every frame decoded, one JSON line each (rp.profile.Message); --pcap: every frame as a packet of
    its link type (the profile's capture rules), pcapng to a file, a FIFO, "-" (stdout: `| wireshark -k -i -`) or
    pipe:NAME (a Windows named pipe); --tun / --tap: onto a Linux interface

    `rx signals.json` receives every signal of a signals file instead (_rx_signals)"""
    if _is_signals_file(args.profile):
        return _rx_signals(args)
    if args.gpu or args.explain:
        print("rx: --gpu and --explain are for a signals file", file=sys.stderr)
        return 1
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
    try:
        src = _device(rp, args, sps=sps) if args.device else _capture(rp, args, sps=sps)[0]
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
            try: # (a profile that branches: one branch's output; bursts or a detect's windows: one each)
                blocks = outputs(out, args.branch)
            except KeyError:
                raise SystemExit(f"{args.profile} has no branch {args.branch!r}") from None
            for o in blocks:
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

def _is_signals_file(name):
    """Whether rx's first argument is a signals file, not a profile"""
    if not name.endswith(".json"):
        return False
    try:
        return "rpps_signals" in json.loads(Path(name).read_text())
    except (OSError, ValueError, TypeError):
        return False

# What `rx signals.json` takes: the file says what each signal's receiver is
ONE_PROFILE = ("sps", "param", "sync", "branch", "messages", "kinds", "pcap_rpps", "tun", "tap")

def _rx_signals(args):
    """Receive every signal of a signals file (rp.analysis.SignalFile) at once, each a process (rp.profile.Receiver):
    --out: a folder per signal (bits.bin, messages.jsonl) and status.jsonl; --pcap: one capture, an interface per signal
    and kind. The file is read again when it changes: a signal added, or whose "demod" changed, starts there; one gone or
    skipped stops. The source is the file's, unless a capture or --device is given.
    A signal memory has no room for waits (a capture is then read again for it); when memory is nearly gone the least
    by priority stops."""
    import time
    import rpps as rp
    given = [d for d in ONE_PROFILE if getattr(args, d) not in (None, False, [], 0.0)]
    if given:
        print(f"rx: {', '.join('--' + d.replace('_', '-') for d in given)} not with a signals file", file=sys.stderr)
        return 1
    if args.explain:
        return _explain(rp, args)
    if not args.out and not args.pcap:
        print("rx: give --out DIR or --pcap (else nothing comes of it)", file=sys.stderr)
        return 1
    path = Path(args.profile)
    try:
        _configured(rp, args)
        f = rp.analysis.SignalFile.load(path)
        for d in f.config:
            rp.add_config_path(path.parent/d)
        src, live = _signals_source(rp, args, f)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    from rpps.analysis.monitor.tracks import ranked
    out = None if not args.out else Path(args.out)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    log = None if out is None else open(out/"status.jsonl", "w")
    sink = rp.source.PcapSink(args.pcap, clock=args.pcap_clock) if args.pcap else None
    say = lambda line: print(line, file=sys.stderr, flush=True)
    rx = rp.profile.Receiver(src.Fs, cf=src.cf, out=out, packets=sink is not None, drop=live, gpu=args.gpu)
    running, names, silent, said, waiting, done = {}, {}, set(), set(), set(), set()
    wanted = f # (the file as last read: what waits for memory is tried again from it)

    def note(event, key=None, **more):
        if log is not None:
            log.write(json.dumps({"event": event, "id": key, "time": rx.position/rx.Fs, **more}, default=str) + "\n")
            log.flush()

    def packets(found):
        for key, some in found:
            sink.write(some, interface=names[key])

    def follow(f):
        """Add and remove signals until what runs is what the file says"""
        want = {s["id"]: f.demod(s) for s in f.signals if f.demod(s) is not None}
        for key in [k for k in running if want.get(k) != running[k]]:
            found = rx.remove(key)
            if sink is not None:
                packets(found)
            note("removed", key, **rx.status[key])
            say(f"- {names[key]}: " + _counts(rx.status[key]))
            del running[key]
        for key, demod in want.items():
            if key not in running and key not in done:
                if not rx.holds(demod):
                    if key not in waiting:
                        waiting.add(key)
                        note("waiting", key, why="memory")
                        say(f"  {key}: waiting, the memory free holds no more")
                    continue
                waiting.discard(key)
                rx.add(key, demod)
                running[key] = demod
                names[key] = f"{key} {_units().format((src.cf + demod['offset']), 'Hz', precision=4, prefix='M')} {demod['profile']}"
                note("added", key, **rx.status[key])
                say(f"+ {names[key]}{_where(rx.status[key])}")
        for s in f.signals:
            if f.demod(s) is None and not s.get("skip") and s["id"] not in silent:
                silent.add(s["id"])
                note("no profile", s["id"], offset=s["offset"])
                say(f"  {s['id']}: no profile, not received")

    def failures():
        for key, st in rx.status.items():
            if st["state"] == "failed" and key not in said:
                said.add(key)
                note("failed", key, **st)
                say(f"! {names[key]}: {st['why']}")

    def stop(key, event):
        found = rx.remove(key)
        if sink is not None:
            packets(found)
        note(event, key, **rx.status[key])
        say(f"- {names[key]}: " + _counts(rx.status[key]))
        del running[key]

    def spare():
        """Memory nearly gone: the signal that matters least stops, and waits"""
        if rx.short():
            entries = {s["id"]: s for s in wanted.signals}
            key = ranked(running, entries.get)[-1]
            stop(key, "pruned")
            waiting.add(key)
            say(f"  {key}: waiting, the memory free holds no more")

    stamp, reported, stopped = path.stat().st_mtime_ns, time.monotonic(), False
    t0, earlier = time.monotonic(), 0 # (samples of the passes before this one)

    def receive(src):
        nonlocal wanted, stamp, reported
        for block in src(args.block):
            found = rx.feed(block.data, start=block.meta.pos)
            if sink is not None:
                packets(found)
            failures()
            if (new := path.stat().st_mtime_ns) != stamp:
                stamp = new
                try:
                    wanted = rp.analysis.SignalFile.load(path)
                    follow(wanted)
                except ValueError as e: # (being edited: keep on with what runs)
                    say(f"rx: {e}")
            now = time.monotonic()
            if now - reported >= 1.0:
                reported = now
                spare()
                if waiting:
                    follow(wanted)
                for key in running:
                    note("status", key, **rx.status[key])
                    if args.status:
                        say(f"  {names[key]}: " + _counts(rx.status[key]))

    try:
        try:
            follow(f)
        except ValueError as e: # (--gpu require, and a signal that can't be)
            rx.close()
            say(f"rx: {e}")
            return 1
        receive(src)
        while waiting and not live and args.file != "-": # (a capture is read again for those memory had no room for)
            for key in list(running):
                done.add(key)
                stop(key, "end")
            waiting.clear()
            earlier += rx.position
            rx.position = 0
            say("rx: reading the capture again for those that waited")
            follow(wanted)
            if not running:
                break
            receive(_signals_source(rp, args, f)[0])
    except KeyboardInterrupt:
        stopped = True
    except BrokenPipeError:
        say("rx: the packet reader closed its end")
    finally:
        found = rx.close()
        if sink is not None:
            try:
                packets(found)
                sink.close()
            except BrokenPipeError:
                pass
        failures()
        for key in running:
            note("end", key, **rx.status[key])
        if log is not None:
            log.close()
    for key in running:
        say(f"{names[key]}: " + _counts(rx.status[key]))
    air, took = (earlier + rx.position)/rx.Fs, time.monotonic() - t0
    say(f"{air:.3g} s of samples in {took:.3g} s ({air/max(took, 1e-9):.2g}x real time)")
    return 130 if stopped and not live else 0

def _explain(rp, args):
    """`rx signals.json --explain`: where each signal would run, and why"""
    from rpps.profile.group import explain
    path = Path(args.profile)
    try:
        _configured(rp, args)
        f = rp.analysis.SignalFile.load(path)
        for d in f.config:
            rp.add_config_path(path.parent/d)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    Fs = args.fs or f.source["Fs"]
    cf = args.cf or f.source["cf"]
    demods = {s["id"]: d for s in f.signals if (d := f.demod(s)) is not None}
    for key, (group, why) in explain(demods, Fs, cf=cf).items():
        d = demods[key]
        where = f"GPU group {group}" if group is not None else f"host: {why}"
        print(f"{key} {_units().format(((cf or 0.0) + d.get('offset', 0.0)), 'Hz', precision=4, prefix='M')} {d['profile']}: {where}")
    for s in f.signals:
        if f.demod(s) is None:
            print(f"{s['id']}: not received ({'skipped' if s.get('skip') else 'no profile'})")
    return 0

def _where(st):
    """Where a signal runs, in words, when a GPU was asked for"""
    if "gpu" in st:
        return f" (GPU group {st['gpu']})"
    return f" (host: {st['host']})" if "host" in st else ""

def _gpu_option(p):
    p.add_argument("--gpu", nargs="?", const=True, default=False, choices=("require",),
                   help="signals file: receive signals of one profile together on a GPU where they can be; require: "
                   "refuse any that can't")

def _counts(st):
    """A signal's status in words"""
    if st["state"] == "failed":
        return f"failed: {st['why']}"
    text = f"{st.get('messages', 0)} messages ({st.get('failed', 0)} failed), {st.get('bits', 0)} bits"
    if st.get("dropped"):
        text += f", {st['dropped']} samples dropped"
    return text

def _summary(f):
    """A signals file's channels in words: those with a profile a line each, the others counted"""
    cf = f.source["cf"]
    lines, unnamed = [], 0
    for c in f.summary():
        if c["profile"] is None:
            unnamed += 1
            continue
        got = c["received"]
        ids = ", ".join(map(str, c["ids"][:6])) + (", ..." if len(c["ids"]) > 6 else "")
        lines.append(f"{_units().format((cf + c['offset']), 'Hz', precision=4, prefix='M')} {c['profile']}: " +
                     _counts({"state": "done", **got}) + f" (signal{'s' if len(c['ids']) > 1 else ''} {ids})")
    if unnamed:
        lines.append(f"{unnamed} channel{'s' if unnamed > 1 else ''} not identified")
    return lines

def _signals_source(rp, args, f):
    """(the samples of `rx signals.json`, whether they come from a radio): the capture or --device given, else the file's"""
    from pysdrlib.file.sigmf import is_sigmf
    s = f.source
    if args.file is None and args.device is None:
        args.file = None if s.get("file") is None else str(f.file)
        args.device = s.get("device")
        args.gain = s.get("gain") if args.gain is None else args.gain
    for name, key in (("fs", "Fs"), ("cf", "cf"), ("fmt", "format")):
        if getattr(args, name) in (None, 0.0) and not (name == "fs" and is_sigmf(str(args.file or ""))):
            setattr(args, name, s.get(key) if s.get(key) is not None else getattr(args, name))
    if args.device is not None:
        if args.file is not None:
            raise ValueError("a capture file or --device, one of them")
        return _device(rp, args), True
    return _capture(rp, args)[0], False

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

def cmd_record(args):
    """A radio's samples into a file, as it delivers them (pysdrlib.record): any radio --device names, a server's too"""
    from rpps.source import formats, open_device, split_gain
    pysdrlib = formats.pysdrlib()
    from pysdrlib import status, units
    err = pysdrlib.err
    if args.samples is None and args.seconds is None and not args.until_stopped:
        raise SystemExit("record: --seconds, --samples or --until-stopped")
    fraction, db = split_gain(args.gain)
    gain = "auto" if args.gain == "auto" else fraction
    try:
        sdr, open_args, opened = open_device(args.device, {})
        try:
            if not sdr.state["open"]:
                sdr.open(**open_args)
                opened = True
            sdr.initialize(cf=args.cf, Fs=args.fs)
            said = lambda r: (f"{status.short(r.samples, 'S')}, {r.elapsed:.1f} s, {status.short(r.lost, 'S')} lost, "
                              f"{r.clipped} clipped")
            now = [None]
            def progress(r):
                now[0] = r
            with status.Status(lambda: said(now[0]) if now[0] else "starting", show=args.status) as line:
                try:
                    out = pysdrlib.record(sdr, args.out, args.fmt, samples=args.samples, seconds=args.seconds, gain=gain,
                                          gain_db=db, description=args.description,
                                          progress=lambda r: progress(r) or line.update())
                except KeyboardInterrupt: # (the file is closed: what was recorded stands)
                    out = now[0]
        finally:
            if opened:
                sdr.close()
    except (OSError, ValueError, err.Timeout, err.Lost, err.NoDevice, err.Busy, err.NotSupported, err.InvalidValue,
            err.RemoteError) as e:
        raise SystemExit(f"record: {args.device}: {e}") from None
    if out is not None:
        print(f"{out.path}: {said(out)}, {units.format(args.fs, 'S/s')} at {units.format(args.cf, 'Hz')}", file=sys.stderr)
    return 0 if out is not None else 130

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
                             hop=[_hz(f) for f in args.hop.split(",")] if args.hop else None, rate_out=args.rate_out,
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
    print(f"{args.out or args.device}: {n_out} samples at {_units().format(enc.Fs, 'Hz')} ({n_in} bytes"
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

def add_rx(sub):
    p_rx = sub.add_parser("rx", help="receive a capture file with a profile, or every signal of a signals file")
    p_rx.add_argument("profile", help="profile, e.g. dvbs2/normal; or a signals file (`rpps identify`'s): --out is then a "
                      "folder, a signal each")
    p_rx.add_argument("file", nargs="?", help="capture: raw samples, .npy, or a SigMF recording (or --device)")
    p_rx.add_argument("--device", help="receive from a radio instead: a pysdrlib driver or target (hackrf, hackrf@SERIAL), "
                      "tcpiq://host:port (a sender of raw I/Q to connect to) or tcpiq://:port (listen for one)")
    p_rx.add_argument("--gain", type=_gain, default=None, help="--device: receive gain, a fraction 0-1 of its range, "
                      "decibels (30dB) or auto")
    p_rx.add_argument("--fs", type=_hz, help="sample rate [Hz] (a SigMF recording says its own)")
    p_rx.add_argument("--fmt", help="sample format of a raw file or a tcpiq:// stream (default: cf32)")
    p_rx.add_argument("--cf", type=_hz, default=0.0, help="centre frequency [Hz]")
    p_rx.add_argument("--sps", type=float, default=0.0, help="samples per symbol (default: the profile's sps parameter)")
    p_rx.add_argument("--block", type=_count, default=1 << 16, help="samples per block (default: 65536)")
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
    _gpu_option(p_rx)
    p_rx.add_argument("--explain", action="store_true", help="signals file: say where each signal would run, and why, "
                      "then stop")
    _options(p_rx)
    p_rx.set_defaults(fn=cmd_rx)

def cmd_monitor(args):
    """Follow a capture or a radio (rp.analysis.Monitor): its signals surveyed as it goes, identified in the background
    and received; --out holds signals.json (edit it as it runs), a folder a signal and status.jsonl"""
    import time
    import rpps as rp
    try:
        _configured(rp, args)
        if (args.file is None) == (args.device is None):
            raise ValueError("a capture file or --device, one of them")
        src = _device(rp, args) if args.device else _capture(rp, args)[0]
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out/"status.jsonl", "w")
    sink = rp.source.PcapSink(args.pcap, clock=args.pcap_clock) if args.pcap else None
    say = lambda line: print(line, file=sys.stderr, flush=True)

    def report(event, key, info):
        log.write(json.dumps({"event": event, "id": key, **info}, default=str) + "\n")
        log.flush()
        name = mon.names.get(key, f"signal {key}") if key is not None else "monitor"
        words = {"appeared": lambda: f"appeared at {_units().format((src.cf + info['offset']), 'Hz', precision=4, prefix='M')}, {info['width']/1e3:.4g} kHz wide",
                 "identified": lambda: info["profile"] or f"not identified ({info['unsolved']})",
                 "receiving": lambda: "receiving" + _where(info), "stopped": lambda: _counts(info), "gone": lambda: "gone",
                 "stalled": lambda: "nothing good lately: identifying again", "waiting": lambda: f"waiting: {info['why']}",
                 "pruned": lambda: f"stopped: {info['why']}",
                 "failed": lambda: f"failed: {info['why']}"}
        say(f"{info['time']:8.2f} s  {name}: " + words[event]()[:100])

    def packets(found):
        for key, some in found:
            sink.write(some, interface=mon.names[key])

    stopped, t0, reported = False, time.monotonic(), time.monotonic()
    identify = {"paths": args.config if args.only else None, "tags": None if not args.tags else args.tags.split(","),
                "blind": args.blind}
    try:
        mon = rp.analysis.Monitor(src.Fs, out, cf=src.cf, live=args.device is not None, jobs=args.jobs,
                                  max_signals=args.max, hold=args.hold, capture=args.capture, stale=args.stale,
                                  packets=sink is not None, report=report, identify=identify, gpu=args.gpu)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    try:
        for block in src(args.block):
            found = mon.feed(block.data, start=block.meta.pos)
            if sink is not None:
                packets(found)
            now = time.monotonic()
            if now - reported >= 1.0:
                reported = now
                for key, st in mon.status.items():
                    log.write(json.dumps({"event": "status", "id": key, "time": mon.position/mon.Fs, **st}, default=str) + "\n")
                    if args.status and st["state"] != "done":
                        say(f"  {mon.names[key]}: " + _counts(st))
    except KeyboardInterrupt:
        stopped = True
    except BrokenPipeError:
        say("monitor: the packet reader closed its end")
    finally:
        found = mon.close()
        if sink is not None:
            try:
                packets(found)
                sink.close()
            except BrokenPipeError:
                pass
        for key, st in mon.status.items():
            log.write(json.dumps({"event": "end", "id": key, "time": mon.position/mon.Fs, **st}, default=str) + "\n")
        log.close()
    for key, st in mon.status.items():
        if st["state"] == "failed":
            say(f"{mon.names[key]}: " + _counts(st))
    for line in _summary(mon.file):
        say(line)
    air, took = mon.position/mon.Fs, time.monotonic() - t0
    say(f"{air:.3g} s of samples in {took:.3g} s ({air/max(took, 1e-9):.2g}x real time)")
    return 130 if stopped and args.device is None else 0

def add_monitor(sub):
    p = sub.add_parser("monitor", help="follow a capture or radio: survey, identify and receive its signals as they come")
    _capture_args(p, radio=True)
    p.add_argument("--out", required=True, help="the folder: signals.json, a folder a signal, status.jsonl")
    p.add_argument("--pcap", metavar="TARGET", help="every frame as a packet, as `rx --pcap`")
    p.add_argument("--pcap-clock", default="message", choices=("message", "wall"), help="as `rx --pcap-clock`")
    p.add_argument("--jobs", type=int, default=2, help="signals identified at once (default: 2)")
    p.add_argument("--max", type=int, help="most signals received at once, the strongest first (default: no limit)")
    p.add_argument("--hold", type=_hold, help="seconds a signal gone stays (default: 2)")
    p.add_argument("--capture", type=_time, help="seconds of a signal it is identified from (default: 1)")
    p.add_argument("--stale", type=_time, help="seconds of nothing good before identifying again, 0: never (default: 10)")
    p.add_argument("--blind", action="store_true", help="also the blind tools where no definition fits (slower)")
    p.add_argument("--block", type=_count, default=1 << 16, help="samples per block (default: 65536)")
    p.add_argument("--status", action="store_true", help="each signal's counts as it goes")
    p.add_argument("--gpu", action="store_true", help="receive signals of one profile together on a GPU where they can be")
    _options(p, search=True)
    p.set_defaults(fn=cmd_monitor)

def add_record(sub):
    p = sub.add_parser("record", help="record a radio's samples into a file (or SigMF)")
    p.add_argument("out", help="the file; a name ending .sigmf records SigMF")
    p.add_argument("--device", required=True, help="a pysdrlib driver or target (hackrf, hackrf@SERIAL, server/hackrf-0)")
    p.add_argument("--fs", type=_hz, required=True, help="sample rate [Hz], as 2.4M")
    p.add_argument("--cf", type=_hz, required=True, help="centre frequency [Hz], as 433.92M")
    p.add_argument("--gain", type=_gain, default=None, help="receive gain, a fraction 0-1 of its range, decibels (30dB) "
                   "or auto (default: the radio's own)")
    p.add_argument("--fmt", help="sample format (default: what the output's extension names, else cf32)")
    p.add_argument("--description", help="what the recording is (SigMF only)")
    p.add_argument("--seconds", type=_time, help="stop after this long")
    p.add_argument("--samples", type=_count, help="stop after this many samples")
    p.add_argument("--until-stopped", action="store_true", help="record until Ctrl-C")
    p.add_argument("--status", action=argparse.BooleanOptionalAction, help="progress on stderr (default: on a terminal)")
    p.set_defaults(fn=cmd_record)

def add_tx(sub):
    p_tx = sub.add_parser("tx", help="transmit data or packets with a profile into a sample file or out of a radio")
    p_tx.add_argument("profile", help="profile, e.g. ble/adv")
    p_tx.add_argument("out", nargs="?", help="sample file to write (or --device)")
    p_tx.add_argument("--device", help="transmit with a radio instead: a pysdrlib driver or target")
    p_tx.add_argument("--cf", type=_hz, default=None, help="--device: transmit frequency [Hz]")
    p_tx.add_argument("--gain", type=_gain, default=None, help="--device: transmit gain, a fraction 0-1 of its range, or "
                      "decibels (30dB)")
    p_tx.add_argument("--rate", type=_rate, required=True, help="rate of the data at the profile's first step (bits or symbols a second)")
    p_tx.add_argument("--fmt", help="sample format (default: what the output's extension names, else cf32)")
    src = p_tx.add_mutually_exclusive_group(required=True)
    src.add_argument("--in", dest="input", help="the data: this file's bytes")
    src.add_argument("--random", type=_size, help="the data: this many random bytes")
    src.add_argument("--from-tun", metavar="NAME[:LINKTYPE]", help="packets the system sends on a Linux TUN interface")
    src.add_argument("--from-tap", metavar="NAME", help="Ethernet frames the system sends on a Linux TAP interface")
    src.add_argument("--from-pcap", metavar="FILE", help="the packets of a pcap or pcapng capture (a FIFO is read as written)")
    p_tx.add_argument("--kind", help="packets: the message kind whose capture rule they follow (default: the profile's one)")
    p_tx.add_argument("--timeout", type=_time, default=None, help="--from-tun/tap: stop after this many seconds with no packet")
    p_tx.add_argument("--seed", type=int, default=0, help="seed of --random")
    p_tx.add_argument("--packet", type=_size, default=0, help="bytes a packet, each sent as a burst of its own")
    p_tx.add_argument("--gap", type=_time, default=None, help="seconds between packets (a burst profile: its gap_s otherwise)")
    p_tx.add_argument("--hop", default="", metavar="F1,F2,...", help="a burst profile: carrier offsets [Hz] cycled burst by burst")
    p_tx.add_argument("--rate-out", type=_hz, default=None, help="a burst profile: output sample rate (the bursts' own otherwise)")
    p_tx.add_argument("--param", action="append", default=[], metavar="NAME=VALUE", help="a profile parameter (repeatable)")
    p_tx.add_argument("--field", action="append", default=[], metavar="[STEP.]NAME=VALUE", help="a header field of every frame (repeatable)")
    p_tx.add_argument("--status", action="store_true", help="on stderr as it goes: bytes and packets in, samples out")
    _options(p_tx)
    p_tx.set_defaults(fn=cmd_tx)

def add_wireshark(sub):
    p_ws = sub.add_parser("wireshark", help="where RPPS's Wireshark dissector is (rpps rx --pcap-rpps), or install it")
    p_ws.add_argument("--install", nargs="?", const="", metavar="DIR", help="copy it into Wireshark's personal Lua "
                      "plugins folder (or DIR)")
    p_ws.set_defaults(fn=cmd_wireshark)
