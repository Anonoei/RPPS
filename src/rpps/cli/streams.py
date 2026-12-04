"""rx, tx, wireshark: a profile run on samples (rpps.cli)"""
import json
import os
import shutil
import sys
from pathlib import Path
from rpps._terminal import RxStatus, TxStatus
from .common import _params, _configured, _options, _capture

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

def add_rx(sub):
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

def add_tx(sub):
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

def add_wireshark(sub):
    p_ws = sub.add_parser("wireshark", help="where RPPS's Wireshark dissector is (rpps rx --pcap-rpps), or install it")
    p_ws.add_argument("--install", nargs="?", const="", metavar="DIR", help="copy it into Wireshark's personal Lua "
                      "plugins folder (or DIR)")
    p_ws.set_defaults(fn=cmd_wireshark)
