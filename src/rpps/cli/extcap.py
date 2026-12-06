"""extcap: RPPS as a Wireshark capture interface (`rpps extcap`)

Wireshark runs each program in its extcap folder (`rpps extcap --install` puts one there) to list interfaces, say their
link types and options, and to capture: the program writes pcap or pcapng into a FIFO (a named pipe on Windows) it
names. Here that is `rpps rx --pcap` (interface `rpps`: a profile) or `rpps monitor --pcap` (interface `rpps-monitor`:
every signal of a capture or radio) with the options of Wireshark's dialog, so every packet decoded shows up live, each
(profile, kind) an interface of its own. The spectrum of what is received is recorded too, for Wireshark's I/O Graph
(extcap_spectrum).

Wireshark calls the program on every start and refresh: the listing calls answer at once. The protocol:
https://www.wireshark.org/docs/wsdg_html_chunked/ChCaptureExtcap.html
"""
import argparse
import contextlib
import io
import os
import re
import signal
import sys
from pathlib import Path

INTERFACE, MONITOR = "rpps", "rpps-monitor"
USER0 = 147 # (what the capture's link type says before its first packet: pcapng names each interface's own)
NAME = "rpps_extcap"

# (option, display, type, tooltip): the dialog, in this order; the monitor takes no profile, kinds or parameters
ARGS = [
    ("profile", "Profile", "selector", "The signal's profile: what is received and decoded"),
    ("file", "Capture file", "fileselect", "Raw samples, .npy or a SigMF recording (or a radio below)"),
    ("device", "Radio", "string", "Instead of a file: a driver (hackrf, hackrf@SERIAL), a radio on a pysdrlib server (10.0.10.35/b210) or raw I/Q over TCP (tcpiq://host:port)"),
    ("fs", "Sample rate [Hz]", "string", "As 2.4M; a SigMF recording says its own"),
    ("cf", "Centre frequency [Hz]", "string", "As 433.92M"),
    ("gain", "Gain", "string", "A fraction 0-1 of the radio's range, decibels (30dB) or auto"),
    ("kinds", "Message kinds", "string", "Only these, comma separated (default: all)"),
    ("params", "Profile parameters", "string", "NAME=VALUE, comma separated"),
    ("spectrum", "Record the spectrum", "boolean", "The interfaces rpps:spectrum and rpps:sweep, for an I/O Graph"),
]
RX_ONLY = {"profile", "kinds", "params"}

def dialog(interface):
    """The options a dialog of this interface shows, in order"""
    return [a for a in ARGS if interface != MONITOR or a[0] not in RX_ONLY]

def config(interface=INTERFACE):
    for i, (name, display, kind, tip) in enumerate(dialog(interface)):
        print(f"arg {{number={i}}}{{call=--{name}}}{{display={display}}}{{type={kind}}}{{tooltip={tip}}}"
              + ("{required=true}" if name == "profile" else "") + ("{default=true}" if kind == "boolean" else "")
              + ("{mustexist=true}" if kind == "fileselect" else ""))
        if name == "profile":
            import rpps as rp
            for group, names in sorted(rp._config.ls("profile").items()):
                for n in names:
                    p = f"{group}/{n}" if group else n
                    print(f"value {{arg={i}}}{{value={p}}}{{display={p}}}")

def capture_argv(a):
    """The `rpps rx` (or `rpps monitor`) command line of what Wireshark's dialog asked: ValueError: it asks for nothing
    to receive"""
    monitor = a.extcap_interface == MONITOR
    if not monitor and not a.profile:
        raise ValueError("choose a profile")
    if bool(a.file) == bool(a.device):
        raise ValueError("a capture file or a radio, one of them")
    if a.device and re.fullmatch(r"(tcp|ws|udp)://[^/]+", a.device.strip()): # (a pysdrlib server's address, not a radio on it)
        host = a.device.strip().split("://", 1)[1].split(":")[0]
        raise ValueError(f"{a.device} is a pysdrlib server: name the radio on it, as {host}/b210 "
                         f"(python -m pysdrlib client {a.device} list says which it hosts), or tcpiq://host:port for raw I/Q")
    argv = ["monitor", *([a.file] if a.file else ["--device", a.device]), "--out", _folder()] if monitor else \
           ["rx", a.profile, *([a.file] if a.file else ["--device", a.device])]
    for flag, value in (("--fs", a.fs), ("--cf", a.cf), ("--gain", a.gain), ("--kinds", a.kinds)):
        if value and not (monitor and flag == "--kinds"):
            argv += [flag, value]
    for kv in filter(None, (a.params or "").split(",")) if not monitor else ():
        argv += ["--param", kv.strip()]
    return argv + (["--pcap-clock", "wall"] if a.device else []) + ["--pcap", a.fifo] # (a radio's packets are stamped when they come)

def _folder():
    import tempfile
    return tempfile.mkdtemp(prefix="rpps_monitor_") # (monitor keeps signals.json and a folder a signal)

def capture(a):
    try:
        argv = capture_argv(a)
    except ValueError as e:
        print(f"rpps extcap: {e}", file=sys.stderr)
        return 1
    from . import parser as cli_parser
    args = cli_parser().parse_args(argv)
    if a.spectrum:
        from .extcap_spectrum import Spectrum
        args.on_block = Spectrum(wall=bool(a.device))
    was = signal.signal(signal.SIGTERM, signal.default_int_handler) # (Wireshark stops a capture with it: what rx does on ^C)
    said, rc = io.StringIO(), 1
    try: # (Wireshark shows anything on stderr as an error: the summaries stay unsaid unless it failed)
        with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(said):
            rc = args.fn(args) or 0
    finally:
        signal.signal(signal.SIGTERM, was)
        if rc not in (0, 130):
            sys.stderr.write(said.getvalue())
    return rc

def parser():
    p = argparse.ArgumentParser(add_help=False)
    for flag in ("interfaces", "dlts", "config"):
        p.add_argument(f"--extcap-{flag}", action="store_true", dest=flag)
    p.add_argument("--capture", action="store_true")
    for flag in ("interface", "version", "capture-filter", "control-in", "control-out", "reload-option"):
        p.add_argument(f"--extcap-{flag}")
    p.add_argument("--fifo")
    for name, _, kind, _ in ARGS:
        if kind == "boolean": # (Wireshark: --spectrum true|false, or the bare flag)
            p.add_argument(f"--{name}", nargs="?", const=True, default=True, type=lambda s: str(s).lower() not in ("false", "0"))
        else:
            p.add_argument(f"--{name}")
    return p

def cmd_extcap(args):
    if args.install is not None:
        return install(args.install)
    if args.interfaces:
        print("extcap {version=1.0}{display=RPPS}")
        print(f"interface {{value={INTERFACE}}}{{display=RPPS: a profile's packets}}")
        print(f"interface {{value={MONITOR}}}{{display=RPPS monitor: every signal of a capture or radio}}")
    elif args.dlts:
        print(f"dlt {{number={USER0}}}{{name=USER0}}{{display=RPPS packets}}")
    elif args.config:
        config(args.extcap_interface)
    elif args.capture:
        if not args.fifo:
            print("rpps extcap: --capture needs --fifo", file=sys.stderr)
            return 1
        return capture(args)
    elif not args.extcap_reload_option:
        print("rpps extcap is run by Wireshark: `rpps extcap --install` puts it in Wireshark's extcap folder", file=sys.stderr)
        return 1
    return 0

def shim():
    """(file name, text): a program that runs `rpps extcap` with this Python, for Wireshark's environment has none of ours"""
    if sys.platform == "win32":
        return f"{NAME}.bat", f'@echo off\r\n"{sys.executable}" -m rpps extcap %*\r\n'
    return NAME, f'#!/bin/sh\nexec "{sys.executable}" -m rpps extcap "$@"\n'

def install(where):
    """Write the program Wireshark runs into its extcap folder (`where`, or its personal one)"""
    name, text = shim()
    d = Path(where) if where else (Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "Wireshark" / "extcap"
                                   if sys.platform == "win32" else Path.home() / ".local" / "lib" / "wireshark" / "extcap")
    d.mkdir(parents=True, exist_ok=True)
    f = d / name
    f.write_bytes(text.encode()) # (bytes: a .bat's CRLF stays one)
    f.chmod(0o755)
    print(f"wrote {f}: restart Wireshark or Capture > Refresh Interfaces, then choose \"RPPS\"")
    return 0

def add_extcap(sub):
    p = sub.add_parser("extcap", parents=[parser()], help="RPPS as a Wireshark capture interface: run by Wireshark, or --install it",
                       description="Wireshark's extcap protocol (--extcap-*, --capture, --fifo, and the options of its dialog); "
                       "run by Wireshark, not by hand. --install is yours.")
    p.add_argument("--install", nargs="?", const="", metavar="DIR", help="write the program Wireshark runs into its personal "
                   "extcap folder (or DIR)")
    p.set_defaults(fn=cmd_extcap)
