"""extcap: RPPS as a Wireshark capture interface (`rpps extcap`)

Wireshark runs each program in its extcap folder (`rpps extcap --install` puts one there) to list interfaces, say their
link types and options, and to capture: the program writes pcap or pcapng into a FIFO (a named pipe on Windows) it
names. Here that is `rpps rx --pcap` (interface `rpps`: a profile) or `rpps monitor --pcap` (interface `rpps-monitor`:
every signal of a capture or radio) with the options of Wireshark's dialog, so every packet decoded shows up live, each
(profile, kind) an interface of its own. The spectrum of what is received is recorded too, for Wireshark's live spectrum window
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
import warnings
from pathlib import Path

INTERFACE, MONITOR = "rpps", "rpps-monitor"
USER0 = 147 # (what the capture's link type says before its first packet: pcapng names each interface's own)
NAME = "rpps_extcap"

# (option, display, type, tooltip, tab): the dialog, in this order, a tab a group; the monitor takes no profile, kinds or parameters
ARGS = [
    ("profile", "Profile", "selector", "The signal's profile: what is received and decoded", "Signal"),
    ("file", "Capture file", "fileselect", "Raw samples, .npy or a SigMF recording (or a radio below)", "Source"),
    ("server", "Radio servers", "string", "pysdrlib servers to look for radios on (192.168.1.10 or tcp://192.168.1.10:5555), comma separated; this machine's are always listed", "Source"),
    ("radio", "Radio", "selector", "The radios found here and on the servers (the refresh button beside it looks again), instead of a capture file", "Source"),
    ("device", "Radio (by name)", "string", "Instead of the list: a driver (hackrf, hackrf@SERIAL), a radio on a pysdrlib server (192.168.1.10/b210) or raw I/Q from the network (tcpiq://host:port, udpiq://:port)", "Source"),
    ("fs", "Sample rate [Hz]", "string", "As 2.4M; a SigMF recording says its own", "Tuning"),
    ("cf", "Centre frequency [Hz]", "string", "As 433.92M", "Tuning"),
    ("gain", "Gain", "string", "A fraction 0-1 of the radio's range, decibels (30dB) or auto", "Tuning"),
    ("kinds", "Message kinds", "string", "Only these, comma separated (default: all)", "Signal"),
    ("params", "Profile parameters", "string", "NAME=VALUE, comma separated", "Signal"),
    ("spectrum", "Record the spectrum", "boolean", "The interface rpps:sweep, a spectrum for Wireshark's Tools > RPPS live spectrum", "Display"),
]
RX_ONLY = {"profile", "kinds", "params"}

def dialog(interface):
    """The options a dialog of this interface shows, in order"""
    return [a for a in ARGS if interface != MONITOR or a[0] not in RX_ONLY]

def config(interface=INTERFACE):
    for i, (name, display, kind, tip, tab) in enumerate(dialog(interface)):
        print(f"arg {{number={i}}}{{call=--{name}}}{{display={display}}}{{type={kind}}}{{tooltip={tip}}}"
              + ("{required=true}" if name == "profile" else "") + ("{default=true}" if kind == "boolean" else "")
              + ("{mustexist=true}" if kind == "fileselect" else "") + ("{reload=true}{placeholder=Find radios}" if name == "radio" else "") + f"{{group={tab}}}")
        if name == "radio":
            radio_values(i)
        if name == "profile":
            import rpps as rp
            for group, names in sorted(rp._config.ls("profile").items()):
                for n in names:
                    p = f"{group}/{n}" if group else n
                    print(f"value {{arg={i}}}{{value={p}}}{{display={p}}}")

def radios(servers=""):
    """[(target, label)] of the radios here and on `servers` (comma separated), attached ones first. The vendor libraries write
    to the process's own stderr, which Wireshark shows as an error: it is kept out. A server that does not answer is skipped"""
    import tempfile
    names = [x.strip() for x in (servers or "").split(",") if x.strip()]
    err = os.dup(2)
    found = []
    try:
        with tempfile.TemporaryFile() as quiet:
            os.dup2(quiet.fileno(), 2)
            try:
                import pysdrlib
                found = pysdrlib.discover(servers=names or None, timeout=3.0)
            except Exception: # (pysdrlib or its transport missing: no list, the radio can still be typed)
                found = []
            finally:
                os.dup2(err, 2)
    finally:
        os.close(err)
    found = sorted(found, key=lambda r: r.state != "attached")
    return [(r.target, f"{r.label} [{r.state}]") for r in found]

def radio_values(number, servers=""):
    """The radio selector's values: none (a capture file or the name below), then each radio found"""
    print(f"value {{arg={number}}}{{value=}}{{display=(none)}}{{default=true}}")
    for target, label in radios(servers):
        print(f"value {{arg={number}}}{{value={target}}}{{display={label}}}")

def capture_argv(a):
    """The `rpps rx` (or `rpps monitor`) command line of what Wireshark's dialog asked: ValueError: it asks for nothing
    to receive"""
    monitor = a.extcap_interface == MONITOR
    if not monitor and not a.profile:
        raise ValueError("choose a profile")
    a.device = (a.device or a.radio or "").strip() # (the name typed wins over the list)
    if bool(a.file) == bool(a.device):
        what = f" (the dialog has the file {a.file} and the radio {a.device}: Wireshark keeps what was last set, clear one)" if a.file and a.device else ""
        raise ValueError("a capture file or a radio, one of them" + what)
    if re.fullmatch(r"(tcp|ws|udp)://[^/]*/?", a.device): # (a pysdrlib server's address: it needs the radio on it named)
        raise ValueError(f"{a.device} is a pysdrlib server, not a radio: choose one from the Radio list (set Radio servers, "
                         "then refresh), or name it as 192.168.1.10/b210")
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
    os.environ.setdefault("PYTHONWARNINGS", "ignore") # (workers it starts inherit it: their warnings are not Wireshark's errors)
    from . import parser as cli_parser
    args = cli_parser().parse_args(argv)
    if a.spectrum:
        from .extcap_spectrum import Spectrum
        args.on_block = Spectrum(wall=bool(a.device))
        args.on_log = args.on_block.log # (the monitor's events: a signal appeared, was identified or not, is received...)
    was = signal.signal(signal.SIGTERM, signal.default_int_handler) # (Wireshark stops a capture with it: what rx does on ^C)
    said, rc = io.StringIO(), 1
    try: # (Wireshark shows anything on stderr as an error: the summaries and numpy's warnings stay unsaid unless it failed)
        with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(said), warnings.catch_warnings():
            warnings.simplefilter("ignore")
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
    for name, _, kind, *_ in ARGS:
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
    elif args.config and args.extcap_reload_option == "radio":
        radio_values(next(i for i, (n, *_) in enumerate(dialog(args.extcap_interface)) if n == "radio"), args.server)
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
