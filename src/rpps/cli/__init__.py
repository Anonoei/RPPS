"""
RPPS command line interface

    python -m rpps ls [category ...] [--tag dvb-s2] [--tags] [--all]
    python -m rpps steps
    python -m rpps rx <profile> <capture> --fs <Hz> [--out bits.bin] [--messages] [--status]
    python -m rpps tx <profile> <out> --rate <Hz> --in <file> [--status]
    python -m rpps monitor <capture> --fs <Hz> --out out/ [--pcap all.pcapng]
    python -m rpps serve out/
    python -m rpps record <radio> --freq <Hz> --rate <S/s> -t <s> -o <out>
    python -m rpps survey <capture> --fs <Hz> [--watch]
    python -m rpps identify <capture> --fs <Hz> [--table] [--signals 0,3] [--no-blind] [--json out.jsonl]
    python -m rpps identify <symbols.npy> [--mod qpsk] [--blind]
    python -m rpps identify <bits file> [--as bits] [--format bits|bytes|npy]
    python -m rpps syncword <word | bits> [--ber 0.01] [--places 8192] [--burst 4]
    python -m rpps info [--json]
    python -m rpps build
    python -m rpps bench [compute | storage]
    python -m rpps cache [build | status | clear]
    python -m rpps wireshark [--install [dir]]
    python -m rpps extcap [--install [dir]]
    python -m rpps fmt [--check] [dir]
    python -m rpps docs [name] [--copy DIR]

A module a family of commands, each with its arguments (add_<command>): common, definitions, streams, analyze, machine, docs, extcap, serve
(service: its --config file and --install-service).
"""
import argparse
import os
import sys
from .. import _accel, _env
from . import definitions, streams, analyze, machine, docs, extcap, serve, service

def parser():
    """The command line's argparse parser"""
    parser = argparse.ArgumentParser(prog="rpps", description="RF Parameter Processor Suite")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for add in (definitions.add_ls, definitions.add_steps, definitions.add_keys, definitions.add_schema, definitions.add_show,
                definitions.add_check, definitions.add_trace, definitions.add_compare, definitions.add_new, definitions.add_graph, streams.add_rx, streams.add_tx, streams.add_reply, streams.add_monitor, serve.add_serve, streams.add_record, analyze.add_survey, analyze.add_bursts,
                analyze.add_identify, analyze.add_syncword, streams.add_wireshark, extcap.add_extcap, machine.add_info, machine.add_build, machine.add_cache,
                machine.add_bench, definitions.add_fmt, docs.add_docs):
        add(sub)
    return parser

def _one_blas_thread(args):
    """Run the command again with one BLAS thread a process: workers that run at once, each with a thread a core, get in
    each other's way. The library reads the variables when numpy is loaded, which importing this package has done, so a
    new process it is. Nothing where the user set them, or on Windows (no exec; its workers start afresh and read them)"""
    if args.fn is not analyze.cmd_identify or args.jobs == 1 or analyze.kind(args) != "signals":
        return
    chosen = any(v in os.environ for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"))
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    if not chosen and sys.platform != "win32":
        os.execv(sys.executable, [sys.executable] + sys.orig_argv[1:])

def _say_without_kernels(args):
    """One line on stderr where a command that processes samples runs without the compiled kernels: blind identify on
    the Python loops takes long enough to look hung"""
    slow = (analyze.cmd_identify, analyze.cmd_survey, analyze.cmd_bursts, streams.cmd_rx, streams.cmd_monitor)
    if args.fn in slow and _accel.native is None and not _env.get("RPPS_NO_NATIVE"):
        print(f"rpps {args.cmd}: no compiled kernels, so this will be many times slower: build them with `python -m rpps build`", file=sys.stderr)

# Options whose value is a frequency, which may be negative
SIGNED = frozenset({"--freq", "--offset", "--lo-offset", "--hop", "--notch"})

def _signed(argv):
    """argv with a negative value joined to its option: argparse takes `-250k` for an option of its own"""
    out, i = [], 0
    while i < len(argv):
        a, v = argv[i], argv[i + 1] if i + 1 < len(argv) else ""
        if a in SIGNED and v[:1] == "-" and (v[1:2].isdigit() or v[1:2] == "." and v[2:3].isdigit()):
            out.append(f"{a}={v}")
            i += 2
        else:
            out.append(a)
            i += 1
    return out

def main(argv=None):
    typed = list(sys.argv[1:] if argv is None else argv)
    read = typed
    try:
        if typed[:1] == ["serve"] and any(a == "--config" or a.startswith("--config=") for a in typed):
            read = service.expand(typed, parser().parse_args(typed).path is None) # (the file's options go in front of the typed ones)
    except ValueError as e:
        print(f"rpps serve: {e}", file=sys.stderr)
        return 2
    args = parser().parse_args(_signed(read))
    args.typed = typed[1:] # (what follows the command, as typed: `serve --install-service` puts it in the unit, with the --config file by its path)
    if argv is None: # (the command line's own process: a caller's is never replaced)
        _one_blas_thread(args)
        _say_without_kernels(args)
    return args.fn(args) or 0
