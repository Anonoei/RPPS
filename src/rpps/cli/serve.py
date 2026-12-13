"""rpps serve"""
import sys
from pathlib import Path

from .common import _hz

def cmd_serve(args):
    """Show a monitor's folder, or take a file of samples, symbols or bits apart in the workbench, in a browser (rpps.ui)"""
    from rpps import _config
    from rpps.ui.server import serve
    own = [p for p in _config.roots() if p != _config.PATH_CONFIG]
    if args.allow_tx and args.host not in ("127.0.0.1", "localhost", "::1"):
        print("--allow-tx: the page transmits for whoever reaches it, with no password: only on this machine's own address", file=sys.stderr)
        return 1
    if not args.install_service and (args.user or args.memory_max):
        print("--user and --memory-max go with --install-service", file=sys.stderr)
        return 1
    if args.install_service:
        from . import service
        return service.install(args.typed, args.path)
    from rpps import logger
    try:
        logger.enable(args.log, file=args.log_file)
    except AttributeError:
        print(f"--log {args.log}: one of TRACE, DEBUG, INFO, WARNING, ERROR", file=sys.stderr)
        return 1
    try:
        serve(args.path, host=args.host, port=args.port, format=args.format,
              dest=args.dest or (own[0] if own else Path("my_config")), # (as `rpps new` does)
              work=args.work, kind=args.input, fmt=args.fmt, fs=args.fs, sps=args.sps, allow_tx=args.allow_tx)
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError, ImportError) as e:
        print(e, file=sys.stderr)
        return 1
    return 0

def add_serve(sub):
    p = sub.add_parser("serve", help="in a browser: a monitor's folder, or a file of samples, symbols or bits to take "
                       "apart (experimental)")
    p.add_argument("path", nargs="?", help="a folder `rpps monitor --out` writes, or a file for the workbench "
                   "(default: open one in the page)")
    p.add_argument("--as", dest="input", choices=("samples", "symbols", "bits"), help="what the file holds (default: as "
                   "`rpps identify` reads it: SigMF, a sample format's name, --fs or --fmt are samples, a complex .npy "
                   "symbols, else bits)")
    p.add_argument("--fmt", help="a raw file's sample format (default: what its name says, else cf32)")
    p.add_argument("--fs", type=_hz, help="its sample rate [Hz], as 2.4M (symbols: their rate); can be changed in the page")
    p.add_argument("--sps", type=float, help="samples a symbol (a search of samples finds it)")
    p.add_argument("--format", choices=("bits", "bytes", "npy"), help="bits: one a byte, packed, or .npy (default: by what it holds)")
    p.add_argument("--dest", help="where the workbench saves profiles: a config directory (default: the first of "
                   "$RPPS_CONFIG, else my_config)")
    p.add_argument("--work", default="rpps_work", help="where the page keeps the recordings it makes and the monitor "
                   "runs it starts (default: rpps_work)")
    p.add_argument("--host", default="127.0.0.1", help="the address to listen on (default: this machine only; 0.0.0.0: "
                   "all, to anyone on the network)")
    p.add_argument("--allow-tx", action="store_true", help="let the Generator tab transmit what it makes, out of a radio you "
                   "name (off: it only makes recordings); only with the default address. Transmit where you may")
    p.add_argument("--log", default="INFO", metavar="LEVEL", help="what is said here as it goes: TRACE, DEBUG, INFO (browsers "
                   "coming and going, runs, radios looked for, what is refused), WARNING or ERROR (default: INFO)")
    p.add_argument("--log-file", metavar="FILE", help="also write the log to this file")
    p.add_argument("--port", type=int, help="default: settings.server.PORT (8350)")
    p.add_argument("--config", metavar="FILE", help="options in a TOML file (their names without the dashes: host = "
                   "\"0.0.0.0\"); those typed here win (see rpps.cli.service)")
    p.add_argument("--install-service", action="store_true", help="install a systemd service that runs this server with "
                   "these options, and say how to start it (a system service asks for sudo)")
    p.add_argument("--memory-max", metavar="SIZE", help="with --install-service: the most memory the service may use, as "
                   "systemd says (default: half the machine's; infinity: no limit)")
    p.add_argument("--user", action="store_true", help="with --install-service: a service that starts when you log in, not "
                   "at boot, and needs no sudo")
    p.set_defaults(fn=cmd_serve)
