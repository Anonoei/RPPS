"""rpps serve"""
import os
import sys
from pathlib import Path

from .. import _env, _strings
from .common import _bits_format_arg, _config_args, _hz

_s = _strings.of(__name__)

def cmd_serve(args):
    """Show a monitor's folder, or take a file of samples, symbols or bits apart in the workbench, in a browser (rpps.ui)"""
    import os

    import rpps as rp
    from rpps import _config
    from rpps.ui.server import serve
    # (--config and --no-shipped are applied by main; the monitor, the generator and a profile's trial are programs of their own: they read the same directories)
    _env.put("RPPS_CONFIG", os.pathsep.join(str(r) for r in _config.roots() if r != _config.PATH_CONFIG))
    own = [p for p in _config.roots() if p != _config.PATH_CONFIG]
    if not args.install_service and (args.user or args.memory_max):
        print(_s.user_and_memory_max_go_with(), file=sys.stderr)
        return 1
    if args.install_service:
        from . import service
        return service.install(args.typed, args.path)
    from rpps import logger
    try:
        logger.enable(args.log, file=args.log_file)
    except AttributeError:
        print(_s.log_one_of_trace_debug_info(args_log=args.log), file=sys.stderr)
        return 1
    try:
        serve(args.path, host=args.host, port=args.port, format=args.format,
              dest=args.dest or (own[0] if own else Path("my_config")), # (as `rpps new` does)
              work=args.work, kind=args.input, fmt=args.fmt, fs=args.fs, sps=args.sps, allow_tx=args.allow_tx,
              files=args.files, allow_host=args.allow_host, allow_all=args.allow_all)
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError, ImportError) as e:
        print(e, file=sys.stderr)
        return 1
    return 0

def add_serve(sub):
    p = sub.add_parser("serve", help=_s.in_a_browser_a_monitor_s())
    p.add_argument("path", nargs="?", help=_s.a_folder_rpps_monitor_out_writes())
    p.add_argument("--as", dest="input", choices=("samples", "symbols", "bits"), help=_s.what_the_file_holds_default_as())
    p.add_argument("--fmt", help=_s.a_raw_file_s_sample_format())
    p.add_argument("--fs", type=_hz, help=_s.its_sample_rate_hz_as())
    p.add_argument("--sps", type=float, help=_s.samples_a_symbol_a_search_of())
    _bits_format_arg(p)
    p.add_argument("--dest", help=_s.where_the_workbench_saves_profiles_a())
    p.add_argument("--work", default="rpps_work", help=_s.where_the_page_keeps_the_recordings())
    p.add_argument("--host", default="127.0.0.1", help=_s.the_address_to_listen_on_default())
    p.add_argument("--files", action="append", metavar="DIR",
                   help=_s.a_folder_of_this_machine_the())
    p.add_argument("--allow-host", action="append", metavar="NAME", help=_s.behind_a_proxy_a_name_the_page())
    p.add_argument("--allow-all", action="store_true", help=_s.behind_a_proxy_answer_to_any_address())
    p.add_argument("--allow-tx", action="store_true", help=_s.let_the_generator_tab_transmit_what())
    p.add_argument("--log", default="INFO", metavar="LEVEL", help=_s.what_is_said_here_as_it())
    p.add_argument("--log-file", metavar="FILE", help=_s.also_write_the_log_to_this())
    p.add_argument("--port", type=int, help=_s.default_settings_server_port())
    _config_args(p)
    p.add_argument("--settings", metavar="FILE", help=_s.options_in_a_toml_file_their())
    p.add_argument("--install-service", action="store_true", help=_s.install_a_systemd_service_that_runs())
    p.add_argument("--memory-max", metavar="SIZE", help=_s.with_install_service_the_most_memory())
    p.add_argument("--user", action="store_true", help=_s.with_install_service_a_service_that())
    p.set_defaults(fn=cmd_serve)
