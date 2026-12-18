"""`rpps serve --settings FILE` and `rpps serve --install-service`: the server's options in a file, and the server as a
systemd service

    rpps serve --settings /etc/rpps/serve.toml
    rpps serve /srv/runs --host 0.0.0.0 --install-service        # starts at boot, run as you (Linux asks sudo)
    rpps serve --install-service --user                          # starts when you log in

The file is TOML. Its keys are the options without the dashes, its values what they take (`path` is the folder or file):

    path = "/srv/runs"
    host = "0.0.0.0"
    work = "/var/lib/rpps"
    allow-tx = false

Options given on the command line win over the file's. The unit runs `python -m rpps serve` with the options it was
installed with, the paths in them made full (a `--settings` file is read at each start: change it, then restart), from the
installing user's home (where the default `rpps_work` then is), restarting on failure, and may use half the machine's
memory (`--memory-max 4G`; `infinity` for no limit). A system service runs as the user who ran sudo, so it opens the radios
that user may open (pysdrlib's `udev --install`).

**The page has no password** (`rpps.ui`): a service on `0.0.0.0` is for a network you trust, and with `--allow-tx`
anyone on it can transmit. systemd only: on Windows start `rpps serve` from a
scheduled task of your own.
"""
import getpass
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from .. import _env, _strings

_s = _strings.of(__name__)

SYSTEM_UNIT = Path("/etc/systemd/system/rpps.service")
OWN = ("--install-service", "--user")   # the options that install, not the server's own
PATHS = ("--settings", "--config", "--dest", "--work", "--files") # the options whose paths a service needs in full
MEMINFO = Path("/proc/meminfo")

def user_unit():
    """Where a service of the user's own is"""
    return Path(_env.outside("XDG_CONFIG_HOME") or Path.home() / ".config") / "systemd" / "user" / "rpps.service"

def config_args(path, positional=True):
    """The command line options a config file stands for ("path" is the positional: left out where `positional` is
    False, the command line gave one). ValueError saying what is wrong"""
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except OSError as e:
        raise ValueError(_s.config(path=path, e_strerror=e.strerror))
    except tomllib.TOMLDecodeError as e:
        raise ValueError(_s.service_config(path=path, e=e))
    out = []
    for key, value in data.items():
        key = key.replace("_", "-")
        if key in ("settings", "install-service", "user", "memory-max"):
            raise ValueError(_s.config_doesn_t_go_in_the(path=path, v_key=key))
        if key in ("files", "allow-host", "config") and isinstance(value, list): # (repeatable, as on the command line)
            out += [f"--{key}={v}" for v in value]
        elif isinstance(value, (dict, list)):
            raise ValueError(_s.config_takes_one_value(path=path, v_key=key))
        elif key == "path":
            if positional:
                out.append(str(value))
        elif isinstance(value, bool):
            if value:
                out.append(f"--{key}")
        else:
            out += [f"--{key}", str(value)]
    return out

def _config_path(argv):
    for i, a in enumerate(argv):
        if a == "--settings" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--settings="):
            return a.split("=", 1)[1]
    return None

def expand(argv, positional=True):
    """The arguments of `rpps ...` with, for `serve`, its --settings file's options put first: the command line's win
    (`positional`: the file's folder or file is wanted, the command line gave none)"""
    argv = list(argv)
    if not argv or argv[0] != "serve" or (path := _config_path(argv)) is None:
        return argv
    return [argv[0], *config_args(path, positional), *argv[1:]]

def memory_max():
    """The unit's default MemoryMax=: half this machine's memory (a page can make it hold more than a file needs). In
    megabytes from /proc/meminfo, which says what a container has: systemd's own "50%" is of the host's"""
    try:
        total = next(int(line.split()[1]) for line in MEMINFO.read_text().splitlines() if line.startswith("MemTotal:"))
    except (OSError, StopIteration, ValueError, IndexError):
        return "50%"
    return f"{total // 2048}M"   # (it is in kB)

def options(typed, positional):
    """The server's options from what was typed after `serve`: without the install ones, the paths in full (a service
    has no folder of its own to start from)"""
    out, i = [], 0
    while i < len(typed):
        a = typed[i]
        if a == "--memory-max":
            i += 2
            continue
        if a.startswith("--memory-max=") or a in OWN:
            i += 1
            continue
        if a in PATHS and i + 1 < len(typed):
            out += [a, str(Path(typed[i + 1]).resolve())]
            i += 2
            continue
        flag, eq, value = a.partition("=")
        if eq and flag in PATHS:
            a = f"{flag}={Path(value).resolve()}"
        elif positional is not None and a == positional:
            a = str(Path(a).resolve())
        out.append(a)
        i += 1
    return out

def _memory(typed):
    for i, a in enumerate(typed):
        if a == "--memory-max" and i + 1 < len(typed):
            return typed[i + 1]
        if a.startswith("--memory-max="):
            return a.split("=", 1)[1]
    return None

def unit(opts, owner, user_service, home, limit=None):
    """The unit file that runs `rpps serve` with `opts`, from `home`, as `owner` (None: the user of a user service)"""
    command = shlex.join([sys.executable, "-m", "rpps", "serve", *opts])
    service = ["[Service]", f"ExecStart={command}", f"WorkingDirectory={home}", "Restart=on-failure", "RestartSec=5",
               f"MemoryMax={limit or memory_max()}"]
    if owner and not user_service:
        service.append(f"User={owner}")
    return "\n".join(["[Unit]", "Description=RPPS browser server", "After=network-online.target",
                      "Wants=network-online.target", "", *service, "",
                      "[Install]", f"WantedBy={'default.target' if user_service else 'multi-user.target'}", ""])

def install(typed, positional=None):
    """`rpps serve ... --install-service [--user]` (typed: what follows `serve`; positional: its folder or file): write
    the unit and say how to start it. A system service, asked for by a user, runs this again through sudo. -> the exit code"""
    if not sys.platform.startswith("linux") or shutil.which("systemctl") is None:
        print(_s.error_install_service_writes_a_systemd(), file=sys.stderr)
        return 1
    opts = options(typed, positional)
    user_service = "--user" in typed
    ctl = "systemctl --user" if user_service else "systemctl"
    if user_service:
        path = user_unit()
    else:
        path = SYSTEM_UNIT
        if os.geteuid() != 0:
            if shutil.which("sudo") is None:
                print(_s.error_writing_takes_root_or_user(path=path), file=sys.stderr)
                return 1
            command = [sys.executable, "-m", "rpps", "serve", *typed]
            print(_s.writing_takes_root_sudo(path=path, shlex_join_command=shlex.join(command)), flush=True)
            return subprocess.run(["sudo", *command]).returncode
    owner = _env.outside("SUDO_USER") or getpass.getuser()
    home = Path(f"~{owner}").expanduser() if owner != "root" else Path.home()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(unit(opts, None if owner == "root" else owner, user_service, home, _memory(typed)))
    print(f"wrote {path}" + ("" if user_service else f" (runs as {owner})"))
    print(_s.start_it_now_and_at_boot(ctl=ctl))
    print(_s.its_log_journalctl_rpps_f(user_unit_if='--user-unit' if user_service else '-u'))
    if user_service:
        print(_s.to_run_without_a_login_loginctl(owner=owner))
    return 0
