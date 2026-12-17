"""info, build, cache, bench: this machine (rpps.cli)"""
import os
from contextlib import contextmanager
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from .. import _env
from .. import _strings
_s = _strings.of(__name__)

def cmd_cache(args):
    """Build ahead what a run builds at its start: the config tree as one local file, used by itself from then on, and
    the package's bytecode, so the next runs do not read every definition file or compile a module"""
    import time
    import rpps as rp
    from rpps import _config
    if args.what == "clear":
        print(_s.removed_snapshot_s_from(config_clear_snapshots=_config.clear_snapshots(), config_cache_dir=_config.cache_dir()))
        return 0
    if args.what == "status":
        st = _config.snapshot_status()
        if not st["exists"]:
            print(_s.no_snapshot_of_these_config_directories(st_file=st['file']))
            return 1
        used = "used" if _env.get("RPPS_CONFIG_CACHE", "disk") == "disk" else "NOT used (RPPS_CONFIG_CACHE)"
        print(_s.definition_files_mb_built_h_ago(st_file=st['file'], st_files=st['files'], st_bytes=st['bytes'] / 1000000.0, st_age=st['age'] / 3600, used=used))
        for what in ("changed", "added", "removed"):
            if st[what]:
                print(_s.since_e_g(what=what, len_st_what=len(st[what]), st_what=st[what][0]))
        stale = any(st[w] for w in ("changed", "added", "removed"))
        print("  stale: the next run builds it again" if stale else "  up to date")
        return 1 if stale else 0
    t = time.perf_counter()
    f, n = _config.snapshot(rebuild=True)
    print(_s.config_definition_files_of_in_s(n=n, join_str_r=', '.join((str(r) for r in _config.roots_all())), f=f, time_perf_counter_t=time.perf_counter() - t))
    if not args.no_bytecode:
        import compileall
        pkg = Path(rp.__file__).parent
        t = time.perf_counter()
        try:
            ok = compileall.compile_dir(pkg, quiet=2, workers=0)
            print(_s.bytecode_s(pkg=pkg, compiled_if_ok='compiled' if ok else 'compiled, with errors', time_perf_counter_t=time.perf_counter() - t))
        except OSError as e:
            print(_s.bytecode_not_written(e=e))
    print(_s.used_from_now_on_python_m())
    return 0

def cmd_info(args):
    """The version, the kernels and CPU extensions, the machine, GPU, libraries, config and settings: nothing measured"""
    from rpps import _info
    d = _info.info()
    if args.json:
        import json
        print(json.dumps(d, indent=2, default=str))
    else:
        print("\n".join(_info.text(d)))
    return 0

def cmd_build(args):
    """Build the C++ kernels in place, for the Python that runs this (a source checkout: `csrc/` next to `src/`)"""
    import platform
    import subprocess
    import sys
    import time
    root = Path(__file__).resolve().parents[3]
    if not (root / "csrc" / "rpps_native").is_dir() or not (root / "setup.py").is_file():
        print(_s.rpps_build_no_c_sources_next(path_file_resolve=Path(__file__).resolve().parents[1]))
        return 1
    verbose, t0 = bool(getattr(args, "verbose", False)), time.monotonic()
    print(_s.building_the_kernels(python=platform.python_version(), machine=platform.machine(), executable=sys.executable))
    print(_s.checking_the_build_tools(), flush=True)
    pip = [sys.executable, "-m", "pip", "install", "setuptools>=77", "pybind11>=2.12"] # (build_ext runs without isolation)
    got = subprocess.run(pip, cwd=root, **({} if verbose else {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True}))
    if got.returncode:
        print(got.stdout or "", end="")
        print(_s.the_build_tools_could_not_be_installed(), file=sys.stderr)
        return 1
    build = [sys.executable, "setup.py", "build_ext", "-i", "--force"] # (--force: setup.py does not see pysdrlib's headers change, and would copy the old build back)
    with _set_aside(root / "src" / "rpps") as built:
        _env.put("RPPS_REQUIRE_NATIVE", 1) # (asked for: a build that fails is an error here, not setup.py's warning)
        if verbose:
            code = subprocess.run(build, cwd=root).returncode
        else:
            code = _compile(build, root)
        if code:
            return 1
        built()
    print(_s.kernels_built_in(took=_clock(time.monotonic() - t0)), flush=True)
    return subprocess.run([sys.executable, "-m", "rpps", "info"]).returncode # (the new build, in a process that loads it)

def _clock(seconds):
    return f"{int(seconds)//60}:{int(seconds) % 60:02d}"

def _compile(command, root):
    """Run setup.py's build, showing the files it has compiled instead of what the compiler prints (kept for a build
    that fails) -> its exit code"""
    import subprocess
    import sys
    import threading
    import time
    from .._terminal import Redraw
    view = Redraw(sys.stdout)
    said, going, state = [], {}, {"files": 0, "done": 0, "jobs": 0, "link": False}
    lock, t0 = threading.Lock(), time.monotonic()
    _env.put("RPPS_BUILD_PROGRESS", 1)
    child = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    def read():
        for line in child.stdout:
            if not line.startswith("@rpps-build "):
                said.append(line)
                continue
            _, what, *rest = line.split()
            with lock:
                now = time.monotonic()
                if what == "files":
                    state["files"], state["jobs"] = int(rest[0]), int(rest[1])
                    if not view.tty:
                        print(_s.compiling_files(files=state["files"], jobs=state["jobs"]), flush=True)
                elif what == "start":
                    going[rest[0]] = now
                elif what == "done":
                    took = now - going.pop(rest[0], now)
                    state["done"] += 1
                    if not view.tty:
                        print(f"  [{state['done']:>2}/{state['files']}] {rest[0]}  {_clock(took)}", flush=True)
                else:
                    state["link"] = True
    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        while reader.is_alive():
            reader.join(0.2)
            with lock:
                view.draw(_bar(state, going, time.monotonic(), t0, view.size().columns))
        code = child.wait()
    except BaseException:
        child.kill()
        raise
    finally:
        view.clear()
    if code:
        sys.stdout.write("".join(said))
        print(_s.the_kernels_did_not_build(), file=sys.stderr)
    return code

def _bar(state, going, now, t0, width):
    """The progress lines: how many files are compiled, and those being compiled with how long each has been"""
    took, n = _clock(now - t0), state["files"]
    if not n:
        return [f"  {_s.getting_ready()}  {took}"]
    cells = max(10, min(40, width - 40))
    full = cells*state["done"]//n
    doing = _s.linking() if state["link"] else _s.compiling()
    lines = [f"  {doing:<{len(_s.compiling())}}  {'█'*full}{'░'*(cells - full)}  {state['done']}/{n}  {took}"]
    slowest = sorted(going.items(), key=lambda kv: kv[1])
    lines += [f"    {name:<28} {_clock(now - since)}" for name, since in slowest[:8]]
    if len(slowest) > 8:
        lines.append(f"    + {len(slowest) - 8}")
    return lines

@contextmanager
def _set_aside(package):
    """This Python's rpps._native in `package` moved out of a build's way, and back unless `built()` is called. The
    process running `rpps build` has the module loaded, as others may: Windows lets a loaded one be renamed, not
    replaced. What was moved is removed once nothing holds it (this build or a later one)"""
    moved = []
    for suffix in EXTENSION_SUFFIXES:
        module = package / f"_native{suffix}"
        if module.is_file():
            aside = package / f"_native.old{os.getpid()}{suffix}"
            module.replace(aside)
            moved.append((aside, module))
    done = []
    try:
        yield lambda: done.append(True)
    finally:
        if not done:
            for aside, module in moved:
                if not module.is_file():
                    aside.replace(module)
        for old in package.glob("_native.old*"):
            try:
                old.unlink()
            except OSError: # (still loaded)
                pass

def cmd_bench(args):
    """Measure this machine and report: CPU types and I/Q formats, each GPU against the CPU, a drive"""
    from rpps import _bench
    if args.what in (None, "compute"):
        _bench.compute()
    if args.what in (None, "storage"):
        _bench.storage(args.path or ".")
    return 0

def add_info(sub):
    p_info = sub.add_parser("info", help=_s.the_version_c_kernels_and_cpu())
    p_info.add_argument("--json", action="store_true", help=_s.as_json())
    p_info.set_defaults(fn=cmd_info)

def add_build(sub):
    p_build = sub.add_parser("build", help=_s.build_the_c_kernels_in_place())
    p_build.add_argument("-v", "--verbose", action="store_true", help=_s.show_what_pip_and_the_compiler_print())
    p_build.set_defaults(fn=cmd_build)

def add_cache(sub):
    p_ca = sub.add_parser("cache", help=_s.build_the_config_snapshot_and_bytecode())
    p_ca.add_argument("what", nargs="?", choices=["build", "status", "clear"], default="build",
                      help=_s.build_default_used_from_then_on())
    p_ca.add_argument("--no-bytecode", action="store_true", help=_s.only_the_config_snapshot())
    p_ca.set_defaults(fn=cmd_cache)

def add_bench(sub):
    p_bench = sub.add_parser("bench", help=_s.measure_this_machine_cpu_gpus_storage())
    p_bench.add_argument("what", nargs="?", choices=["compute", "storage"], help=_s.default_both())
    p_bench.add_argument("--path", help=_s.storage_the_directory_to_measure_default())
    p_bench.set_defaults(fn=cmd_bench)
