"""info, build, cache, bench: this machine (rpps.cli)"""
import os
from contextlib import contextmanager
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from .. import _env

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
        used = "used" if _env.get("RPPS_CONFIG_CACHE", "disk") == "disk" else "NOT used (RPPS_CONFIG_CACHE)"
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
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[3]
    if not (root / "csrc" / "rpps_native").is_dir() or not (root / "setup.py").is_file():
        print(f"rpps build: no C++ sources next to {Path(__file__).resolve().parents[1]}: the kernels are built from a source "
              f"checkout (git clone, pip install -e .); an installed package has them prebuilt, or runs the Python loops")
        return 1
    pip = [sys.executable, "-m", "pip", "install", "setuptools>=77", "pybind11>=2.12"] # (build_ext runs without isolation)
    print("Running", " ".join(pip), flush=True)
    if subprocess.run(pip, cwd=root).returncode:
        return 1
    build = [sys.executable, "setup.py", "build_ext", "-i", "--force"] # (--force: setup.py does not see pysdrlib's headers change, and would copy the old build back)
    print("Running", " ".join(build), flush=True)
    with _set_aside(root / "src" / "rpps") as built:
        _env.put("RPPS_REQUIRE_NATIVE", 1) # (asked for: a build that fails is an error here, not setup.py's warning)
        if subprocess.run(build, cwd=root).returncode:
            return 1
        built()
    return subprocess.run([sys.executable, "-m", "rpps", "info"]).returncode # (the new build, in a process that loads it)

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
    p_info = sub.add_parser("info", help="the version, C++ kernels and CPU extensions, machine, GPU, libraries and settings")
    p_info.add_argument("--json", action="store_true", help="as JSON")
    p_info.set_defaults(fn=cmd_info)

def add_build(sub):
    p_build = sub.add_parser("build", help="build the C++ kernels in place (a source checkout), for this Python")
    p_build.set_defaults(fn=cmd_build)

def add_cache(sub):
    p_ca = sub.add_parser("cache", help="build the config snapshot and bytecode ahead, so later runs start faster")
    p_ca.add_argument("what", nargs="?", choices=["build", "status", "clear"], default="build",
                      help="build (default): used from then on; status: is it there and current (exit 1 if not); clear")
    p_ca.add_argument("--no-bytecode", action="store_true", help="only the config snapshot")
    p_ca.set_defaults(fn=cmd_cache)

def add_bench(sub):
    p_bench = sub.add_parser("bench", help="measure this machine (CPU, GPUs, storage) and report")
    p_bench.add_argument("what", nargs="?", choices=["compute", "storage"], help="(default: both)")
    p_bench.add_argument("--path", help="storage: the directory to measure (default: here)")
    p_bench.set_defaults(fn=cmd_bench)
