#!/usr/bin/env python
"""Check what a change touches: the tests and benchmarks of the files changed, run together

    python tools/check.py                  # uncommitted changes
    python tools/check.py --base dev       # everything since the branch left dev
    python tools/check.py -n               # say what would run
    python tools/check.py --no-bench src/rpps/sync/costas.py    # these files, tests only
    python tools/check.py --narrow         # a changed definition: only the tests that name a profile using it

The tests and the accuracy benchmarks (seeded: the same counts whatever else runs) go side by side, sharing the
workers; the speed benchmarks run after, one at a time, each against the commit the change started from
(tools/compare.py). An accuracy benchmark with no baseline on this machine is left out and named (take one with
--update-baseline on a known good commit). Output goes to .benchmarks/check/<name>.log.
The choice is by folder, so it is quick and not complete: run the whole suite before merging. A changed definition
calls for four folders; --narrow follows it through the definitions that name it to the profiles that use it, and runs
the test files that name one of those (the sweeps over every profile are left out; a definition no profile is found to
use keeps its folders).
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = "tests/unit"

# src/rpps/analysis/<part>: the folders of tests/unit/analysis to run (docs/contributing.md has the same table)
ANALYSIS = {
    "survey": ("spectrum", "identify"),
    "burst": ("burst",),
    "code": ("code", "identify"),
    "framing": ("framing", "identify"),
    "identify": ("identify",),
    "monitor": ("monitor",),
    "modulation": ("modulation", "identify"),
    "sequence": ("sequence", "identify"),
    "spectrum": ("spectrum", "identify"),
}
# Packages whose changes the standards' tests see too
RECEIVE = ("code", "link", "profile", "signal", "symbol", "sync", "wave", "grid", "sequence")
# Everything depends on these: the whole suite
EVERYTHING = ("pyproject.toml", "setup.py", "tests/unit/conftest.py", "tests/support/", "src/rpps/base/",
              "src/rpps/_config/", "src/rpps/__init__.py", "src/rpps/_accel.py", "csrc/rpps_native/core/")

ACCURACY = {"blind": ("analysis",), "boxes": ("analysis",), "catalogue": ("analysis",), "ident": ("analysis",), "modclass": ("sync", "analysis"),
            "fec": ("code",)}
SPEED = {"profile": ("code", "signal", "sync", "wave", "symbol", "profile", "link"), "stages": ("signal", "sync", "wave"),
         "work": ("_config", "code", "profile", "link")}


def tests_for(path):
    """The test paths a changed file calls for; ["tests/unit"]: all of them"""
    if path.startswith(EVERYTHING):
        return [TESTS]
    parts = Path(path).parts
    if path.startswith(f"{TESTS}/") and path.endswith(".py"):
        return [path] if parts[-1].startswith("test_") else [str(Path(path).parent)]
    if parts[0] == "src" and len(parts) > 3:
        package = parts[2]
        if package == "analysis":
            part = parts[3].removesuffix(".py")
            return [f"{TESTS}/analysis/{p}" for p in ANALYSIS[part]] if part in ANALYSIS else [f"{TESTS}/analysis"]
        found = [f"{TESTS}/{package}"] if (ROOT / TESTS / package).is_dir() else [TESTS]
        return found + ([f"{TESTS}/standards"] if package in RECEIVE else [])
    if parts[0] == "src" or parts[0] == "csrc":
        return [f"{TESTS}/native", f"{TESTS}/parallel"] if parts[0] == "csrc" else [TESTS]
    if parts[0] == "config":
        return [f"{TESTS}/{d}" for d in ("config", "profile", "standards", "policy")]
    if parts[0] in ("docs", "examples", "tools") or path.endswith(".md"):
        return [f"{TESTS}/policy"]
    return []


def named_by(path, texts):
    """The definitions that name this one: by its path below its resource (config/fec/block/uep/x.json: "uep/x",
    "block/uep/x"), or, where nothing does, by its bare name ("x": a sequence)"""
    parts = Path(path).with_suffix("").parts[2:]
    if not parts: # (the config folder's own files: tags)
        return []
    for names in ({"/".join(parts[i:]) for i in range(len(parts) - 1)}, {parts[-1]}):
        found = [p for p, text in texts.items() if p != path and any(f'"{n}"' in text for n in names)]
        if found:
            return found
    return []


def profiles_using(path, texts):
    """The profiles a definition reaches, itself one or through the definitions that name it. texts: {config path: text}"""
    found, todo = {path}, [path]
    while todo:
        for other in named_by(todo.pop(), texts):
            if other not in found:
                found.add(other)
                todo.append(other)
    return sorted(Path(p).with_suffix("").relative_to("config/profile").as_posix()
                  for p in found if p.startswith("config/profile/"))


def narrowed(path, texts, tests):
    """The test files that name a profile a changed definition reaches, or None: nothing to go by. tests: {path: text}"""
    profiles = profiles_using(path, texts)
    if not profiles:
        return None
    said = [q for name in profiles for q in (f'"{name}"', f"'{name}'")]
    return [t for t, text in tests.items() if any(q in text for q in said)] or None


def texts_of(folder, pattern):
    return {p.relative_to(ROOT).as_posix(): p.read_text() for p in (ROOT / folder).rglob(pattern)}


def plan(paths, narrow=False):
    """(test paths, accuracy benchmarks, speed benchmarks) for the changed files"""
    tests, rest = set(), list(paths)
    if narrow and any(p.startswith("config/") for p in paths):
        defs, known = texts_of("config", "*.json"), texts_of(TESTS, "test_*.py")
        for p in paths:
            got = narrowed(p, defs, known) if p.startswith("config/") and p.endswith(".json") else None
            if got:
                tests |= {*got, f"{TESTS}/policy"}
                rest.remove(p)
    tests |= {t for p in rest for t in tests_for(p) if (ROOT / t).exists()}
    tests = {t for t in tests if not any(t != o and t.startswith(f"{o}/") for o in tests)}
    packages = {Path(p).parts[2] for p in paths if p.startswith("src/rpps/") and len(Path(p).parts) > 3}
    if any(p.startswith("csrc/") for p in paths):
        packages |= {"code", "signal", "sync"}
    pick = lambda table: [name for name, uses in table.items() if packages & set(uses)]
    return sorted(tests), pick(ACCURACY), pick(SPEED)


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")


def started(base):
    """The commit the change started from"""
    return git("merge-base", base, "HEAD")[0] if base else "HEAD"


def changed(since):
    return sorted({p for p in (*git("diff", "--name-only", since), *git("ls-files", "--others", "--exclude-standard")) if p})


def run(name, cmd, logs):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")]))}
    start = time.perf_counter()
    with open(logs / f"{name}.log", "w") as log:
        code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"  {'ok' if code == 0 else 'FAILED':<7} {name:<18} {time.perf_counter() - start:6.0f} s  {logs / f'{name}.log'}", flush=True)
    return code


def main(argv=None):
    import _bench  # (beside this file: on the path when it is run)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="*", help="changed files (default: what git says)")
    ap.add_argument("--base", help="compare with where the branch left this one (default: uncommitted changes)")
    ap.add_argument("--workers", type=int, default=max(2, _bench.default_jobs()), help="processes in all")
    ap.add_argument("--narrow", action="store_true", help="a changed definition: the test files naming a profile that uses it")
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("-n", "--dry-run", action="store_true")
    a = ap.parse_args(argv)
    since = started(a.base)
    paths = a.paths or changed(since)
    tests, accuracy, speed = plan(paths, a.narrow)
    if a.no_tests:
        tests = []
    if a.no_bench:
        accuracy, speed = [], []
    missing = [b for b in accuracy if not (ROOT / ".benchmarks" / b / "baseline.json").exists()]
    accuracy = [b for b in accuracy if b not in missing]
    print(f"{len(paths)} files changed\ntests: {' '.join(tests) or '-'}\n"
          f"benchmarks together: {' '.join(accuracy) or '-'}\nbenchmarks after: {' '.join(speed) or '-'}")
    if missing:
        print(f"no baseline, left out: {' '.join(missing)}")
    if a.dry_run or not (tests or accuracy or speed):
        return 0

    logs = ROOT / ".benchmarks" / "check"
    logs.mkdir(parents=True, exist_ok=True)
    share = max(1, a.workers//max(1, bool(tests) + len(accuracy)))
    together = []
    if tests:
        together.append(("tests", [sys.executable, "-m", "pytest", "-q", "-n", str(share), "-m", "not slow", *tests]))
    together += [(b, [sys.executable, f"tools/bench_{b}.py", "--check", "--jobs", str(share)]) for b in accuracy]
    codes = []
    if together:
        with ThreadPoolExecutor(len(together)) as ex:
            codes = list(ex.map(lambda job: run(*job, logs), together))
    codes += [run(b, [sys.executable, "tools/compare.py", since, b], logs) for b in speed]
    return int(any(codes))


if __name__ == "__main__":
    sys.exit(main())
