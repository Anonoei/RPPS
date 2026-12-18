#!/usr/bin/env python
"""Local build helper. Dependencies, extras and tool versions live in pyproject.toml; this only runs the steps.

    python tools/builder.py -s            install the package and the dev extras (editable)
    python tools/builder.py -c            build the compiled code in place (where the project has any)
    python tools/builder.py -t            run the tests
    python tools/builder.py -d            build the docs into site/ (API pages and llms files first)
    python tools/builder.py -b            build the sdist and wheel into dist/
    python tools/builder.py -v p          dry run of the next patch version (add -r to do it)
    python tools/builder.py -u            upload dist/ to TestPyPI (add -r for PyPI)

`-h` lists the project's own actions too. This file is the same in pysdrlib, RPPS and pyspecan (a policy test pins it);
what differs is in builder_local.py, beside it.

Releases are tagged vMAJOR.MINOR.PATCH from a GitHub release, which runs python-publish.yml.
"""
import argparse
import importlib.util
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_local():
    spec = importlib.util.spec_from_file_location("builder_local", ROOT / "tools" / "builder_local.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(*cmd: str) -> None:
    print("Running", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode:
        sys.exit(result.returncode)


def py(*args: str) -> None:
    run(sys.executable, *args)


def cmd_setup(args, local) -> None:
    py("-m", "pip", "install", "-e", ".[dev]")
    for command in local.SETUP:
        py(*command)


def cmd_compile(args, local) -> None:
    for command in local.COMPILE:
        py(*command)


def cmd_local(args, local) -> None:
    py("-m", "pip", "install", "-e", ".")


def cmd_build(args, local) -> None:
    shutil.rmtree(ROOT / "dist", ignore_errors=True)
    py("-m", "build")
    py("-m", "twine", "check", *map(str, sorted((ROOT / "dist").glob("*"))))


def cmd_test(args, local) -> None:
    py("-m", "pytest", "-q", "-n", "auto")


def cmd_docs(args, local) -> None:
    py(str(ROOT / "tools" / "gen_docs.py"))      # docs/api/*.md, docs/llms.txt, docs/llms-full.txt
    py("-m", "zensical", "build", "--strict")


def cmd_version(args, local) -> None:
    cmd = ["bumpver", "update", "--allow-dirty", {"M": "--major", "m": "--minor", "p": "--patch"}[args.version]]
    if not args.run:
        cmd += ["--dry", "-n"]
    run(*cmd)


def cmd_upload(args, local) -> None:
    dist = sorted(map(str, (ROOT / "dist").glob("*")))
    if not dist:
        sys.exit("dist/ is empty: run with -b first")
    cmd = ["-m", "twine", "upload"]
    if not args.run:
        cmd += ["-r", "testpypi"]
    py(*cmd, *dist)


def main(argv=None) -> None:
    local = load_local()
    parser = argparse.ArgumentParser(description="Python build helper")
    group = parser.add_argument_group("Actions", "actions to perform, in the order listed here")
    steps = []   # (the argument's name, what runs when it is given), in the order they run

    def action(short, long, run_it, **kwargs):
        steps.append((group.add_argument(short, long, **kwargs).dest, run_it))

    action("-s", "--setup", cmd_setup, action="store_true", help="install the package and the dev extras")
    for short, long, text, command in local.ACTIONS:
        dest = long.lstrip("-").replace("-", "_")
        action(short, long, lambda a, _, dest=dest, command=command: py(*command, getattr(a, dest)), metavar="NAME", help=text)
    action("-v", "--version", cmd_version, choices=["M", "m", "p"], help="bump the major, minor or patch version (dry run without -r)")
    if local.COMPILE:
        action("-c", "--compile", cmd_compile, action="store_true", help="build the compiled code in place")
    action("-b", "--build", cmd_build, action="store_true", help="build the sdist and wheel")
    action("-l", "--local", cmd_local, action="store_true", help="install the package locally (editable)")
    action("-t", "--test", cmd_test, action="store_true", help="run pytest")
    action("-d", "--docs", cmd_docs, action="store_true", help="generate the docs")
    action("-u", "--upload", cmd_upload, action="store_true", help="upload dist/ to TestPyPI (PyPI with -r)")
    parser.add_argument("-r", "--run", action="store_true", help="perform the version bump and the upload live")
    args = parser.parse_args(argv)

    chosen = [step for dest, step in steps if getattr(args, dest)]
    if not chosen:
        parser.print_help()
        return
    print(f"Running from '{ROOT}'!")
    for step in chosen:
        step(args, local)


if __name__ == "__main__":
    main()
