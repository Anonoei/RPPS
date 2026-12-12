#!/usr/bin/env python
"""Find the commit a test or a benchmark got worse at

    python tools/find_regression.py v0.8.1 --test tests/unit/sync/test_lock.py::test_x
    python tools/find_regression.py v0.8.1 --bench fec --args "--only ldpc"
    python tools/find_regression.py dev --bad my-branch --test tests/unit/code/test_new.py --carry
    python tools/find_regression.py v0.10.1 --bench modclass --args "--mods 32QAM --detectors detect" --metric "32QAM detect"

GOOD is a commit where it was fine, --bad (default HEAD) one where it isn't; both are checked first. The commits
between them (first parents) are searched by halves in a temporary worktree: this checkout is not touched. The C++
kernels are rebuilt where csrc/ differs. A benchmark's baseline is taken at GOOD and each commit is compared with it
(--check), a worse one run twice before it counts; --metric: only a worse result whose name holds that text counts (the
benchmark's other results may be noisy or have changed on purpose). A benchmark's script is the commit's own: tools/bench_<name>.py,
or tools/<name>_bench.py before 2026-11-30. If the commits tried do not go from good to bad once (a noisy or marginal
result), it says so: the commit it names is then one of several. --carry: the test files as in this checkout (with tests/support),
for a test written after the commit that broke it, committed or not. A commit that doesn't build, or has no such test, is stepped over.
"""
import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOOD, BAD, SKIP = "good", "bad", "skipped"


def search(commits, state):
    """(last good index, first bad index) in `commits` (oldest first, the last one bad, the one before the first good:
    index -1). state(commit): GOOD, BAD or SKIP. Commits skipped between the two are suspects too"""
    good, bad, skipped = -1, len(commits) - 1, set()
    while True:
        left = [i for i in range(good + 1, bad) if i not in skipped]
        if not left:
            return good, bad
        mid = left[len(left)//2]
        result = state(commits[mid])
        if result == GOOD:
            good = mid
        elif result == BAD:
            bad = mid
        else:
            skipped.add(mid)


def git(*args, cwd=ROOT):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


class Tree:
    """The temporary worktree, put at one commit after another"""
    def __init__(self, path, a):
        self.path, self.a, self.built = path, a, None
        self.env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    "PYTHONPATH": str(path / "src")} # (the worktree's rpps, not the installed checkout's)

    def run(self, *cmd):
        return subprocess.run([sys.executable, *cmd], cwd=self.path, env=self.env, capture_output=True, text=True)

    def at(self, commit):
        """Check out `commit` and build its kernels: whether it can be run"""
        git("checkout", "-q", "-f", "--detach", commit, cwd=self.path)
        git("clean", "-q", "-fd", "--", "src", "tests", "tools", "config", cwd=self.path)
        if self.a.carry:
            shutil.copytree(ROOT / "tests" / "support", self.path / "tests" / "support", dirs_exist_ok=True)
            for name in {t.split("::")[0] for t in self.a.test}:
                (self.path / name).parent.mkdir(parents=True, exist_ok=True)
                (shutil.copytree if (ROOT / name).is_dir() else shutil.copy)(ROOT / name, self.path / name)
        sources = git("rev-parse", f"{commit}:csrc", f"{commit}:setup.py", cwd=self.path)
        if sources != self.built:
            for so in (self.path / "src" / "rpps").glob("_native*"):
                so.unlink()
            if self.run("setup.py", "build_ext", "-i").returncode:
                return False
            self.built = sources
        return True

    def check(self):
        """GOOD, BAD or SKIP at the commit checked out"""
        if self.a.test:
            r = self.run("-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *self.a.test)
            return {0: GOOD, 1: BAD}.get(r.returncode, SKIP) # (4, 5: no such test here; 2: it doesn't import)
        script = next((f for f in (f"tools/bench_{self.a.bench}.py", f"tools/{self.a.bench}_bench.py")
                       if (self.path / f).exists()), None)
        if script is None:
            return SKIP
        for _ in range(2):
            r = self.run(script, "--check", *shlex.split(self.a.args))
            if "compared" not in r.stdout:
                return SKIP
            if not self.worse(r.stdout):
                return GOOD
        return BAD

    def worse(self, out):
        """Whether the benchmark reported a worse result (one whose name holds --metric, when given)"""
        return any("WORSE" in line and self.a.metric in line for line in out.splitlines())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("good", help="a commit where it was fine")
    ap.add_argument("--bad", default="HEAD", help="one where it isn't")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--test", nargs="+", help="pytest node ids or files")
    what.add_argument("--bench", help="a benchmark's name: tools/bench_<name>.py")
    ap.add_argument("--metric", default="", help="with --bench: only a worse result whose name holds this counts")
    ap.add_argument("--args", default="", help="more options for the benchmark, as one string")
    ap.add_argument("--carry", action="store_true", help="run the tests as written in this checkout")
    a = ap.parse_args(argv)
    a.good, a.bad = (git("rev-parse", f"{c}^{{commit}}") for c in (a.good, a.bad))
    commits = git("rev-list", "--first-parent", "--reverse", f"{a.good}..{a.bad}").split()
    if not commits:
        ap.error("no commits from GOOD to --bad")
    title = lambda c: git("log", "-1", "--format=%h %s", c)

    path = Path(tempfile.mkdtemp(prefix="rpps-bisect-"))
    try:
        git("worktree", "add", "-q", "--detach", str(path), a.good)
        tree = Tree(path, a)

        tried = {}

        def state(commit):
            result = tree.check() if tree.at(commit) else SKIP
            tried[commit] = result
            print(f"  {result:<7} {title(commit)}", flush=True)
            return result

        print(f"{len(commits)} commits, about {len(commits).bit_length()} to try after the two ends")
        if not tree.at(a.good):
            print("GOOD does not build")
            return 2
        if a.bench and tree.run(f"tools/bench_{a.bench}.py", "--update-baseline", *shlex.split(a.args)).returncode:
            print("no baseline: the benchmark failed at GOOD")
            return 2
        if state(a.good) != GOOD or state(a.bad) != BAD:
            print("nothing to search: GOOD has to pass and --bad has to fail")
            return 2
        good, bad = search(commits, state)
        suspects = commits[good + 1:bad + 1]
        order = [tried[c] for c in [a.good, *commits, a.bad] if c in tried and tried[c] != SKIP]
        if any(x == BAD and y == GOOD for x, y in zip(order, order[1:])):
            print("\nWARNING: a commit was good after one that was bad: a noisy or marginal result, not one change;"
                  " the commit named is one of several")
        print(("\nfirst bad commit:" if len(suspects) == 1 else "\none of these (the others could not be run):"),
              *map(title, suspects), sep="\n  ")
        return 0
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(path)], cwd=ROOT, capture_output=True)
        shutil.rmtree(path, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
