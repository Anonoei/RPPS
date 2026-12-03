#!/usr/bin/env python
"""Speed against another commit, both run side by side: what else the machine is doing falls on the two alike

    python tools/compare.py dev profile --args "--only dvbs2/normal"
    python tools/compare.py v0.8.1 stages --rounds 7 --args "--no-decoders"

REF is built in a temporary worktree and given this checkout's tools/, so both run the same benchmark. Each round runs
REF and this checkout one after the other (the order alternating); a figure's change is the median over the rounds of
this one over REF's. Worse: the median past --threshold and at least all rounds but one on that side. Exit 1 then.
Only the figures a benchmark gives no absolute tolerance (rates, times) are compared; a seeded accuracy figure needs
none of this: use the benchmark's --check.
"""
import argparse
import json
import shlex
import shutil
import statistics
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from find_regression import ROOT, Tree, git


def judge(rounds, threshold):
    """rounds: [(REF's results, this checkout's)] as a benchmark records them. [(name, change, status)], the change
    positive when better; status worse / better / ok"""
    rows = []
    for name, first in rounds[0][1].items():
        if first["tol"] is not None:
            continue
        sign = 1 if first["better"] == "higher" else -1
        changes = [sign*(new[name]["value"]/old[name]["value"] - 1) for old, new in rounds
                   if (old.get(name) or {}).get("value") and (new.get(name) or {}).get("value")]
        if not changes:
            continue
        mid = statistics.median(changes)
        agree = sum((c < 0) == (mid < 0) for c in changes) >= max(1, len(changes) - 1)
        status = "ok" if abs(mid) <= threshold or not agree else "worse" if mid < 0 else "better"
        rows.append((name, mid, status))
    return rows


def measure(tree, bench, options):
    out = tree.path / "result.json"
    out.unlink(missing_ok=True)
    r = tree.run(f"tools/bench_{bench}.py", "--json", str(out), *options)
    if not out.exists():
        raise RuntimeError(f"bench_{bench} failed in {tree.path}:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
    return json.loads(out.read_text())["results"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ref", help="the commit to compare with")
    ap.add_argument("bench", help="a speed benchmark's name: tools/bench_<name>.py")
    ap.add_argument("--args", default="", help="options for the benchmark, as one string")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.15, help="relative change that counts")
    a = ap.parse_args(argv)
    ref = git("rev-parse", f"{a.ref}^{{commit}}")
    options = shlex.split(a.args)

    path = Path(tempfile.mkdtemp(prefix="rpps-compare-"))
    try:
        git("worktree", "add", "-q", "--detach", str(path), ref)
        old = Tree(path, SimpleNamespace(carry=False, test=None))
        if not old.at(ref):
            print(f"{a.ref} does not build")
            return 2
        shutil.copytree(ROOT / "tools", path / "tools", dirs_exist_ok=True)
        new = Tree(ROOT, None)
        rounds = []
        for k in range(a.rounds):
            pair = [old, new] if k % 2 == 0 else [new, old]
            got = {tree: measure(tree, a.bench, options) for tree in pair}
            rounds.append((got[old], got[new]))
            print(f"  round {k + 1}/{a.rounds}", flush=True)
        (new.path / "result.json").unlink(missing_ok=True)
    finally:
        git("worktree", "remove", "--force", str(path))
    rows = judge(rounds, a.threshold)
    print(f"\n{'':8}{'against ' + a.ref:<52} change (positive: better)")
    for name, change, status in rows:
        print(f"{'' if status == 'ok' else status.upper():<8}{name:<52} {change:+.1%}")
    worse = sum(s == "worse" for *_, s in rows)
    print(f"{len(rows)} compared, {worse} worse, {sum(s == 'better' for *_, s in rows)} better")
    return int(bool(worse))


if __name__ == "__main__":
    sys.exit(main())
