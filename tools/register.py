"""What a new profile still needs: its tags in config/tags.json, a CHANGELOG line, a roadmap row, a test, a catalogue system.

    python tools/register.py               # every profile (a family's modes) that git shows as new or changed
    python tools/register.py btbr ble/data # these

Prints what is missing and, with --fix, does what can be done by itself: `rpps fmt` of the files, the nav and the docs
(`tools/gen_docs.py`). A CHANGELOG line, a roadmap row and a test say something only the author knows, so they are listed.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def changed():
    out = subprocess.run(["git", "status", "--porcelain", "--", "config/profile"], cwd=ROOT, capture_output=True, text=True).stdout
    names = set()
    for line in out.splitlines():
        path = Path(line[3:].strip())
        if path.suffix == ".json":
            names.add("/".join(path.relative_to("config/profile").with_suffix("").parts))
        elif path.suffix == "" and (ROOT/path).is_dir():
            names |= {"/".join(f.relative_to(ROOT/"config/profile").with_suffix("").parts) for f in (ROOT/path).rglob("*.json")}
    return sorted(names)

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("names", nargs="*", help="profiles or families (default: those git shows changed)")
    ap.add_argument("--fix", action="store_true", help="format the files and write the nav and the docs")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT/"src"))
    import rpps as rp
    names = []
    for n in a.names or changed():
        names += [f"{n}/{m}" for m in rp.profile.ls().get(n, ())] if n in rp.profile.ls() else [n]
    if not names:
        print("no profile to look at")
        return 0
    tags = set(rp.tags())
    changelog = (ROOT/"CHANGELOG.md").read_text()
    roadmap = (ROOT/"docs/roadmap.md").read_text()
    tests = "\n".join(f.read_text() for f in (ROOT/"tests").rglob("*.py"))
    bad = 0
    for name in names:
        obj = json.loads((ROOT/f"config/profile/{name}.json").read_text())
        lacks = []
        if missing := [t for t in obj.get("tags", []) if t not in tags]:
            lacks.append(f"tags not in config/tags.json: {missing}")
        if not obj.get("tags"):
            lacks.append("no tags")
        if f"`{name}`" not in changelog:
            lacks.append("no `CHANGELOG.md` line naming it (under Unreleased, Added)")
        if f"`{name}`" not in roadmap:
            lacks.append("no docs/roadmap.md row naming it")
        if f'"{name}"' not in tests and f"/{name.split('/')[0]}" not in tests and name.split("/")[0] not in tests:
            lacks.append("no test mentions it")
        print(f"{name}: " + ("ok" if not lacks else "") + "".join(f"\n  - {x}" for x in lacks))
        bad += bool(lacks)
    if a.fix:
        subprocess.run([sys.executable, "-m", "rpps", "fmt"], cwd=ROOT)
        subprocess.run([sys.executable, "tools/gen_docs.py"], cwd=ROOT)
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(main())
