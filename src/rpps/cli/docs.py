"""docs: the guides and examples the package carries (rpps.cli)

A wheel holds them as rpps/docs/guide and rpps/examples (setup.py copies them); a checkout has them at its root.
"""
import ast
import re
import shutil
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
CHECKOUT = PACKAGE.parents[1]
IN_CHECKOUT = (CHECKOUT/"docs"/"guide").is_dir() and (CHECKOUT/"examples").is_dir()
GUIDES = (CHECKOUT if IN_CHECKOUT else PACKAGE)/"docs"/"guide"
EXAMPLES = (CHECKOUT if IN_CHECKOUT else PACKAGE)/"examples"
_SNIPPET = re.compile(r'^--8<-- "examples/([^"]+)"$', re.M)

def _heading(path):
    return next((line[2:].strip() for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("# ")), "")

def _summary(path):
    said = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
    return said.strip().split("\n")[0]

def found():
    """{name: file}: a guide by its name, an example by its file's"""
    return {**{p.stem: p for p in sorted(GUIDES.glob("*.md"))}, **{p.name: p for p in sorted(EXAMPLES.glob("*.py"))}}

def text(path):
    """A guide with the examples it embeds written out, or an example as it is"""
    said = path.read_text(encoding="utf-8")
    if path.suffix != ".md":
        return said
    return _SNIPPET.sub(lambda m: (EXAMPLES/m[1]).read_text(encoding="utf-8").rstrip(), said)

def cmd_docs(args):
    """List the guides and examples, print one, or copy them all out"""
    from .._config import suggest
    have = found()
    if args.copy:
        dest = Path(args.copy)
        if dest.exists():
            print(f"{dest} exists: give a directory to make", file=sys.stderr)
            return 1
        for name, src in (("guide", GUIDES), ("examples", EXAMPLES)):
            shutil.copytree(src, dest/name, ignore=shutil.ignore_patterns("__pycache__"))
        print(f"copied the guides and examples to {dest}")
        return 0
    if args.name:
        if args.name not in have:
            print(f"no guide or example {args.name!r}{suggest(args.name, list(have))} (python -m rpps docs lists them)",
                  file=sys.stderr)
            return 1
        print(text(have[args.name]), end="")
        return 0
    for title, suffix, say in (("Guides", ".md", _heading), ("Examples", ".py", _summary)):
        print(title)
        for name, path in have.items():
            if path.suffix == suffix:
                print(f"  {name:26s} {say(path)}")
    print("python -m rpps docs <name> prints one; --copy DIR writes them all there")
    return 0

def add_docs(sub):
    p_d = sub.add_parser("docs", help="the guides and examples: list, print one, or copy them out")
    p_d.add_argument("name", nargs="?", help="a guide (definitions, profiles...) or an example (own_profile.py)")
    p_d.add_argument("--copy", metavar="DIR", help="write them all into this new directory")
    p_d.set_defaults(fn=cmd_docs)
