#!/usr/bin/env python
"""Move a module's user-facing strings into its package's catalog (rpps._strings)

    python tools/strings.py                        # how many are still in the code, by package
    python tools/strings.py ls src/rpps/sync       # each of them, with where
    python tools/strings.py move src/rpps/sync     # move them, and add what is new to the catalogs

What counts as user-facing: the message of a `raise` or a `warnings.warn`, the text of a `print` or a logger call, and
argparse's `help`, `description` and `epilog`. A literal or an f-string is moved as it is: the template says the same
text, the expressions of its placeholders stay in the code as the call's values. Text the package or `common` already
has is read from there; a new string goes at the end of the package's file, named by its first words (rename it there
and at the call if that reads badly). What is left for hand: messages put together with `+` or a conditional, a print
of several arguments, a logger's %-style call, and an f-string whose format spec is itself computed.
"""
import argparse
import ast
import json
import keyword
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "rpps"
CATALOGS = SRC / "_strings" / "en"

LOG = {"debug", "info", "warning", "error", "exception", "critical"}
HELP = {"help", "description", "epilog"}
PARSERS = {"add_argument", "add_parser", "add_subparsers", "add_argument_group", "ArgumentParser"}


@dataclass
class Found:
    node: ast.expr # the literal or f-string
    kind: str      # raise, warn, print, log, help


def _text(node):
    """Whether node is a string as written: a literal with words in it, or an f-string"""
    if isinstance(node, ast.JoinedStr):
        return any(isinstance(v, ast.Constant) and re.search(r"[A-Za-z]{2}", v.value) for v in node.values)
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and bool(re.search(r"[A-Za-z]{2}", node.value))


def find(tree):
    """[Found] of a module's syntax tree, in source order"""
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call) and n.exc.args:
            func = ast.unparse(n.exc.func)
            if not func.endswith(("KeyError", "AttributeError")) and _text(n.exc.args[0]): # (those carry a name)
                out.append(Found(n.exc.args[0], "raise"))
        elif isinstance(n, ast.Call) and ast.unparse(n.func) == "warnings.warn":
            if n.args and _text(n.args[0]):
                out.append(Found(n.args[0], "warn"))
        elif isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if isinstance(f, ast.Attribute) and name in LOG and "log" in ast.unparse(f.value).lower():
                if n.args and _text(n.args[0]) and len(n.args) == 1: # (%-style arguments stay the logger's)
                    out.append(Found(n.args[0], "log"))
            elif name == "print" and len(n.args) == 1 and _text(n.args[0]):
                out.append(Found(n.args[0], "print"))
            elif name in PARSERS:
                out += [Found(kw.value, "help") for kw in n.keywords if kw.arg in HELP and _text(kw.value)]
    return sorted(out, key=lambda x: (x.node.lineno, x.node.col_offset))


def _field(expr, taken):
    """A placeholder's name for an expression, apart from those in `taken` {name: source}"""
    src = ast.unparse(expr)
    for name, held in taken.items():
        if held == src:
            return name
    words = [w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", src) if w not in ("self", "np")]
    base = "_".join(w.strip("_") for w in words[:3] if w.strip("_")).lower() or "value"
    if base[0].isdigit() or base == "key" or keyword.iskeyword(base):
        base = f"v_{base}"
    name, i = base, 2
    while name in taken:
        name, i = f"{base}_{i}", i + 1
    taken[name] = src
    return name


def template(node):
    """(template, {name: source of its value}) of a literal or f-string, None where it needs a person"""
    esc = lambda s: s.replace("{", "{{").replace("}", "}}")
    if isinstance(node, ast.Constant):
        return esc(node.value), {}
    text, values = [], {}
    for v in node.values:
        if isinstance(v, ast.Constant):
            text.append(esc(v.value))
            continue
        spec = ""
        if v.format_spec is not None:
            if not all(isinstance(s, ast.Constant) for s in v.format_spec.values):
                return None
            spec = "".join(s.value for s in v.format_spec.values)
        conv = "" if v.conversion == -1 else f"!{chr(v.conversion)}"
        text.append("{" + _field(v.value, values) + conv + (f":{spec}" if spec else "") + "}")
    return "".join(text), values


def _key(text, catalog):
    words = re.findall(r"[a-z0-9]+", re.sub(r"\{[^{}]*\}", " ", text.lower()))
    base = "_".join(words[:6]) or "text"
    if not base[0].isalpha() or keyword.iskeyword(base):
        base = f"s_{base}"
    key, i = base, 2
    while key in catalog and catalog[key] != text:
        key, i = f"{base}_{i}", i + 1
    return key


def area_of(path):
    """The catalog of a source file: its package's name, "top" for rpps's own modules"""
    parts = path.resolve().relative_to(SRC).parts
    return parts[0] if len(parts) > 1 else "top"


def load(area):
    """{key: template} of an English catalog, read from its file"""
    path = CATALOGS / f"{area}.py"
    if not path.exists():
        return {}
    return {t.id: n.value.value for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) for t in n.targets}


def entry(key, text):
    """The line (or lines, where it is long) a catalog holds a string in"""
    q = lambda s: json.dumps(s, ensure_ascii=False)
    one = f"{key} = {q(text)}\n"
    if len(one) <= 120:
        return one
    parts, line = [], ""
    for word in re.findall(r"\S*\s*", text):
        if line and len(q(line + word)) > 112:
            parts.append(line)
            line = ""
        line += word
    parts.append(line)
    return f"{key} = (\n" + "".join(f"    {q(p)}\n" for p in parts if p) + ")\n"


def files(paths):
    for p in (Path(x) for x in paths) if paths else [SRC]:
        for f in sorted(p.rglob("*.py")) if p.is_dir() else [p]:
            rel = f.resolve().relative_to(SRC)
            if rel.parts[0] != "_strings" and rel.name != "__main__.py": # (run with -m, it has no module name to find by)
                yield f


def _header(tree, path):
    """(line to insert before, the lines): the import and the module's `_s`"""
    depth = len(path.resolve().relative_to(SRC).parts)
    line = 1
    for n in tree.body:
        doc = isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and n is tree.body[0]
        if doc or isinstance(n, (ast.Import, ast.ImportFrom)):
            line = n.end_lineno + 1
        else:
            break
    return line, f"from {'.'*depth} import _strings\n_s = _strings.of(__name__)\n"


def move(path):
    """Move what can be moved out of one file. (moved, left)"""
    source = path.read_text()
    tree = ast.parse(source)
    found = find(tree)
    if not found:
        return 0, 0
    ready = "_strings.of(__name__)" in source
    if not ready and any(isinstance(n, (ast.Name, ast.arg)) and "_s" in (getattr(n, "id", None), getattr(n, "arg", None))
                         for n in ast.walk(tree)):
        print(f"{path}: has a name `_s` of its own", file=sys.stderr)
        return 0, len(found)
    area = area_of(path)
    common, catalog, new = load("common"), load(area), {}
    data = source.encode()
    starts = [0]
    for ln in data.splitlines(keepends=True):
        starts.append(starts[-1] + len(ln))
    edits, left = [], 0
    for f in found:
        t = template(f.node)
        if t is None:
            left += 1
            continue
        text, values = t
        key = next((k for held in (catalog, common) for k, v in held.items() if v == text), None)
        if key is None:
            key = _key(text, {**common, **catalog})
            catalog[key] = new[key] = text
        call = f"_s.{key}(" + ", ".join(f"{k}={v}" for k, v in values.items()) + ")"
        edits.append((starts[f.node.lineno - 1] + f.node.col_offset, starts[f.node.end_lineno - 1] + f.node.end_col_offset, call))
    for a, b, call in reversed(edits):
        data = data[:a] + call.encode() + data[b:]
    out = data.decode()
    if edits and not ready:
        line, lines = _header(tree, path)
        rows = out.splitlines(keepends=True)
        out = "".join(rows[:line - 1]) + lines + "".join(rows[line - 1:])
    ast.parse(out)
    if edits:
        path.write_text(out)
    if new:
        target = CATALOGS / f"{area}.py"
        head = target.read_text() if target.exists() else f'"""Strings of the {area} package (rpps._strings)"""\n\n'
        target.write_text(head + "".join(entry(k, v) for k, v in new.items()))
    return len(edits), left


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="count", choices=("count", "ls", "move"))
    ap.add_argument("paths", nargs="*")
    args = ap.parse_args(argv)
    if args.command == "move":
        moved = left = 0
        for f in files(args.paths):
            m, n = move(f)
            moved, left = moved + m, left + n
        print(f"moved {moved}, left for hand {left}")
        return
    counts = Counter()
    for f in files(args.paths):
        for x in find(ast.parse(f.read_text())):
            rel = f.resolve().relative_to(SRC)
            counts[rel.parts[0].removesuffix(".py")] += 1
            if args.command == "ls":
                print(f"{f}:{x.node.lineno}: {x.kind}: {ast.unparse(x.node)[:140]}")
    if args.command == "count":
        for name, n in counts.most_common():
            print(f"{n:5}  {name}")
    print(f"{sum(counts.values())} in the code")


if __name__ == "__main__":
    main()
