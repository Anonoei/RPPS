"""What the documentation names exists: `rpps` commands and options, `rp.` names, environment variables, script commands,
links and their anchors

test_docs.py runs the Python blocks; this reads the rest. Commands are looked for in code (spans, fences, indented
blocks, and a script's docstring), names anywhere.
"""
import argparse
import ast
import dataclasses
import importlib
import inspect
import re

import pytest
from pysdrlib import options as radio_options

import rpps as rp
from rpps import _config, _env
from rpps.cli import parser
from support.paths import ROOT

pytestmark = pytest.mark.skipif(not (ROOT / "src" / "rpps").is_dir() or not (ROOT / "tools").is_dir(),
                                reason="the source tree (a wheel test has only tests, examples and docs)")

DOCS = ROOT / "docs"
GENERATED = (DOCS / "api", DOCS / "profiles", DOCS / "reference")
PAGES = [p for p in [*(ROOT / n for n in ("README.md", "AGENTS.md", "config/README.md", "tools/README.md")),
                     *sorted(DOCS.rglob("*.md")), *sorted((ROOT / "projects").rglob("*.md"))]
         if p.is_file() and not any(g in p.parents for g in GENERATED) and not p.name.startswith("llms")]
SCRIPTS = [p for top in ("examples", "projects", "tools") for p in sorted((ROOT / top).rglob("*.py"))]
REPOSITORY = "https://github.com/Anonoei/RPPS/"


def name(path):
    return str(path.relative_to(ROOT))


def docstring(path):
    return ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""


def code(path):
    """The lines of a page that are code: fenced and indented blocks, and spans; a script's: its docstring's indented
    lines and spans. A line ending in a backslash is joined to the next"""
    script = path.suffix == ".py"
    text = docstring(path) if script else path.read_text(encoding="utf-8")
    text = re.sub(r"\\\n\s*", " ", text)
    lines, fenced = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif fenced or line.startswith("    "):
            lines.append(line.strip())
        else:
            lines += re.findall(r"`([^`]+)`", line)
    return lines


def commands(path):
    """code(), each line cut where a shell ends a command"""
    return [part for line in code(path) for part in re.split(r"\s#|\s\|\s|&&|;\s", line)]


def subcommands(p):
    return next((a.choices for a in p._actions if isinstance(a, argparse._SubParsersAction)), {})


def options(words):
    return [w.split("=")[0] for w in (w.strip("[](),.:") for w in words) if re.fullmatch(r"--[a-z][\w-]*(=.*)?", w)]


@pytest.mark.parametrize("path", PAGES + SCRIPTS, ids=name)
def test_commands_exist(path):
    top = parser()
    bad = []
    for line in commands(path):
        found = re.match(r"(?:\$ )?(?:\w+=\S+ )*(?:python3? -m )?rpps (.+)", line)
        if not found:
            continue
        words = found[1].split()
        known = subcommands(top)
        if not re.fullmatch(r"[a-z][\w-]*", words[0]):
            continue # rpps --help, rpps <command>
        if words[0] not in known:
            bad.append(f"`{line}`: no command {words[0]}")
            continue
        p, flags = known[words[0]], set(top._option_string_actions)
        for word in words[1:]:
            flags |= set(p._option_string_actions)
            p = subcommands(p).get(word, p)
        flags |= set(p._option_string_actions)
        bad += [f"`{line}`: no option {o}" for o in options(words[1:]) if o not in flags]
    assert not bad, "\n".join(bad)


GONE = {"rp.source.Socket"} # named to say it is no more
BUILT = {"rpps._native"} # the kernels: not there to import until `rpps build`
# rpps.lua's display filter fields: Wireshark's names, not Python's
FILTERS = set(re.findall(r"""["'](rpps\.[\w.]+)""", (ROOT / "src/rpps/source/rpps.lua").read_text(encoding="utf-8")))


def resolves(dotted):
    """Whether `rpps.a.b` is reached by import and attributes (a dataclass's fields count)"""
    obj = rp
    parts = dotted.split(".")
    for i, part in enumerate(parts[1:], 1):
        if hasattr(obj, part):
            obj = getattr(obj, part)
        elif dataclasses.is_dataclass(obj) and part in {f.name for f in dataclasses.fields(obj)}:
            return i == len(parts) - 1
        else:
            try:
                obj = importlib.import_module(".".join(["rpps", *parts[1:i+1]]))
            except ImportError:
                return False
    return True


@pytest.mark.parametrize("path", PAGES + SCRIPTS, ids=name)
def test_python_names_exist(path):
    text = docstring(path) if path.suffix == ".py" else path.read_text(encoding="utf-8")
    # not a path (rpps/source), a shared-memory stream (shm@rpps.ch3), a file (rpps.lua) or a key in quotes; a name
    # followed by * stands for several
    found = re.findall(r"(?<![\w./@\"-])((?:rp|rpps)(?:\.[A-Za-z_]\w*)+)(?![\w*]|\.\*)", text)
    bad = sorted({n for n in found if not n.endswith((".lua", ".py", ".json", ".X", "._")) and n not in GONE | BUILT | FILTERS
                  and not resolves(n)})
    assert not bad, f"no such name: {', '.join(bad)}"


def test_environment_variables_exist():
    """A variable the docs name is read somewhere (the list of them is generated from rpps._env: test_env.py)"""
    read = set(_env.VARIABLES)
    for top in ("src", "csrc", "tests", "tools", "projects", "docker", "setup.py"):
        root = ROOT / top
        for path in [root] if root.is_file() else root.rglob("*"):
            if path.is_file() and path.suffix not in (".md", ".so", ".pyc", ".o"):
                read |= set(re.findall(r"RPPS_[A-Z0-9_]+", path.read_text(encoding="utf-8", errors="ignore")))
    named = {v for p in PAGES for v in re.findall(r"RPPS_[A-Z0-9_]+", p.read_text(encoding="utf-8"))}
    # a trailing underscore is a family (RPPS_SELECT_*)
    unknown = sorted(v for v in named - read if not (v.endswith("_") and any(r.startswith(v) for r in read)))
    assert not unknown, f"documented, read nowhere: {unknown}"


def test_every_resource_is_in_the_table():
    """The table of resources in the guides, against the registry"""
    text = (DOCS / "guide" / "resources.md").read_text(encoding="utf-8")
    table = text[text.index("## Every resource"):].split("\n## ")[0]
    rows = set(re.findall(r"^\| `(\w+)` \|", table, re.M))
    missing, gone = set(_config.domains()) - rows, rows - set(_config.domains())
    assert not missing and not gone, f"no row for {sorted(missing)}; a row for no resource: {sorted(gone)}"


def sources(script):
    """A script's text, with that of the modules of its folder, projects/common and tools that it imports"""
    seen, todo = {}, [script]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen[path] = path.read_text(encoding="utf-8")
        for found in re.findall(r"^\s*(?:from|import) ([\w., ]+)", seen[path], re.M):
            for module in re.split(r"[ ,]+", found):
                todo += [p for d in (path.parent, ROOT / "projects" / "common", ROOT / "tools")
                         if (p := d / f"{module.split('.')[0]}.py").is_file()]
    text = "\n".join(seen.values())
    # --radio, --remote, ... are added by pysdrlib's helper
    return text + inspect.getsource(radio_options) if "add_radio_args" in text else text


@pytest.mark.parametrize("path", PAGES + SCRIPTS, ids=name)
def test_script_commands_run_something(path):
    """`python tools/x.py --y`: the script is there, has a command line, and takes --y"""
    bad = []
    for line in commands(path):
        for script, rest in re.findall(r"python3? +((?:examples|projects|tools)/[\w/]+\.py)(.*)", line):
            rest = re.sub(r"\"[^\"]*\"", "", rest) # a quoted argument's options are another script's
            target = ROOT / script
            if not target.is_file():
                bad.append(f"`{line}`: no {script}")
            elif not script.startswith("examples/") and "__main__" not in target.read_text(encoding="utf-8"):
                bad.append(f"`{line}`: {script} has no command line")
            else:
                text = sources(target)
                bad += [f"`{line}`: {script} has no {o}" for o in options(rest.split())
                        if o != "--help" and not re.search(rf"""["']{o}["']""", text)]
    assert not bad, "\n".join(bad)


def slugs(path):
    """The anchors of a page's headings, as the site (python-markdown) and GitHub make them"""
    out, seen, fenced = set(), {}, False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            fenced = not fenced
        found = None if fenced else re.match(r"#{1,6} +(.+)", line)
        if not found:
            continue
        title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", found[1]).replace("`", "")
        plain = re.sub(r"[^\w\s-]", "", title).strip().lower()
        for slug, sep in ((re.sub(r"[-\s]+", "-", plain), "_"), (re.sub(r"\s", "-", plain), "-")):
            n = seen[slug, sep] = seen.get((slug, sep), -1) + 1
            out.add(f"{slug}{sep}{n}" if n else slug)
    return out


@pytest.mark.parametrize("path", PAGES, ids=name)
def test_links_resolve(path):
    """Relative links and links into this repository: the file is there, and the heading a #anchor names. Pages under
    docs/api, docs/profiles and docs/reference are generated
    (test_docs.test_gen_docs builds them), so only their folder is known"""
    text = re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.S | re.M)
    bad = []
    for link in re.findall(r"\]\(([^)\s]+)\)", re.sub(r"`[^`\n]*`", "x", text)):
        if link.startswith(REPOSITORY):
            found = re.match(r"(?:blob|tree)/main/([^#?]+)", link[len(REPOSITORY):])
            if found and not (ROOT / found[1]).exists():
                bad.append(link)
            continue
        if re.match(r"[a-z]+:", link):
            continue
        target, _, anchor = link.partition("#")
        target = (path.parent / target).resolve() if target else path
        if any(g in target.parents for g in GENERATED):
            continue
        if not target.exists() or anchor and target.suffix == ".md" and anchor not in slugs(target):
            bad.append(link)
    assert not bad, f"broken links: {', '.join(bad)}"
