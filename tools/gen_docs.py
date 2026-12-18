"""Generate the parts of the documentation that come from the code: API pages, profile pages and the llms files

    python tools/gen_docs.py             # writes docs/api/, docs/profiles/, docs/reference/, docs/llms.txt, docs/llms-full.txt
    python tools/gen_docs.py --check     # exits 1 if zensical.toml's nav disagrees with the packages or the profiles

`python tools/builder.py -d` runs this, then `zensical build`. Zensical runs no MkDocs plugins (gen-files), so the pages that
render each package (`::: rpps.<pkg>`, mkdocstrings) are written here, one per top-level package; a nested package gets
its own block on its parent's page, so nothing renders twice.

A profile page per family holds each shipped profile's flow chart (rp.profile.chart): it imports rpps and builds every
profile with its default params, so a profile that no longer builds fails here. The user's own definitions
($RPPS_CONFIG) are never read.

The reference pages are lists the code already holds: the command line from its parser, the environment variables from
rpps._env.

llms.txt (llmstxt.org) lists the pages; llms-full.txt is AGENTS.md, every public package's docstring and a one-line
signature and summary of every public class and function, so an agent can read the whole library in one file.
"""
import argparse
import ast
import contextlib
import html
import os
import pathlib
import re
import sys

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "rpps"
DOCS = ROOT / "docs"
SITE = "https://anonoei.github.io/RPPS"

# Top-level packages in the order data runs through them (rpps, Where things are), then the support packages
ORDER = ["source", "signal", "sync", "wave", "symbol", "code", "link", "profile", "parallel", "sequence", "plan",
         "analysis", "base", "math", "utils", "viz", "ui"]
# Private modules worth reading: rendered on the rpps page
ROOT_EXTRA = ["rpps._effort", "rpps.errors"]
NO_PAGE = ["cli"] # The command line: `rpps --help` and the guides document it, not the API pages


def public(name):
    return not name.startswith("_")


def packages(top=SRC):
    """Public packages directly below `top`"""
    return sorted(p for p in top.iterdir() if p.is_dir() and public(p.name) and p.name not in NO_PAGE
                  and (p / "__init__.py").exists())


def modname(path):
    return ".".join(path.relative_to(SRC.parent).with_suffix("").parts).removesuffix(".__init__")


def own_members(pkg):
    """What a package's own page block renders: its modules and what its __init__ defines (not nested packages)"""
    mods = [f.stem for f in sorted(pkg.glob("*.py")) if public(f.stem)]
    tree = ast.parse((pkg / "__init__.py").read_text(encoding="utf-8"))
    defs = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and public(n.name)]
    return mods + defs


def block(pkg):
    members = own_members(pkg)
    lines = [f"::: {modname(pkg / '__init__.py')}", "    options:", "      show_submodules: true"]
    lines.append("      members: " + ("[" + ", ".join(members) + "]" if members else "false"))
    out = ["\n".join(lines)]
    for sub in packages(pkg):
        out += block(sub)
    return out


def first_line(doc):
    """The first paragraph, on one line"""
    para = (doc or "").strip().split("\n\n")[0]
    return " ".join(line.strip() for line in para.split("\n"))


def first_sentence(doc):
    line = first_line(doc)
    m = re.search(r"(?<=[a-z0-9)`])\. ", line)
    return line[:m.start() + 1] if m else line


def docstring(path):
    return ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""


def named(name):
    """Front matter titling a package's page: with none, the site capitalizes the file's name ("Ui", "Rpps")"""
    return f"---\ntitle: {name}\n---\n\n"


def api_pages(docs=DOCS):
    tops = {p.name: p for p in packages()}
    missing = set(tops) - set(ORDER)
    if missing:
        sys.exit(f"gen_docs: add {sorted(missing)} to ORDER")
    out = docs / "api"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.md"):
        old.unlink()
    rows = ["| Package | What it is |", "|---|---|", f"| [rpps](rpps.md) | {first_line(docstring(SRC / '__init__.py'))} |"]
    root = ["::: rpps\n    options:\n      members: false"] + [f"::: {m}" for m in ROOT_EXTRA]
    (out / "rpps.md").write_text(named("rpps") + "\n\n".join(root) + "\n", encoding="utf-8")
    for name in ORDER:
        pkg = tops[name]
        (out / f"{name}.md").write_text(named(name) + "\n\n".join(block(pkg)) + "\n", encoding="utf-8")
        rows.append(f"| [rpps.{name}]({name}.md) | {first_line(docstring(pkg / '__init__.py'))} |")
    with shipped(): # (importing rpps registers the step kinds)
        from rpps.profile import steps
        (out / "steps.md").write_text(steps.reference() + "\n", encoding="utf-8")
        from rpps import _definitions_doc
        (out / "keys.md").write_text(_definitions_doc.markdown() + "\n", encoding="utf-8")
    rows.insert(rows.index(next(r for r in rows if r.startswith("| [rpps.profile]"))) + 1,
                "| [Profile steps](steps.md) | Every step kind and sync method, and the keys it takes |")
    rows.insert(2, "| [Definition keys](keys.md) | What each resource's definitions take, type by type |")
    (out / "index.md").write_text("# API reference\n\nEvery public package, rendered from its docstrings. The design "
                                  "(model, categories, contracts, streaming rules) is [rpps.base](base.md).\n\n"
                                  + "\n".join(rows) + "\n", encoding="utf-8")


# ---- profile pages

@contextlib.contextmanager
def shipped():
    """rpps searching only the definitions it ships: the pages are published"""
    from rpps import _config
    saved = _config.state()
    _config.restore(_config.SHIPPED_ONLY)
    try:
        yield _config
    finally:
        _config.restore(saved)


def families():
    """{family: [profile names]} of the shipped profiles"""
    out = {}
    with shipped() as config:
        for group, names in config.ls("profile", all=True).items():
            for n in names:
                name = n if group == "profile" else f"{group}/{n}"
                out.setdefault(name.split("/")[0], []).append(name)
    return {k: sorted(out[k]) for k in sorted(out)}


def escape(text):
    """A definition's text as Markdown: plain, but for the `code spans` it writes"""
    parts = re.split(r"(`[^`|]+`)", " ".join(str(text).split()))
    return "".join(x if i % 2 else re.sub(r"([\\`*_\[\]|#])", r"\\\1", html.escape(x, quote=False))
                   for i, x in enumerate(parts))


def anchor(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def profile_link(ref):
    """A link from a family's page to a profile's section"""
    name = ref.removeprefix("profile/")
    return f"[{name}]({name.split('/')[0]}.md#{anchor(name)})"


def table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def profile_section(name, chart):
    from rpps.profile._chart_render import needs
    d = chart.data
    out = [f"## {name} {{ #{anchor(name)} }}"]
    if d["comment"]:
        out.append(escape(d["comment"]))
    if d["standard"]:
        out.append(f"Reference: {escape(d['standard'])}")
    for key, label in (("parents", "Extends"), ("children", "Extended by")):
        if d[key]:
            out.append(f"{label}: " + ", ".join(profile_link(r) for r in d[key]))
    if d["abstract"]:
        return "\n\n".join(out + ["Abstract"])
    if d["link"]:
        out.append(table(("Link", ""), [(escape(k), escape(", ".join(v))) for k, v in d["link"].items()]))
    if needs(d):
        out.append(table(("Needs", ""), [(escape(k), escape(v)) for k, v in needs(d)]))
    if d["params"]:
        rows = []
        for p in d["params"]:
            note = [p["comment"]] if p["comment"] else []
            if "choices" in p:
                note.append("one of " + ", ".join(str(c) for c in p["choices"]))
            rows.append((f"`{p['name']}`", escape("" if p["value"] is None else p["value"]), escape("; ".join(note))))
        out.append(table(("Param", "Value", ""), rows))
    flow = type(chart)({**d, "requires": {}}).mermaid() # (the needs are the table above)
    out.append(f"```mermaid\n{flow}```")
    out.append(f"[Full-size chart](html/{anchor(name)}.html)")
    if d["kinds"]:
        out.append("Messages: " + ", ".join(f"`{k}` (step {escape(s)})" for k, s in d["kinds"].items()))
    if d["uses"]:
        defs = [f"    - `{r}` {escape(d['definitions'].get(r, {}).get('about', ''))}".rstrip() for r in d["uses"]]
        out.append('??? note "Definitions used"\n\n' + "\n".join(defs))
    return "\n\n".join(out)


def profile_pages(docs=DOCS, only=None):
    """docs/profiles/: an index and a page per family (only: these families)"""
    out = docs / "profiles"
    (out / "html").mkdir(parents=True, exist_ok=True)
    for old in [*out.glob("*.md"), *out.glob("html/*.html")]:
        old.unlink()
    todo = {k: v for k, v in families().items() if only is None or k in only}
    rows = []
    with shipped():
        import rpps as rp
        for family, names in todo.items():
            sections = []
            for name in names:
                chart = rp.profile.chart(name)
                if "error" in chart.data:
                    sys.exit(f"gen_docs: profile {name} does not build: {chart.data['error']}")
                sections.append(profile_section(name, chart))
                if not chart.data["abstract"]:
                    (out / "html" / f"{anchor(name)}.html").write_text(chart.html(), encoding="utf-8")
                about = first_sentence(chart.data["comment"])
                rows.append((f"[{name}]({family}.md#{anchor(name)})", escape(about)))
            (out / f"{family}.md").write_text("\n\n".join([f"# {family}"] + sections) + "\n", encoding="utf-8")
    (out / "index.md").write_text("# Shipped profiles\n\n" + table(("Profile", ""), rows) + "\n", encoding="utf-8")


# ---- reference pages

def cli_reference():
    """Every command's help, as `rpps <command> --help` prints it"""
    saved = {k: os.environ.get(k) for k in ("COLUMNS", "NO_COLOR", "PYTHON_COLORS")}
    os.environ.update(COLUMNS="100", NO_COLOR="1", PYTHON_COLORS="0") # the same page from any terminal
    try:
        with shipped():
            from rpps.cli import parser
            top = parser()
            sub = next(a for a in top._actions if isinstance(a, argparse._SubParsersAction))
            summary = {a.dest: a.help for a in sub._choices_actions}
            out = ["# Command line", "", "`rpps <command>` (or `python -m rpps <command>`). Each command's `--help`, "
                   "from the parser itself.", "", "| Command | What it does |", "|---|---|"]
            out += [f"| [`rpps {n}`](#rpps-{n}) | {escape(summary.get(n, ''))} |" for n in sub.choices]
            for n, command in sub.choices.items():
                out += ["", f"## rpps {n}", "", "```text", command.format_help().rstrip(), "```"]
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return "\n".join(out) + "\n"


def environment_reference():
    from rpps._env import VARIABLES
    rows = [f"| `{name}` | {escape(what)} |" for name, what in sorted(VARIABLES.items())]
    return "\n".join(["# Environment variables", "", "Every variable RPPS reads. wgpu has its own "
                      "(`WGPU_BACKEND_TYPE`, `WGPUPY_WGPU_ADAPTER_NAME`), and `OPENBLAS_NUM_THREADS=1` stops OpenBLAS "
                      "spinning between calls, which can slow everything around it.", "",
                      "| Variable | Effect |", "|---|---|", *rows]) + "\n"


def reference_pages(docs=DOCS):
    out = docs / "reference"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.md"):
        old.unlink()
    (out / "cli.md").write_text(cli_reference(), encoding="utf-8")
    (out / "environment.md").write_text(environment_reference(), encoding="utf-8")


# ---- nav

def api_order():
    """The API pages in the nav's order: the packages"""
    return ORDER


def sections():
    """The nav's lists that follow from the code (the steps' and definitions' keys stay under api/, where links know them)"""
    return (("Profiles", ["profiles/index.md"] + [f"profiles/{n}.md" for n in families()]),
            ("Reference", ["reference/cli.md", "reference/environment.md", "api/keys.md", "api/steps.md"]),
            ("API", ["api/index.md", "api/rpps.md"] + [f"api/{n}.md" for n in api_order()]))


def nav(section):
    """The pages zensical.toml's nav lists in a section"""
    cfg = tomllib.loads((ROOT / "zensical.toml").read_text(encoding="utf-8"))
    for entry in cfg["project"]["nav"]:
        if section in entry:
            return [p if isinstance(p, str) else next(iter(p.values())) for p in entry[section]]
    return []


def check_nav():
    ok = True
    for section, want in sections():
        if nav(section) != want:
            print(f"zensical.toml nav {section} should be:\n" + "\n".join(f'    "{p}",' for p in want))
            ok = False
    return ok


def fix_nav():
    """zensical.toml's generated lists written as they should be (a new profile family is a page the nav must list)"""
    path = ROOT / "zensical.toml"
    text = path.read_text(encoding="utf-8")
    for section, want in sections():
        m = re.search(r'(\{ "%s" = \[\n)(.*?)(  \] \})' % section, text, re.S)
        if m:
            text = text[:m.start(2)] + "".join(f'    "{p}",\n' for p in want) + text[m.start(3):]
    path.write_text(text, encoding="utf-8")


# ---- llms files

def signature(node):
    a = node.args
    names = [x.arg for x in a.posonlyargs + a.args if x.arg not in ("self", "cls")]
    if a.vararg:
        names.append("*" + a.vararg.arg)
    elif a.kwonlyargs:
        names.append("*")
    names += [x.arg for x in a.kwonlyargs]
    if a.kwarg:
        names.append("**" + a.kwarg.arg)
    return "(" + ", ".join(names) + ")"


def summaries(path):
    """`name(args): first docstring line` for each public class and function a module defines"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and public(n.name):
            if isinstance(n, ast.ClassDef):
                init = next((b for b in n.body if isinstance(b, ast.FunctionDef) and b.name == "__init__"), None)
                sig = signature(init) if init else ""
            else:
                sig = signature(n)
            out.append(f"- {n.name}{sig}: {first_sentence(ast.get_docstring(n))}".rstrip(": "))
    return out


def walk(pkg):
    """Every public module of a package, the package first"""
    yield pkg / "__init__.py"
    for f in sorted(pkg.glob("*.py")):
        if public(f.stem) and f.stem != "settings": # tuning values: in the API pages, one line in AGENTS.md
            yield f
    for sub in packages(pkg):
        yield from walk(sub)


def pages():
    cfg = tomllib.loads((ROOT / "zensical.toml").read_text(encoding="utf-8"))
    def flat(items, section=""):
        for it in items:
            for title, val in it.items() if isinstance(it, dict) else [(None, it)]:
                if isinstance(val, list):
                    yield from flat(val, title)
                else:
                    yield section, title, val
    return list(flat(cfg["project"]["nav"]))


def h1(path):
    m = re.search(r"^# (.+)$", path.read_text(encoding="utf-8"), re.M)
    return m.group(1) if m else path.stem


def llms(docs=DOCS):
    lines = ["# RPPS", "", "> RPPS (RF Parameter Processor Suite): receive, transmit and reverse-engineer radio "
             "signals in Python, from samples to packets. "
             "Operators (`*` encode, `/` decode, `+` DSP stage) on data that carries its rates and stream state; whole "
             "signals as JSON profiles; blind analysis of unknown signals.", "",
             f"- [llms-full.txt]({SITE}/llms-full.txt): AGENTS.md, every package docstring and every public signature in one file",
             "- [AGENTS.md](https://github.com/Anonoei/RPPS/blob/main/AGENTS.md): orientation for agents working on the code", ""]
    groups = {}
    for sec, title, page in pages():
        if page.startswith(("api/", "profiles/", "reference/")): # generated: listed below
            continue
        url = f"{SITE}/" + re.sub(r"(index)?\.md$", "", page) + ("/" if page not in ("index.md",) and not page.endswith("index.md") else "")
        groups.setdefault(sec or "Docs", []).append(f"- [{title or h1(DOCS / page)}]({url.replace('//', '/').replace(':/', '://')})")
    for sec, items in groups.items():
        lines += ["", f"## {sec}", ""] + items
    lines += ["", "## Profiles", "", f"- [Shipped profiles]({SITE}/profiles/)"]
    lines += ["", "## Reference", ""] + [f"- [{title}]({SITE}/{page}/)" for title, page in
              (("Command line", "reference/cli"), ("Environment variables", "reference/environment"),
               ("Definition keys", "api/keys"), ("Profile steps", "api/steps"))]
    lines += ["", "## API", "", f"- [API reference]({SITE}/api/): every package, rendered from its docstrings"]
    for name in ["rpps"] + [f"rpps.{n}" for n in ORDER]:
        path = SRC / "__init__.py" if name == "rpps" else SRC / name.split(".")[1] / "__init__.py"
        page = "rpps" if name == "rpps" else name.split(".")[1]
        lines.append(f"- [{name}]({SITE}/api/{page}/): {first_line(docstring(path))}")
    (docs / "llms.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    full = [(ROOT / "AGENTS.md").read_text(encoding="utf-8").rstrip(), "", "# Package docstrings and public API", "",
            "One section per module: the package's docstring in full, then `name(args): summary` per public class and "
            "function. Module docstrings other than packages' are summarized to their first line.", ""]
    mods = [SRC / "__init__.py", SRC / "_effort.py"] + [m for n in ORDER for m in walk(SRC / n)]
    for path in mods:
        name = modname(path)
        doc = docstring(path)
        full.append(f"## {name}")
        full.append("")
        if path.name == "__init__.py" or name == "rpps._effort":
            full.append(re.sub(r"^(#+) ", r"#\1 ", doc.strip(), flags=re.M))   # below this module's heading
        elif doc:
            full.append(first_line(doc))
        items = summaries(path)
        if items:
            full += [""] + items
        full.append("")
    text = re.sub(r"\bsettings\.\w+\.(?=[A-Z])", "", "\n".join(full)) # a tuning value by its name: the budget is tight
    (docs / "llms-full.txt").write_text(text.rstrip() + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="only check zensical.toml's API nav")
    a = ap.parse_args(argv)
    if a.check:
        sys.exit(0 if check_nav() else 1)
    api_pages()
    profile_pages()
    reference_pages()
    llms()
    if not check_nav():
        fix_nav() # (a new family: its page is listed in order)
        print("zensical.toml nav rewritten")
        if not check_nav():
            sys.exit(1)
    print(f"wrote {DOCS / 'api'}, {DOCS / 'profiles'}, {DOCS / 'reference'}, {DOCS / 'llms.txt'}, {DOCS / 'llms-full.txt'}")


if __name__ == "__main__":
    main()
