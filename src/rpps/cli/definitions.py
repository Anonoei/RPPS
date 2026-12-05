"""ls, steps, keys, schema, show, check, graph, fmt, gen-ldpc: the definitions (rpps.cli)"""
import json
import re
import shutil
import sys
from pathlib import Path
from .common import CATEGORIES, _show, _params

def cmd_ls(args):
    import rpps as rp
    width = min(shutil.get_terminal_size((100, 20)).columns, 120)
    if not rp._config.current._SHIPPED:
        print(f"Only the user's definitions ($RPPS_CONFIG_SHIPPED=0): {', '.join(str(r) for r in rp._config.roots()) or 'none'}")
    if len(rp.config_paths()) > rp._config.current._SHIPPED: # (the user's own: their names)
        print("Config paths: " + ", ".join(f"{n} ({r})" for n, r in rp.config_paths()))
    if rp.selected_paths():
        print(f"Searches try only the paths {', '.join(rp.selected_paths())} and what their definitions use "
              "($RPPS_SELECT_PATHS)")
    if args.path:
        try:
            found = rp._config.in_path(args.path, all=args.all)
        except rp.errors.ConfigError as e:
            print(e, file=sys.stderr)
            return 1
        _show(f"In {args.path}", found, width)
        return 0
    if rp._config.selected_tags():
        print(f"Searches try only tags {', '.join(rp._config.selected_tags())} and untagged definitions ($RPPS_SELECT_TAGS)")
    if args.tags:
        used = rp.tagged()
        _show("Tags  (python -m rpps ls --tag <tag>)", {t: [f"{v.get('comment', '')} ({sum(len(r) for r in used.get(t, {}).values())})"]
                                                      for t, v in rp.tags().items()}, width)
        return 0
    if args.tag:
        _show(f"Tagged {args.tag}  (rp.tagged({args.tag!r}))", rp.tagged(args.tag, all=args.all), width)
        return 0
    if args.all or args.blind:
        for name in args.category or [c for c in CATEGORIES if c in rp._config.domains()]:
            _show(name, rp._config.ls(name, all=args.all, blind=args.blind), width)
        return 0
    for name in args.category or CATEGORIES:
        title, fn = CATEGORIES[name]
        _show(title, fn(rp), width)
    return 0

def cmd_steps(args):
    """The step kinds a profile's "steps" can name, by category, and the methods of the sync kinds that have them; with a
    category (a kind, a method), what each takes"""
    from rpps.profile import steps
    width = min(shutil.get_terminal_size((100, 20)).columns, 120)
    if args.category:
        from rpps.errors import ConfigError
        try:
            print(steps.describe(args.category, args.kind, args.method, width), end="")
        except ConfigError as e:
            print(e, file=sys.stderr)
            return 1
        return 0
    print("A profile step is {\"<category>\": \"<kind>\", ...}, in receive order (python -m rpps show profile/<family>/<mode> for examples):")
    _show("Step kinds", steps.kinds(), width)
    _show("Sync methods  (\"method\" on the step, or \"defaults\": {\"timing\": {\"method\": ...}})",
          {k: steps.methods(k) for k in sorted(steps.METHODS)}, width)
    return 0

def cmd_keys(args):
    """The keys a resource's definitions take, by type (rpps._config.declare_definition)"""
    import rpps as rp
    from rpps import _definitions_doc as D
    width = min(shutil.get_terminal_size((100, 20)).columns, 120)
    if args.resource is None:
        print("Resources (rpps keys <resource> [<type>]):  profile, " + ", ".join(D._title(*k) for k in D.kinds()))
        return 0
    if args.resource == "profile":
        from rpps.profile._schema import keys_text
        print(keys_text(width), end="")
        return 0
    try:
        print(D.text(args.resource, args.type, width), end="")
    except rp.errors.ConfigError as e:
        print(e, file=sys.stderr)
        return 1
    return 0

def cmd_schema(args):
    """A JSON Schema of profile definitions (the step kinds and the keys they declare: rpps.profile.schema), or of a
    resource's ("fec/block": its declared keys). --all DIR writes every one"""
    import rpps as rp
    from rpps import _definitions_doc as D
    if args.all:
        out = Path(args.all)
        out.mkdir(parents=True, exist_ok=True)
        for domain, base in D.kinds():
            name = D._title(domain, base)
            (out / f"{name.replace('/', '-')}.schema.json").write_text(json.dumps(D.schema(name), indent=1) + "\n")
        (out / "profile.schema.json").write_text(json.dumps(rp.profile.schema(), indent=1) + "\n")
        print(out)
        return 0
    try:
        schema = rp.profile.schema() if args.resource in (None, "profile") else D.schema(args.resource)
    except rp.errors.ConfigError as e:
        print(e, file=sys.stderr)
        return 1
    text = json.dumps(schema, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n")
        print(args.out)
    else:
        print(text)
    return 0

def cmd_show(args):
    """Print a definition: its file and its JSON (any resource, by path: fec/block/rs/204_188)"""
    from rpps import _config
    domain, _, rest = args.ref.strip("/").partition("/")
    if domain not in _config.domains() or not rest:
        print(f"{args.ref}: give <resource>/<name>, resource one of {_config.domains()}", file=sys.stderr)
        return 1
    file = _config.find(domain, rest)
    if file is None:
        print(f"{args.ref}: not found{_config.hint(domain, rest, _config.ls(domain))}", file=sys.stderr)
        return 1
    v = _config._variant(file)
    where = f"a variant in {v[0]}" if v is not None else str(file)
    extended = "  (extends applied)" if "extends" in _config.read_raw(file) else ""
    obj = _config.expand(file)
    base = obj.get("base")
    if args.param:
        try:
            obj = _config.resolve_file(file, _params(args.param), args.ref)
        except _config.ConfigError as e:
            print(e, file=sys.stderr)
            return 1
    obj.pop("define", None) # (its values are put where they are used)
    obj.pop("base", None) # (the folder says it: what is printed can be saved as a file)
    print(f"# {where}{extended}  (loader: {base})")
    print(_config.format_json(obj))
    return 0

def _check_folder(rp, root):
    """Every definition of a config directory at once: what is wrong, and the profiles a blind search never names"""
    rp.add_config_path(root)
    files = [f for f in sorted(root.rglob("*.json")) if len(f.relative_to(root).parts) > 1]
    bad = 0
    for f in files:
        rel = f.relative_to(root).with_suffix("")
        ref = "/".join(rel.parts[1:]) if rel.parts[0] == "profile" else rel.as_posix()
        try:
            r = rp.profile.check(ref)
        except (FileNotFoundError, rp.errors.ConfigError) as e:
            bad += 1
            print(f"{rel.as_posix()}: error: {e}")
            continue
        bad += not r.ok
        for kind, items in (("error", r.errors), ("warning", r.warnings)):
            for x in items:
                print(f"{rel.as_posix()}: {kind}: {x}")
        if r.unreachable:
            print(f"{rel.as_posix()}: note: a blind search never names it: {r.unreachable}")
    print(f"{len(files)} definitions, {bad} with errors")
    return 1 if bad else 0

def cmd_check(args):
    """Whether a definition is right: every variant's errors and unused keys, the steps, and with --loopback what a
    transmission of random bytes gives back (rpps.profile.check)"""
    import rpps as rp
    if Path(args.ref).is_dir():
        return _check_folder(rp, Path(args.ref))
    try:
        r = rp.profile.check(args.ref, loopback=args.loopback, data_bytes=args.bytes, **_params(args.param))
    except (FileNotFoundError, rp.errors.ConfigError) as e:
        print(e, file=sys.stderr)
        return 1
    print(r.text())
    return 0 if r.ok else 1

def cmd_graph(args):
    """A definition's flow chart (rp.profile.chart): a tree, or --mermaid, --html FILE, --json"""
    import rpps as rp
    try:
        c = rp.profile.chart(args.ref, **_params(args.param))
    except (FileNotFoundError, rp.errors.ConfigError) as e:
        print(e, file=sys.stderr)
        return 1
    if args.html:
        Path(args.html).write_text(c.html())
        print(args.html)
    elif args.mermaid:
        print(c.mermaid(), end="")
    elif args.json:
        print(c.json())
    else:
        print(c.text(min(shutil.get_terminal_size((110, 20)).columns, 130)), end="")
    return 0

def cmd_fmt(args):
    """Rewrite config/**/*.json in the house style; with --check only list the files that would change. A "base" the
    folder says too is taken out (one the folder contradicts is an error: move the file)"""
    import rpps # noqa: F401 (registers every resource's loaders)
    from rpps._config import PATH_CONFIG, format_json, join_comments, domains, file_obj
    root = Path(args.dir) if args.dir else PATH_CONFIG
    changed, bad, why = [], [], {}
    for f in sorted(root.rglob("*.json")):
        obj = json.loads(f.read_text())
        rel = f.relative_to(root).with_suffix("").parts
        if isinstance(obj, dict) and "base" in obj and len(rel) > 1 and rel[0] in domains():
            try:
                obj = file_obj(rel[0], rel[1:], obj)
            except Exception as e:
                bad.append(f"{f.relative_to(root)}: {e}")
                continue
        text = format_json(obj) + "\n"
        assert join_comments(json.loads(text)) == join_comments(obj), f # (a long comment is cut into lines)
        if text != f.read_text():
            changed.append(f)
            why[f] = 'has "base" (the folder says it)' if '"base"' in f.read_text() and "base" not in obj else "style"
            if not args.check:
                f.write_text(text)
    for f in changed:
        print(f"{f.relative_to(root)}" + (f": {why[f]}" if args.check else ""))
    for b in bad:
        print(b, file=sys.stderr)
    return 1 if bad or (changed and args.check) else 0

_LDPC_RATES = {"B1": "1_4", "B2": "1_3", "B3": "2_5", "B4": "1_2", "B5": "3_5", "B6": "2_3", "B7": "3_4", "B8": "4_5",
               "B9": "5_6", "B10": "8_9", "B11": "9_10"}

def _ldpc_parse(text):
    out = {}
    for m in re.finditer(r"struct DVB_S2_TABLE_(\w+)\s*\{(.*?)\n\};", text, re.S):
        body = m.group(2)

        def arr(name):
            a = re.search(name + r"\[\]\s*=\s*\{(.*?)\};", body, re.S)
            return [int(x) for x in re.findall(r"\d+", a.group(1))] if a else None

        def const(n):
            return int(re.search(rf"static const int {n} = (\d+);", body).group(1))

        out[m.group(1)] = dict(M=const("M"), N=const("N"), K=const("K"), DEG=arr("DEG"), LEN=arr("LEN"), POS=arr("POS"))
    return out

def _ldpc_rows(t):
    pos, out = iter(t["POS"]), []
    for deg, n in zip(t["DEG"], t["LEN"]):
        if deg == 0:
            break
        for _ in range(n):
            out.append([next(pos) for _ in range(deg)])
    return out

def cmd_gen_ldpc(args):
    """Turn DVB-S2 LDPC parity address tables (EN 302 307 annex B/C) into config/fec/block/ldpc files

    The input is xdsopl/LDPC's dvb_s2_tables.hh (https://github.com/xdsopl/LDPC). It is read as data, never executed.
    """
    from rpps._config import PATH_CONFIG, format_json
    tables = _ldpc_parse(Path(args.tables).read_text())
    root = Path(args.out) if args.out else PATH_CONFIG / "fec" / "block" / "ldpc"
    root.mkdir(parents=True, exist_ok=True)
    for i in args.ids or ["B5", "B7"]:
        t = tables[i]
        r = _ldpc_rows(t)
        assert len(r) * t["M"] == t["K"], (i, len(r), t["K"])
        name = f"dvbs2_64800_{_LDPC_RATES[i]}"
        obj = {"extends": "dvbs2_64800",
               "comment": f"DVB-S2 normal frame LDPC rate {_LDPC_RATES[i].replace('_', '/')}: parity address table B.{i[1:]} of EN 302 307",
               "k": t["K"], "table": r}
        obj.update({key: v for key, v, parent in (("n", t["N"], 64800), ("group", t["M"], 360)) if v != parent})
        (root / f"{name}.json").write_text(format_json(obj) + "\n")
        print(name, "rows", len(r), "k", t["K"])
    return 0

def add_ls(sub):
    p_ls = sub.add_parser("ls", help="list the definitions there are, by resource")
    p_ls.add_argument("category", nargs="*", choices=list(CATEGORIES), help="limit output to these categories (default: all)")
    p_ls.add_argument("--tag", help="only the definitions with this tag (a standard or system: dvb-s2, ccsds, ...), across every resource")
    p_ls.add_argument("--path", help="only the definitions of this config path (its name; builtin: the shipped ones)")
    p_ls.add_argument("--tags", action="store_true", help="list the tags and how many definitions carry each")
    p_ls.add_argument("--all", action="store_true", help="also the abstract parents other definitions extend")
    p_ls.add_argument("--blind", action="store_true",
                      help="only what the blind tools (survey, identify, solve) try: no examples, only the selected tags ($RPPS_SELECT_TAGS)")
    p_ls.set_defaults(fn=cmd_ls)

def add_steps(sub):
    p_steps = sub.add_parser("steps", help="list the step kinds and sync methods a profile can use")
    p_steps.add_argument("category", nargs="?", help="show the keys of this category's kinds (signal, sync, wave...)")
    p_steps.add_argument("kind", nargs="?", help="of this kind")
    p_steps.add_argument("method", nargs="?", help="of this method of a sync kind")
    p_steps.set_defaults(fn=cmd_steps)

def add_keys(sub):
    p_k = sub.add_parser("keys", help="the keys a resource's definitions take: fec/block rs, crc, sequence word")
    p_k.add_argument("resource", nargs="?", help="a resource, or resource/folder (default: list them)")
    p_k.add_argument("type", nargs="?", help="one type of it")
    p_k.set_defaults(fn=cmd_keys)

def add_schema(sub):
    p_sc = sub.add_parser("schema", help="JSON Schemas of definition files, for an editor's completion and hover help")
    p_sc.add_argument("resource", nargs="?", help="profile (default), or a resource: crc, fec/block...")
    p_sc.add_argument("-o", "--out", help="write it here (default: stdout)")
    p_sc.add_argument("--all", metavar="DIR", help="write every resource's schema into this directory")
    p_sc.set_defaults(fn=cmd_schema)

def add_show(sub):
    p_show = sub.add_parser("show", help="print a definition, e.g. fec/block/rs/204_188")
    p_show.add_argument("ref", help="<resource>/<name>")
    p_show.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                        help="fill the params in, this one so (repeatable; the others their defaults)")
    p_show.set_defaults(fn=cmd_show)

def add_check(sub):
    p_ck = sub.add_parser("check", help="whether a definition or profile is right: every error at once, a loopback")
    p_ck.add_argument("ref", help="a profile's name, <resource>/<name>, a .json file, or a config directory")
    p_ck.add_argument("--param", action="append", default=[], metavar="NAME=VALUE", help="a parameter (repeatable)")
    p_ck.add_argument("--loopback", action="store_true", help="transmit random bytes through the profile and receive them")
    p_ck.add_argument("--bytes", type=int, help="--loopback: bytes a send (default: what the profile's \"loopback\" says, "
                      "else 4096)")
    p_ck.set_defaults(fn=cmd_check)

def add_graph(sub):
    p_gr = sub.add_parser("graph", help="what a definition does and needs, as a flow chart: gsm/downlink, crc/crc32_ieee")
    p_gr.add_argument("ref", help="a profile's name, or <resource>/<name>")
    p_gr.add_argument("--param", action="append", default=[], metavar="NAME=VALUE", help="a parameter (repeatable)")
    out = p_gr.add_mutually_exclusive_group()
    out.add_argument("--mermaid", action="store_true", help="a Mermaid flowchart")
    out.add_argument("--html", metavar="FILE", help="write a self-contained page")
    out.add_argument("--json", action="store_true", help="the chart's data")
    p_gr.set_defaults(fn=cmd_graph)

def add_fmt(sub):
    p_fmt = sub.add_parser("fmt", help="rewrite config json files in one style")
    p_fmt.add_argument("dir", nargs="?", help="config directory (default: the shipped config)")
    p_fmt.add_argument("--check", action="store_true", help="only list files that would change, exit 1 if any")
    p_fmt.set_defaults(fn=cmd_fmt)

def add_gen_ldpc(sub):
    p_gen = sub.add_parser("gen-ldpc", help="generate DVB-S2 LDPC config files from dvb_s2_tables.hh")
    p_gen.add_argument("tables", help="path to xdsopl/LDPC dvb_s2_tables.hh")
    p_gen.add_argument("ids", nargs="*", help="table ids, e.g. B5 B7 (default: B5 B7)")
    p_gen.add_argument("--out", help="output directory (default: the shipped config/fec/block/ldpc)")
    p_gen.set_defaults(fn=cmd_gen_ldpc)
