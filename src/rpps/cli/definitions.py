"""ls, steps, keys, schema, show, check, new, graph, fmt: the definitions (rpps.cli)"""
import json
import shlex
import shutil
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path
from .common import (CATEGORIES, _show, _params, _param_arg, _size, _capture, _capture_args, _front_args, _rate_hint)
from .._definitions_doc import rows as _rows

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
        known, kids = rp.tags(), rp._config.tag_children()
        counts = {}

        def count(t):
            if t not in counts:
                counts[t] = sum(len(r) for r in rp.tagged(t).values())
            return counts[t]
        rows = {}

        def add(t, depth, seen):
            rows[f"{'  '*depth}{t} ({count(t)})"] = [known[t].get("comment", "")] if isinstance(known[t].get("comment", ""), str) \
                else [" ".join(known[t]["comment"])]
            for k in sorted(kids.get(t, [])):
                if k not in seen:
                    add(k, depth + 1, {*seen, t})
        inside = {k for v in kids.values() for k in v}
        for t in sorted(known):
            if t not in inside and t in kids:
                add(t, 0, set())
        loose = [t for t in sorted(known) if t not in inside and t not in kids]
        for t in loose:
            add(t, 0, set())
        _show("Tags  (python -m rpps ls --tag <tag>; a tag with others under it stands for them all, --tag a,b for either)", rows, width)
        return 0
    if args.links or args.link:
        return _ls_links(rp, args, width)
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

def _ls_links(rp, args, width):
    """ls --links: the fields and their values; ls --link FIELD=VALUE: what has them"""
    if args.links:
        used = rp.linked()
        text = lambda c: c if isinstance(c, str) else " ".join(c) # (a long comment is written as lines)
        for field, spec in rp.links().items():
            have = used.get(field, {})
            rows = {}
            for value, v in spec["values"].items():
                said = text(v.get("comment", ""))
                if v.get("in"):
                    said += f" (also found as {', '.join(v['in'])})"
                rows[f"{value} ({len(have.get(value, {}).get('profile', ()))})"] = [said]
            _show(f"{field}  ({text(spec.get('comment', ''))})", rows, width)
        print("\nIn brackets: the profiles that say so. python -m rpps ls --link <field>=<value>")
        return 0
    query = {}
    for given in args.link:
        field, eq, values = given.partition("=")
        if not eq or not values:
            print(f"--link {given}: give it as FIELD=VALUE, such as access=tdma (python -m rpps ls --links)", file=sys.stderr)
            return 1
        query.setdefault(field, []).extend(values.split(","))
    try:
        found = rp.linked(query)
        tagged = rp.tagged(args.tag, all=args.all) if args.tag else None
    except rp.errors.ConfigError as e:
        print(e, file=sys.stderr)
        return 1
    if tagged is not None:
        found = {d: [r for r in refs if r in tagged.get(d, ())] for d, refs in found.items()}
    if args.category:
        found = {d: refs for d, refs in found.items() if d in args.category}
    title = " ".join(args.link) + (f", tagged {args.tag}" if args.tag else "")
    _show(f"Link {title}", {d: refs for d, refs in found.items() if refs}, width)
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
        from rpps.profile import keys_text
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
    if args.vscode is not None:
        return _vscode(args)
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

def _vscode(args):
    """Write every schema into a folder (default .vscode/schemas) and say the VS Code setting that applies each to its
    files: "json.schemas", a block of {"fileMatch", "url"}. A workspace with no settings.json gets one; to an existing one
    (VS Code's may hold comments) the block is printed, to paste in"""
    import rpps as rp
    from rpps import _definitions_doc as D
    out = Path(args.vscode)
    out.mkdir(parents=True, exist_ok=True)
    kinds = D.kinds()
    bases = {}
    for domain, base in kinds:
        bases.setdefault(domain, []).append(base)
    entries = []
    for name, schema in [("profile", rp.profile.schema()), *((D._title(d, b), D.schema(D._title(d, b))) for d, b in kinds)]:
        file = out / f"{name.replace('/', '-')}.schema.json"
        file.write_text(json.dumps(schema, indent=1) + "\n")
        domain, _, base = name.partition("/")
        if not base and bases.get(domain) and domain not in bases[domain] and domain != "profile":
            continue # (only its folders hold definitions)
        # (a resource's own files are those not in the folders under it that have a schema of their own: "!" leaves them out)
        match = [f"{args.root}/{name}/**/*.json"]
        if not base:
            match += [f"!{args.root}/{domain}/{b}/**/*.json" for b in bases.get(domain, ()) if b != domain]
        inside = out.parent.name == ".vscode" and out.name == "schemas"
        url = f"./.vscode/schemas/{file.name}" if inside else file.resolve().as_uri()
        entries.append({"fileMatch": match, "url": url})
    block = json.dumps({"json.schemas": entries}, indent=4)[2:-2]
    settings = out.parent / "settings.json"
    print(f"wrote {len(entries)} schemas to {out}")
    if out.parent.name == ".vscode" and not settings.exists():
        settings.write_text("{\n" + block + "\n}\n")
        print(f"wrote {settings}")
    else:
        print(f'add to VS Code\'s settings.json (your workspace\'s .vscode/settings.json, or the user\'s):\n\n{block}')
    return 0

def _check_folder(rp, root):
    """Every definition of a config directory at once: what is wrong, and the profiles a blind search never names"""
    rp.add_config_path(root)
    files = [f for f in sorted(root.rglob("*.json")) if len(f.relative_to(root).parts) > 1]
    bad = 0
    for f in files:
        rel = f.relative_to(root).with_suffix("")
        if rel.parts[0] not in rp._config.domains():
            bad += 1
            print(f"{rel.as_posix()}: error: {rel.parts[0]!r} is not a resource's folder"
                  f"{rp._config.suggest(rel.parts[0], rp._config.domains())} (python -m rpps keys lists them)")
            continue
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
        air = None
        if args.air:
            air = {"snr": args.snr, "offset": args.offset, "block": args.block, "drift": args.drift,
                   "delay": args.delay, "clock": args.clock}
        fields = None
        if args.fields is not None:
            fields = json.loads(Path(args.fields).read_text())
            if not (isinstance(fields, dict) or isinstance(fields, list) and fields and all(isinstance(f, dict) for f in fields)):
                raise ValueError(f"{args.fields}: header fields as an object, or a list of them, one a frame")
        r = rp.profile.check(args.ref, loopback=args.loopback, data_bytes=args.bytes, air=air, fields=fields,
                             **_params(args.param))
    except (OSError, ValueError, rp.errors.ConfigError) as e:
        print(e, file=sys.stderr)
        return 1
    print(r.text())
    return 0 if r.ok else 1

def cmd_trace(args):
    """A profile run step by step on a capture, or on what it transmits (--loopback): how much each step gave, and the first
    that gave nothing (rpps.profile.trace)"""
    import numpy as np
    import rpps as rp
    x, Fs, hint = None, args.fs, None
    front = args.freq is not None or args.baud is not None
    if args.out and args.sweep:
        print("trace: --out is of one run, not of a --sweep", file=sys.stderr)
        return 1
    if front and not args.file:
        print("trace: --freq and --baud are for a capture", file=sys.stderr)
        return 1
    if args.file:
        try:
            src, _ = _capture(rp, args)
            x, Fs = np.concatenate([np.asarray(d.data) for d in src(1 << 20)]), src.Fs
            if front:
                x, Fs = rp.profile.Decoder(args.ref, Fs=Fs, offset=args.freq or 0.0, cf=src.cf or None, baud=args.baud,
                                           **_params(args.param)).front(x)
            else:
                hint = _rate_hint(rp, args.ref, Fs, _params(args.param))
        except (OSError, ValueError, rp.errors.ConfigError) as e:
            print(e, file=sys.stderr)
            return 1
    def jv(text):
        try:
            return json.loads(text)
        except ValueError:
            return text
    sets = {k: jv(v) for k, _, v in (a.partition("=") for a in args.set)}
    runs = [(None, {})]
    if args.sweep:
        name, _, values = args.sweep.partition("=")
        runs = [(f"{name}={v}", {name: jv(v)}) for v in values.split(",")]
    for label, over in runs:
        params, steps = _params(args.param), dict(sets)
        for k, v in over.items():
            (steps if "." in k else params)[k] = v
        try:
            with _config_warnings(rp) as warned:
                t = rp.profile.trace(args.ref, x, Fs=Fs, sps=args.sps, loopback=args.loopback, until=args.until, expect=args.expect,
                                     set=steps, show=args.messages, **params)
        except (FileNotFoundError, rp.errors.ConfigError) as e:
            print(e, file=sys.stderr)
            return 1
        if label is None:
            print(t.text())
            for text in warned:
                print(f"  warning: {text}")
            found = sum(ok for _, ok in t.messages.values())
            if hint and not found:
                print(f"  {hint}")
            elif (cmd := _trace_next(args, t, found)):
                print(f"  {cmd}")
            if args.out:
                try:
                    print(f"  {_save_step(t, args.out)}")
                except ValueError as e:
                    print(f"trace: {e}", file=sys.stderr)
                    return 1
        else:
            print(f"{label:24s} " + (", ".join(f"{k} {n} ({ok} passed)" for k, (n, ok) in t.messages.items()) or "no messages"))
    return 0

@contextmanager
def _config_warnings(rp):
    """The definition warnings given inside, each once, as text to print with the result (others are shown as usual)"""
    said = []
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always", rp.errors.ConfigWarning)
        yield said
    for w in got:
        if issubclass(w.category, rp.errors.ConfigWarning):
            if str(w.message) not in said:
                said.append(str(w.message))
        else:
            warnings.showwarning(w.message, w.category, w.filename, w.lineno)

def _trace_next(args, t, found):
    """The command that usually follows this trace, in words, or None"""
    given = [] if not args.file else [shlex.quote(str(args.file))]
    for flag, v in (("--fs", args.fs), ("--cf", args.cf or None), ("--fmt", args.fmt), ("--freq", args.freq), ("--baud", args.baud)):
        if v is not None:
            given += [flag, f"{v:g}" if isinstance(v, float) else shlex.quote(str(v))]
    for kv in args.param:
        given += ["--param", shlex.quote(kv)]
    if found and args.file and not args.until and not args.set:
        return "every message: " + " ".join(["rpps", "rx", args.ref, *given, "--messages"])
    if args.file and t.first_empty is not None:
        return "to see what that step was given, save the step before it (--until STEP --out x.npy), or compare with: " \
               f"rpps trace {args.ref} --loopback"
    return None

def _save_step(t, path):
    """--out: what the last step run gave, as a .npy (bursts joined). What was written, in words"""
    import numpy as np
    got = t.out
    if isinstance(got, dict):
        raise ValueError(f"--out: the last step run gave branches ({', '.join(got)}): name one of their steps with --until branch/step")
    if got is None:
        raise ValueError("--out: the last step could not be run, so there is nothing to write")
    parts = list(got) if isinstance(got, (list, tuple)) else [got]
    x = np.concatenate([np.asarray(q.data) for q in parts], axis=-1) if parts else np.zeros(0)
    path = Path(path)
    if path.suffix != ".npy":
        raise ValueError(f"--out writes a .npy, not {path.name}")
    np.save(path, x)
    rate = next((q.Fs for q in parts if getattr(q, "Fs", None)), None)
    return f"wrote {path}: {x.shape[-1]} {x.dtype} values" + (f" at {rate:g} a second" if rate else "")

def cmd_new(args):
    """Start a definition of your own: a child of one there is (--from), or its required keys to fill in"""
    import rpps as rp
    own = [root for name, root in rp.config_paths() if name != rp._config.BUILTIN]
    dest = args.dir or (own[0] if own else Path("my_config"))
    try:
        file, todo = rp._config.new(args.ref, dest, extends=args.parent, type=args.type, template=args.template)
    except (ValueError, FileExistsError, rp.errors.ConfigError) as e:
        print(e, file=sys.stderr)
        return 1
    print(f"wrote {file}")
    if args.parent is not None:
        r = rp.profile.check(str(file))
        print(r.text())
        obj = rp._config.read_raw(file)
        print(f"Add to it only the keys that differ: python -m rpps show {args.ref.split('/')[0]}/{obj['extends']} prints its parent")
        status = 0 if r.ok else 1
    else:
        for name, kind, required, help_ in _rows(todo):
            print(f"  {name:16s} {kind:14s} {required:9s} {help_}")
        print("Fill in the nulls, add what else applies, then: " f"python -m rpps check {file}")
        status = 0
    print(f"To use it by name: RPPS_CONFIG={dest}, or rp.add_config_path({str(dest)!r})")
    return status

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
    files = None
    if root.is_file(): # (one file: its config directory is the nearest folder above it that is a resource's)
        files, one = [root.resolve()], root.resolve()
        root = next((a for a in one.parents if (a/one.relative_to(a).parts[0]).is_dir() and one.relative_to(a).parts[0] in domains()), one.parent)
    changed, bad, why = [], [], {}
    for f in (files if files is not None else sorted(root.rglob("*.json"))):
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

def add_ls(sub):
    p_ls = sub.add_parser("ls", help="list the definitions there are, by resource")
    p_ls.add_argument("category", nargs="*", choices=list(CATEGORIES), help="limit output to these categories (default: all)")
    p_ls.add_argument("--tag", help="only the definitions with this tag (a standard, a system or a family of them: dvb-s2, dvb, wifi, aviation; several with commas), across every resource")
    p_ls.add_argument("--path", help="only the definitions of this config path (its name; builtin: the shipped ones)")
    p_ls.add_argument("--tags", action="store_true", help="list the tags and how many definitions carry each")
    p_ls.add_argument("--link", action="append", metavar="FIELD=VALUE", help="only the profiles and systems whose link is so: access=tdma, role=return (repeatable: all must hold; several values with commas: any; with --tag: both)")
    p_ls.add_argument("--links", action="store_true", help="list the link fields, their values and how many profiles have each")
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
    p_sc.add_argument("--vscode", nargs="?", const=".vscode/schemas", metavar="DIR",
                      help="every schema into DIR (default .vscode/schemas) and the VS Code setting that applies each to its files")
    p_sc.add_argument("--root", default="**/config", metavar="GLOB",
                      help="with --vscode: the folder the resource folders are in (default **/config; yours: my_config)")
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
    _param_arg(p_ck, "a parameter")
    p_ck.add_argument("--loopback", action="store_true", help="transmit random bytes through the profile and receive them")
    p_ck.add_argument("--bytes", type=_size, help="--loopback: bytes a send (default: what the profile's \"loopback\" says, "
                      "else 4096)")
    p_ck.add_argument("--fields", metavar="FILE.json", help="a loopback with these header fields, each compared with what is "
                      "received: an object for every frame, or a list with one a frame")
    p_ck.add_argument("--air", action="store_true", help="the loopback also through a pysdrlib air: after quiet of several "
                      "lengths and ending with the signal, in blocks (a warning where it finds less)")
    p_ck.add_argument("--snr", type=float, help="--air: noise this many dB under the signal, over the sample rate")
    p_ck.add_argument("--offset", type=float, default=0.0, help="--air: the transmitter this many Hz off")
    p_ck.add_argument("--drift", type=float, default=0.0, help="--air: the carrier moving this many Hz a second")
    p_ck.add_argument("--delay", type=float, default=0.0, help="--air: the signal this many samples (a fraction) late")
    p_ck.add_argument("--clock", type=float, default=0.0, help="--air: the sample clocks this many ppm apart")
    p_ck.add_argument("--block", type=int, help="--air: samples a receiver call (default 4096)")
    p_ck.set_defaults(fn=cmd_check)

def add_trace(sub):
    p_t = sub.add_parser("trace", help="run a profile step by step on a capture or its own transmission: where does the signal get lost")
    p_t.add_argument("ref", help="a profile's name")
    _capture_args(p_t, optional=True)
    _front_args(p_t)
    p_t.add_argument("--sps", type=float, help="samples per symbol of the capture (default: the profile's)")
    _param_arg(p_t, "a parameter")
    p_t.add_argument("--loopback", action="store_true", help="instead of a capture, what the profile transmits (its \"loopback\")")
    p_t.add_argument("--until", metavar="STEP", help="stop after this step (its id)")
    p_t.add_argument("--out", metavar="FILE.npy", help="save what the last step run gave (with --until: that step's samples, symbols or bits)")
    p_t.add_argument("--expect", metavar="BITS", help="bits from the standard's sample data (0/1 or 0x hex): the last step's output is matched "
                     "against them, naming a shift, an inversion or a bit order that is wrong")
    p_t.add_argument("--set", action="append", default=[], metavar="STEP.KEY=VALUE", help="change a key of a step for this run (JSON value), "
                     "without editing the profile (repeatable)")
    p_t.add_argument("--sweep", metavar="NAME=A,B,C", help="run once for each value of a parameter, or of STEP.KEY, and say what messages "
                     "each gave (values are JSON)")
    p_t.add_argument("--messages", type=int, default=0, metavar="N", help="show the fields of the first N messages of each kind")
    p_t.set_defaults(fn=cmd_trace)

def cmd_compare(args):
    """Where a transmission differs from a reference of the same signal (rpps.profile.compare)"""
    import argparse
    import numpy as np
    import rpps as rp
    def read(name):
        src, _ = _capture(rp, argparse.Namespace(file=name, fs=args.fs or 1.0, fmt=args.fmt, cf=0.0))
        return np.concatenate([np.asarray(d.data) for d in src(1 << 20)] or [np.zeros(0)])
    try:
        r = rp.profile.compare(read(args.file), read(args.reference), profile=args.profile, frame=args.frame,
                               tol=args.tol, **_params(args.param))
    except (OSError, ValueError, rp.errors.ConfigError) as e:
        print(e, file=sys.stderr)
        return 1
    print(r.text())
    return 0 if r.ok else 1

def add_compare(sub):
    p_c = sub.add_parser("compare", help="where a transmission differs from a reference of the same signal: which frames, OFDM symbols and subcarriers")
    p_c.add_argument("file", help="the transmission: raw samples, .npy, .wav or a SigMF recording")
    p_c.add_argument("reference", help="what it should be, in any of the same forms")
    p_c.add_argument("--fmt", help="sample format of raw files (default: what the extension names, else cf32)")
    p_c.add_argument("--fs", type=float, help="sample rate of the files, where one needs it to be read (nothing is resampled)")
    p_c.add_argument("--profile", help="the signal's profile: its OFDM frame and symbols name where the two differ")
    _param_arg(p_c, "a parameter of --profile")
    p_c.add_argument("--frame", type=int, help="samples a frame (default: the profile's, else a hundredth of the capture)")
    p_c.add_argument("--tol", type=float, help="an error over this much of the reference's level is a difference (default 0.001)")
    p_c.set_defaults(fn=cmd_compare)

def add_new(sub):
    p_n = sub.add_parser("new", help="start a definition of your own: crc/mine, profile/mine/mode --from dvbs/qpsk")
    p_n.add_argument("ref", help="<resource>/[<folder>/]<name> (rpps keys lists the resources and folders)")
    p_n.add_argument("--from", dest="parent", metavar="NAME", help="a child of this definition (\"extends\")")
    p_n.add_argument("--template", metavar="NAME", help="a profile: start from a copy of a working template (rpps ls profile lists "
                     "template/*: gfsk_burst, psk_burst, ofdm_burst, ook_burst), to change step by step")
    p_n.add_argument("--type", help="without --from: which kind, where the resource has several")
    p_n.add_argument("--dir", help="your config directory (default: the first of $RPPS_CONFIG, else ./my_config)")
    p_n.set_defaults(fn=cmd_new)

def add_graph(sub):
    p_gr = sub.add_parser("graph", help="what a definition does and needs, as a flow chart: gsm/downlink, crc/crc32_ieee")
    p_gr.add_argument("ref", help="a profile's name, or <resource>/<name>")
    _param_arg(p_gr, "a parameter")
    out = p_gr.add_mutually_exclusive_group()
    out.add_argument("--mermaid", action="store_true", help="a Mermaid flowchart")
    out.add_argument("--html", metavar="FILE", help="write a self-contained page")
    out.add_argument("--json", action="store_true", help="the chart's data")
    p_gr.set_defaults(fn=cmd_graph)

def add_fmt(sub):
    p_fmt = sub.add_parser("fmt", help="rewrite config json files in one style")
    p_fmt.add_argument("dir", nargs="?", help="config directory (default: the shipped config), or one file of one")
    p_fmt.add_argument("--check", action="store_true", help="only list files that would change, exit 1 if any")
    p_fmt.set_defaults(fn=cmd_fmt)
