"""ls, steps, keys, schema, show, check, new, graph, fmt: the definitions (rpps.cli)"""
import json
import shlex
import shutil
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

from .. import _strings
from .._definitions_doc import rows as _rows
from .common import CATEGORIES, _capture, _capture_args, _config_args, _front_args, _param_arg, _params, _rate_hint, _show, _size

_s = _strings.of(__name__)

class _ChoicesOrNone(list):
    """argparse's choices for a nargs="*" positional: before 3.12 it checks the empty list itself against them"""
    def __contains__(self, value):
        return value == [] or super().__contains__(value)

def cmd_ls(args):
    import rpps as rp
    width = min(shutil.get_terminal_size((100, 20)).columns, 120)
    if not rp._config.current._SHIPPED:
        print(_s.only_the_user_s_definitions_rpps(join_str_r=', '.join((str(r) for r in rp._config.roots())) or 'none'))
    if len(rp.config_paths()) > rp._config.current._SHIPPED: # (the user's own: their names)
        print("Config paths: " + ", ".join(f"{n} ({r})" for n, r in rp.config_paths()))
    if rp.selected_paths():
        print(_s.searches_try_only_the_paths_and(join_rp_selected_paths=', '.join(rp.selected_paths())))
    if args.path:
        try:
            found = rp._config.in_path(args.path, all=args.all)
        except rp.errors.ConfigError as e:
            print(e, file=sys.stderr)
            return 1
        _show(f"In {args.path}", found, width)
        return 0
    if rp._config.selected_tags():
        print(_s.searches_try_only_tags_and_untagged(join_rp_config=', '.join(rp._config.selected_tags())))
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
        print(_s.in_brackets_the_profiles_that_say())
        return 0
    query = {}
    for given in args.link:
        field, eq, values = given.partition("=")
        if not eq or not values:
            print(_s.link_give_it_as_field_value(given=given), file=sys.stderr)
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
    print(_s.a_profile_step_is_in_receive())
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
        print(_s.give_resource_name_resource_one_of(args_ref=args.ref, config_domains=_config.domains()), file=sys.stderr)
        return 1
    file = _config.find(domain, rest)
    if file is None:
        print(_s.not_found(args_ref=args.ref, config_hint_domain=_config.hint(domain, rest, _config.ls(domain))), file=sys.stderr)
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
    print(_s.loader(where=where, extended=extended, base=base))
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
    print(_s.wrote_schemas_to(len_entries=len(entries), out=out))
    if out.parent.name == ".vscode" and not settings.exists():
        settings.write_text("{\n" + block + "\n}\n")
        print(_s.definitions_wrote(settings=settings))
    else:
        print(_s.add_to_vs_code_s_settings(block=block))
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
            print(_s.error_is_not_a_resource_s(rel_as_posix=rel.as_posix(), rel_parts=rel.parts[0], rp_config_suggest=rp._config.suggest(rel.parts[0], rp._config.domains())))
            continue
        ref = "/".join(rel.parts[1:]) if rel.parts[0] == "profile" else rel.as_posix()
        try:
            r = rp.profile.check(ref)
        except (FileNotFoundError, rp.errors.ConfigError) as e:
            bad += 1
            print(_s.error(rel_as_posix=rel.as_posix(), e=e))
            continue
        bad += not r.ok
        for kind, items in (("error", r.errors), ("warning", r.warnings)):
            for x in items:
                print(f"{rel.as_posix()}: {kind}: {x}")
        if r.unreachable:
            print(_s.note_a_blind_search_never_names(rel_as_posix=rel.as_posix(), r_unreachable=r.unreachable))
    print(_s.definitions_with_errors(len_files=len(files), bad=bad))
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
                raise ValueError(_s.header_fields_as_an_object_or(args_fields=args.fields))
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
        print(_s.trace_out_is_of_one_run(), file=sys.stderr)
        return 1
    if front and not args.file:
        print(_s.trace_freq_and_baud_are_for(), file=sys.stderr)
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
                print(_s.warning(text=text))
            found = sum(ok for _, ok in t.messages.values())
            if hint and not found:
                print(f"  {hint}")
            elif (cmd := _trace_next(args, t, found)):
                print(f"  {cmd}")
            if args.out:
                try:
                    print(f"  {_save_step(t, args.out)}")
                except ValueError as e:
                    print(_s.trace(e=e), file=sys.stderr)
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
        raise ValueError(_s.out_the_last_step_run_gave(join_got=', '.join(got)))
    if got is None:
        raise ValueError(_s.out_the_last_step_could_not())
    parts = list(got) if isinstance(got, (list, tuple)) else [got]
    x = np.concatenate([np.asarray(q.data) for q in parts], axis=-1) if parts else np.zeros(0)
    path = Path(path)
    if path.suffix != ".npy":
        raise ValueError(_s.out_writes_a_npy_not(path_name=path.name))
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
    print(_s.definitions_wrote_2(file=file))
    if args.parent is not None:
        r = rp.profile.check(str(file))
        print(r.text())
        obj = rp._config.read_raw(file)
        print(_s.add_to_it_only_the_keys(args_ref_split=args.ref.split('/')[0], obj_extends=obj['extends']))
        status = 0 if r.ok else 1
    else:
        for name, kind, required, help_ in _rows(todo):
            print(f"  {name:16s} {kind:14s} {required:9s} {help_}")
        print(_s.fill_in_the_nulls_add_what(file=file))
        status = 0
    print(_s.to_use_it_by_name_rpps(dest=dest, str_dest=str(dest)))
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
    import rpps  # noqa: F401 (registers every resource's loaders)
    from rpps._config import PATH_CONFIG, domains, file_obj, format_json, join_comments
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
    p_ls = sub.add_parser("ls", help=_s.list_the_definitions_there_are_by())
    p_ls.add_argument("category", nargs="*", choices=_ChoicesOrNone(CATEGORIES), help=_s.limit_output_to_these_categories_default())
    p_ls.add_argument("--tag", help=_s.only_the_definitions_with_this_tag())
    p_ls.add_argument("--path", help=_s.only_the_definitions_of_this_config())
    p_ls.add_argument("--tags", action="store_true", help=_s.list_the_tags_and_how_many())
    p_ls.add_argument("--link", action="append", metavar="FIELD=VALUE", help=_s.only_the_profiles_and_systems_whose())
    p_ls.add_argument("--links", action="store_true", help=_s.list_the_link_fields_their_values())
    p_ls.add_argument("--all", action="store_true", help=_s.also_the_abstract_parents_other_definitions())
    p_ls.add_argument("--blind", action="store_true",
                      help=_s.only_what_the_blind_tools_survey())
    _config_args(p_ls)
    p_ls.set_defaults(fn=cmd_ls)

def add_steps(sub):
    p_steps = sub.add_parser("steps", help=_s.list_the_step_kinds_and_sync())
    p_steps.add_argument("category", nargs="?", help=_s.show_the_keys_of_this_category())
    p_steps.add_argument("kind", nargs="?", help=_s.of_this_kind())
    p_steps.add_argument("method", nargs="?", help=_s.of_this_method_of_a_sync())
    p_steps.set_defaults(fn=cmd_steps)

def add_keys(sub):
    p_k = sub.add_parser("keys", help=_s.the_keys_a_resource_s_definitions())
    p_k.add_argument("resource", nargs="?", help=_s.a_resource_or_resource_folder_default())
    p_k.add_argument("type", nargs="?", help=_s.one_type_of_it())
    p_k.set_defaults(fn=cmd_keys)

def add_schema(sub):
    p_sc = sub.add_parser("schema", help=_s.json_schemas_of_definition_files_for())
    p_sc.add_argument("resource", nargs="?", help=_s.profile_default_or_a_resource_crc())
    p_sc.add_argument("-o", "--out", help=_s.write_it_here_default_stdout())
    p_sc.add_argument("--all", metavar="DIR", help=_s.write_every_resource_s_schema_into())
    p_sc.add_argument("--vscode", nargs="?", const=".vscode/schemas", metavar="DIR",
                      help=_s.every_schema_into_dir_default_vscode())
    p_sc.add_argument("--root", default="**/config", metavar="GLOB",
                      help=_s.with_vscode_the_folder_the_resource())
    p_sc.set_defaults(fn=cmd_schema)

def add_show(sub):
    p_show = sub.add_parser("show", help=_s.print_a_definition_e_g_fec())
    p_show.add_argument("ref", help=_s.resource_name())
    p_show.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                        help=_s.fill_the_params_in_this_one())
    _config_args(p_show)
    p_show.set_defaults(fn=cmd_show)

def add_check(sub):
    p_ck = sub.add_parser("check", help=_s.whether_a_definition_or_profile_is())
    p_ck.add_argument("ref", help=_s.a_profile_s_name_resource_name())
    _param_arg(p_ck, "a parameter")
    p_ck.add_argument("--loopback", action="store_true", help=_s.transmit_random_bytes_through_the_profile())
    p_ck.add_argument("--bytes", type=_size, help=_s.loopback_bytes_a_send_default_what())
    p_ck.add_argument("--fields", metavar="FILE.json", help=_s.a_loopback_with_these_header_fields())
    p_ck.add_argument("--air", action="store_true", help=_s.the_loopback_also_through_a_pysdrlib())
    p_ck.add_argument("--snr", type=float, help=_s.air_noise_this_many_db_under())
    p_ck.add_argument("--offset", type=float, default=0.0, help=_s.air_the_transmitter_this_many_hz())
    p_ck.add_argument("--drift", type=float, default=0.0, help=_s.air_the_carrier_moving_this_many())
    p_ck.add_argument("--delay", type=float, default=0.0, help=_s.air_the_signal_this_many_samples())
    p_ck.add_argument("--clock", type=float, default=0.0, help=_s.air_the_sample_clocks_this_many())
    p_ck.add_argument("--block", type=int, help=_s.air_samples_a_receiver_call_default())
    _config_args(p_ck)
    p_ck.set_defaults(fn=cmd_check)

def add_trace(sub):
    p_t = sub.add_parser("trace", help=_s.run_a_profile_step_by_step())
    p_t.add_argument("ref", help=_s.a_profile_s_name())
    _capture_args(p_t, optional=True)
    _front_args(p_t)
    p_t.add_argument("--sps", type=float, help=_s.samples_per_symbol_of_the_capture())
    _param_arg(p_t, "a parameter")
    p_t.add_argument("--loopback", action="store_true", help=_s.instead_of_a_capture_what_the())
    p_t.add_argument("--until", metavar="STEP", help=_s.stop_after_this_step_its_id())
    p_t.add_argument("--out", metavar="FILE.npy", help=_s.save_what_the_last_step_run())
    p_t.add_argument("--expect", metavar="BITS", help=_s.bits_from_the_standard_s_sample())
    p_t.add_argument("--set", action="append", default=[], metavar="STEP.KEY=VALUE", help=_s.change_a_key_of_a_step())
    p_t.add_argument("--sweep", metavar="NAME=A,B,C", help=_s.run_once_for_each_value_of())
    p_t.add_argument("--messages", type=int, default=0, metavar="N", help=_s.show_the_fields_of_the_first())
    _config_args(p_t)
    p_t.set_defaults(fn=cmd_trace)

def cmd_compare(args):
    """Where a transmission differs from a reference of the same signal (rpps.profile.compare)"""
    import argparse

    import numpy as np

    import rpps as rp
    def read(name):
        src, _ = _capture(rp, argparse.Namespace(file=name, fs=args.fs or 1.0, fmt=args.fmt, cf=0.0))
        if src.Fs and src.Fs != 1.0: # (1: a raw file and no --fs)
            rates.append(float(src.Fs))
        return np.concatenate([np.asarray(d.data) for d in src(1 << 20)] or [np.zeros(0)])
    rates = []
    try:
        x, ref = read(args.file), read(args.reference)
        r = rp.profile.compare(x, ref, profile=args.profile, frame=args.frame, tol=args.tol,
                               Fs=args.fs or (rates[0] if rates else None), **_params(args.param))
    except (OSError, ValueError, rp.errors.ConfigError) as e:
        print(e, file=sys.stderr)
        return 1
    print(r.text())
    return 0 if r.ok else 1

def add_compare(sub):
    p_c = sub.add_parser("compare", help=_s.where_a_transmission_differs_from_a())
    p_c.add_argument("file", help=_s.the_transmission_raw_samples_npy_wav())
    p_c.add_argument("reference", help=_s.what_it_should_be_in_any())
    p_c.add_argument("--fmt", help=_s.sample_format_of_raw_files_default())
    p_c.add_argument("--fs", type=float, help=_s.sample_rate_of_the_files_where())
    p_c.add_argument("--profile", help=_s.the_signal_s_profile_its_ofdm())
    _param_arg(p_c, "a parameter of --profile")
    p_c.add_argument("--frame", type=int, help=_s.samples_a_frame_default_the_profile())
    p_c.add_argument("--tol", type=float, help=_s.an_error_over_this_much_of())
    _config_args(p_c)
    p_c.set_defaults(fn=cmd_compare)

def add_new(sub):
    p_n = sub.add_parser("new", help=_s.start_a_definition_of_your_own())
    p_n.add_argument("ref", help=_s.resource_folder_name_rpps_keys_lists())
    p_n.add_argument("--from", dest="parent", metavar="NAME", help=_s.a_child_of_this_definition_extends())
    p_n.add_argument("--template", metavar="NAME", help=_s.a_profile_start_from_a_copy())
    p_n.add_argument("--type", help=_s.without_from_which_kind_where_the())
    p_n.add_argument("--dir", help=_s.your_config_directory_default_the_first())
    p_n.set_defaults(fn=cmd_new)

def add_graph(sub):
    p_gr = sub.add_parser("graph", help=_s.what_a_definition_does_and_needs())
    p_gr.add_argument("ref", help=_s.a_profile_s_name_or_resource())
    _param_arg(p_gr, "a parameter")
    out = p_gr.add_mutually_exclusive_group()
    out.add_argument("--mermaid", action="store_true", help=_s.a_mermaid_flowchart())
    out.add_argument("--html", metavar="FILE", help=_s.write_a_self_contained_page())
    out.add_argument("--json", action="store_true", help=_s.the_chart_s_data())
    _config_args(p_gr)
    p_gr.set_defaults(fn=cmd_graph)

def add_fmt(sub):
    p_fmt = sub.add_parser("fmt", help=_s.rewrite_config_json_files_in_one())
    p_fmt.add_argument("dir", nargs="?", help=_s.config_directory_default_the_shipped_config())
    p_fmt.add_argument("--check", action="store_true", help=_s.only_list_files_that_would_change())
    p_fmt.set_defaults(fn=cmd_fmt)
