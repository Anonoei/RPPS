"""Definitions written (rpps._config)"""
import json
import logging
import re
from pathlib import Path

from .. import _strings
from ..errors import ConfigError
from . import current
from .common import hint, suggest
from .definitions import base_of
from .disk import _save_snapshot, _Snap, _snap
from .files import _drop, find
from .listing import ls
from .paths import config_paths
from .reading import read_raw

_s = _strings.of(__name__)

_FIRST = ("base", "extends", "abstract", "type", "comment", "ref", "tags") # Header keys, in this order ("base" only in code: a file's folder says it)
WIDTH = 120 # Columns a line of a definition file fills before what is on it is spread over several

def format_json(v, ind=0, used=0, spread=False):
    """The style of every file in config/: header keys first; whatever fits on its line (`WIDTH`) on one line, a list of
    numbers always on one; table and variant "rows" and a param's "choices" bundles one a line, however long.
    used: columns already taken on the line this value starts on. spread: never on one line"""
    pad = "  " * ind
    if isinstance(v, list) and not any(isinstance(x, (list, dict)) for x in v):
        return json.dumps(v)
    if not isinstance(v, (list, dict)) or not v:
        return json.dumps(v)
    if ind > 0 and not spread and not _has_bundles(v):
        one = json.dumps(v)
        if used + len(one) + 1 <= WIDTH: # (+1: the comma after it)
            return one
    if isinstance(v, dict):
        keys = [k for k in _FIRST if k in v] + [k for k in v if k not in _FIRST] if ind == 0 else list(v)
        lines = []
        for k in keys:
            head = f"{pad}  {json.dumps(k)}: "
            x = v[k]
            if k == "comment" and isinstance(x, (str, list)) and all(isinstance(s, str) for s in x if isinstance(x, list)):
                lines.append(head + _format_comment(" ".join(x) if isinstance(x, list) else x, pad, len(head)))
                continue
            if k == "choices" and isinstance(x, dict) and x:
                lines.append(head + "{\n" + ",\n".join(f"{pad}    {json.dumps(c)}: {json.dumps(b)}" for c, b in x.items())
                             + f"\n{pad}  }}")
                continue
            lines.append(head + format_json(x, ind + 1, len(head), spread=k == "rows" and isinstance(x, list)))
        return "{\n" + ",\n".join(lines) + f"\n{pad}}}"
    if spread: # (table rows: one a line, whatever they hold)
        return "[\n" + ",\n".join(f"{pad}  {json.dumps(x)}" for x in v) + f"\n{pad}]"
    return "[\n" + ",\n".join(f"{pad}  {format_json(x, ind + 1, len(pad) + 2)}" for x in v) + f"\n{pad}]"

def _has_bundles(v):
    """Whether a value holds "choices" bundles, which are spread: what holds them is then not put on one line"""
    if isinstance(v, dict):
        return isinstance(v.get("choices"), dict) and bool(v["choices"]) or any(_has_bundles(x) for x in v.values())
    return isinstance(v, list) and any(_has_bundles(x) for x in v)

def comment_lines(text, width):
    """`text` cut at spaces into lines of at most `width` characters as JSON strings (a word longer is a line of its own),
    each line ending a sentence or clause (". ", "; ", ": ") where one ends in its second half: " ".join gives `text` back"""
    words, lines, cur = text.split(" "), [], []
    size = lambda ws: len(json.dumps(" ".join(ws)))
    for w in words:
        if cur and size([*cur, w]) > width:
            cut = next((i + 1 for i in range(len(cur) - 1, len(cur)//2 - 1, -1) if cur[i].endswith((".", ";", ":"))), len(cur))
            lines.append(" ".join(cur[:cut]))
            cur = cur[cut:]
        cur.append(w)
    return lines + [" ".join(cur)]

def _format_comment(text, pad, used):
    """A comment on one line when it fits, else a list of lines (`comment_lines`), one a line"""
    if used + len(json.dumps(text)) + 1 <= WIDTH:
        return json.dumps(text)
    lines = comment_lines(text, WIDTH - len(pad) - 4 - 1)
    return "[\n" + ",\n".join(f"{pad}    {json.dumps(s)}" for s in lines) + f"\n{pad}  ]"

def save(domain, category, ref, obj, dest=None, overwrite=False):
    """Write a definition to <dest>/<domain>/<category>/<ref>.json and return the file. Its "base" is not written: the
    folder says it, and must say the same (`base_of`)

    ref: the name, with any group folders ("taps/my_filter"): lowercase letters, digits, "_", "-" and "." in each part, never absolute or "..".
    dest: a config directory laid out like config/, or the name of one searched (`add_config_path`); default the first one
    added with `add_config_path`. Never the shipped
    config/ by default: pass dest=_config.PATH_CONFIG to write there on purpose. Refuses to replace an existing file unless `overwrite`"""
    ref = str(ref).lower()
    if not ref or not all(re.fullmatch(r"[a-z0-9_.\-]+", part) and not part.startswith(".") for part in ref.split("/")):
        raise ValueError(_s.is_not_a_definition_name_use(ref=ref))
    if not dest and not current._EXTRA:
        raise ConfigError(_s.save_no_destination_pass_dest_config())
    root = _destination(dest) if dest else current._EXTRA[0]
    parts = (*([category] if category and category != domain else []), *ref.split("/"))
    out = file_obj(domain, parts, _plain(obj))
    file = root.joinpath(domain, *parts[:-1], f"{parts[-1]}.json")
    if file.exists() and not overwrite:
        raise FileExistsError(_s.exists_overwrite_true_replaces_it(file=file))
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(format_json(out) + "\n")
    if current._FROZEN:
        snap = _snap()
        _drop() # (what was kept does not know this file)
        if snap is not None: # (the snapshot is the files as RPPS read them: this one too)
            snap.files[str(file)] = (file.stat().st_mtime_ns, file.read_text())
            current._SNAPS[snap.roots] = snap = _Snap(snap.roots, snap.files)
            _save_snapshot(snap)
    return file

def new(ref, dest, extends=None, type=None, template=None):
    """Write a starting definition `ref` ("<resource>/[<folder>/]<name>") into the config directory `dest`, and return
    (the file, {name: Key} of the keys left to fill in: {} for a child). extends: the definition of the same resource it
    is a child of; else its required keys are written as null, for a `type` where the resource has several.
    template: a profile (`template/gfsk_burst`) copied whole to start from, as the file of a new profile of its own"""
    domain, *parts = str(ref).strip("/").lower().split("/")
    if not parts:
        raise ConfigError(_s.a_definition_is_resource_name(ref=ref))
    base = base_of(domain, parts)
    category = base if base != domain else None
    name = "/".join(parts[1:] if category else parts)
    obj, todo = {"comment": "TODO: what it is"}, {}
    if template is not None:
        if domain != "profile":
            raise ConfigError(_s.a_template_starts_a_profile_not(ref=ref, domain=domain))
        tname = str(template).lower().removeprefix("profile/")
        tname = tname if "/" in tname else f"template/{tname}"
        file = find("profile", tname)
        if file is None:
            raise ConfigError(_s.no_template(template=template, hint_profile_tname=hint('profile', tname, ls('profile'))))
        src = read_raw(file)
        obj = {**{k: v for k, v in src.items() if k not in ("comment", "tags", "extends")},
               "comment": ["TODO: what it is (started from " + tname + ", whose comment follows)", *([src["comment"]] if isinstance(src.get("comment"), str) else src.get("comment", []))]}
        return save(domain, category, name, obj, dest=dest), {}
    if extends is not None:
        parent = str(extends).lower().removeprefix(f"{domain}/")
        parent = parent.removeprefix(f"{category}/") if category else parent
        if parent == name:
            raise ConfigError(_s.would_be_its_own_parent_give(ref=ref))
        if find(domain, parent, category) is None:
            raise ConfigError(_s.no_definition(domain=domain, extends=extends, hint_domain_parent=hint(domain, parent, ls(domain))))
        obj["extends"] = parent
    elif domain == "profile":
        obj["steps"] = []
    else:
        kinds = {t: k for (d, b, t), k in current.DEFINITION_TYPES.items() if d == domain and b == base}
        named = sorted(t for t in kinds if t not in (None, "*"))
        if type is None and (None in kinds or "*" in kinds):
            todo = kinds.get(None, kinds.get("*"))
        elif type in kinds or (type and "*" in kinds):
            todo, obj["type"] = kinds.get(type, kinds.get("*")), type
        elif type is None:
            raise ConfigError(_s.say_which_kind_with_type(ref=ref, join_named=', '.join(named)))
        else:
            raise ConfigError(_s.no_type_have(ref=ref, type=type, suggest_type_named=suggest(type, named), join_named=', '.join(named)))
        todo = dict(sorted(todo.items(), key=lambda kv: not kv[1].required))
        obj.update({k: None for k, key in todo.items() if key.required})
    return save(domain, category, name, obj, dest=dest), todo

def _plain(v):
    """A definition made in code as JSON holds it: numpy's arrays and numbers as lists and numbers, tuples and sets as lists"""
    if isinstance(v, dict):
        return {_plain(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_plain(x) for x in v]
    return v.tolist() if hasattr(v, "tolist") else v

def _destination(dest):
    """The directory a `save`'s dest means: the config directory of that name, else the path itself"""
    hits = [r for n, r in config_paths() if n == str(dest)]
    if len(hits) > 1:
        raise ConfigError(_s.save_names_several_config_directories_give(dest=dest, join_map_str=', '.join(map(str, hits))))
    return hits[0] if hits else Path(dest)

def file_obj(domain, parts, obj):
    """A definition made in code as its file at `parts` below `domain` holds it: without "base", which the folder says,
    and which must be the one it has (`base_of`)"""
    base = base_of(domain, parts)
    if str(obj.get("base", base)).lower() != base:
        raise ConfigError(_s.a_definition_does_not_go_in(obj_base=obj['base'], domain=domain, join_parts='/'.join(parts), base=base))
    return {k: v for k, v in obj.items() if k != "base"}
LOG_CODING = logging.INFO
LOG_CODING_TYPES = logging.WARNING
LOG_SCRAM = logging.INFO
LOG_MOD = logging.INFO
LOG_MOD_CONST = logging.WARNING
