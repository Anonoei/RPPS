"""A definition file read, and the variants a parent writes as rows of it (rpps._config)"""
from pathlib import Path
import json
import re
from ..errors import ConfigError
from . import current
from .common import _copy
from .disk import _isfile, _snap

def read_raw(path):
    """The definition in a file as written (no "extends" applied): what `fmt` formats and `save` writes. A variant (a row
    of its parent's "variants") as the child file it stands for: {"extends": <the parent>, <its columns>}"""
    v = _variant(path)
    if v is not None:
        return json.loads(json.dumps(v[1]))
    raw = _json(path)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: a definition is a JSON object")
    return raw

def _prefetch(f):
    """Read a file (its time and text) ahead of `_head`, unless `_head` has it already"""
    key = str(f)
    if (got := _snap_file(key)) is not None:
        current._PRE[key] = got
        return
    try:
        mt = Path(f).stat().st_mtime_ns
        hit = current._HEAD.get(key)
        if hit is not None and (current._FROZEN or hit[0] == mt):
            return
        current._PRE[key] = (mt, Path(f).read_text())
    except OSError:
        pass

def _snap_file(key):
    """(time, text) of a file in the snapshot, else None"""
    snap = _snap()
    return None if snap is None else snap.files.get(key)

def _json(path, text=None):
    """The JSON in a file (`text`: what it holds, read already); a mistake in it is a ConfigError naming the file, line and
    column. Read once while the file's time is the same"""
    key = str(path)
    if text is None and (got := _snap_file(key)) is not None:
        text = got[1]
    if text is None:
        hit = current._RAW.get(key)
        if hit is not None:
            try:
                if current._FROZEN or Path(path).stat().st_mtime_ns == hit[0]:
                    return _copy(hit[1])
            except OSError:
                pass
    try:
        return json.loads(Path(path).read_text() if text is None else text)
    except json.JSONDecodeError as e:
        raise ConfigError(f"{path}:{e.lineno}:{e.colno}: {e.msg}") from None

def _variant(f):
    """(parent file, child) of the variant `f` stands for, its parent read again if it changed; None for any other file"""
    v = current._VARIANTS.get(str(f))
    if v is None or (not current._FROZEN and not v[0].exists()):
        return None
    _head(v[0])
    return current._VARIANTS.get(str(f))

def _exists(f):
    """A definition file is there, or the parent holding the variant it stands for is"""
    return _variant(f) is not None or _isfile(f)

def variants(f, raw):
    """{name: child} of a parent file's "variants" as written: one child (what a file extending the parent would hold)
    a row. "columns" name the keys ("name" first: the variant's file name next to the parent's), a dotted one a key in a
    dict ("params.gamma"); each row gives their values, as a child file would (null deletes a parent's key)"""
    v = raw.get("variants")
    if v is None:
        return {}
    if (not isinstance(v, dict) or set(v) - {"columns", "rows", "comment"} or not isinstance(v.get("columns"), list)
            or not v["columns"] or v["columns"][0] != "name" or not isinstance(v.get("rows"), list)):
        raise ConfigError(f'{f}: "variants" takes {{"columns": ["name", ...], "rows": [[...], ...]}}')
    cols, out = v["columns"], {}
    for c in cols[1:]:
        if c in ("extends", "abstract", "base", "variants") or not all(c.split(".")):
            raise ConfigError(f"{f}: variants: {c!r} is not a column a variant can set")
    for row in v["rows"]:
        if not isinstance(row, list) or len(row) != len(cols):
            raise ConfigError(f"{f}: variants: the row {row!r} does not have the {len(cols)} values of {cols}")
        name = str(row[0]).lower()
        if not re.fullmatch(r"[a-z0-9_.\-]+", name) or name.startswith("."):
            raise ConfigError(f"{f}: variants: {row[0]!r} is not a name (lowercase letters, digits, _ - .)")
        if name in out or name == Path(f).stem.lower():
            raise ConfigError(f"{f}: variants: {name!r} twice")
        child = {"extends": Path(f).stem}
        for c, x in zip(cols[1:], row[1:]):
            *head, last = c.split(".")
            at = child
            for h in head:
                at = at.setdefault(h, {})
                if not isinstance(at, dict):
                    raise ConfigError(f"{f}: variants: {c!r} goes inside {h!r}, which another column sets")
            at[last] = x
        out[name] = child
    return out

def _head(f):
    """{"abstract", "tags", "extends", "variants": [names]} of a file as written, cached until it changes (a variant's: of
    the child it is)"""
    f = Path(f)
    key = str(f)
    if key in current._VARIANTS:
        v = _variant(f)
        if v is not None:
            return {k: v[1][k] for k in ("tags", "extends") if k in v[1]}
    if current._FROZEN and key in current._HEAD:
        return current._HEAD[key][1]
    pre = current._PRE.pop(key, None) or _snap_file(key)
    mt = pre[0] if pre is not None else f.stat().st_mtime_ns
    hit = current._HEAD.get(key)
    if hit is None or hit[0] != mt:
        try:
            raw = _json(f, None if pre is None else pre[1])
            if not isinstance(raw, dict):
                raise ConfigError(f"{f}: a definition is a JSON object")
        except ConfigError: # (every search reads every head: one file's mistake must not stop the others. Loading
            return {}        # that file, and `rpps check`, say what it is)
        current._RAW[key] = (mt, _copy(raw))
        kids = variants(f, raw)
        for k in current._KIDS.pop(key, ()):
            current._VARIANTS.pop(k, None)
        for name, child in kids.items():
            vf = f.parent / f"{name}.json"
            if _isfile(vf):
                raise ConfigError(f"{f}: the variant {name!r} is also a file, {vf}")
            current._VARIANTS[str(vf)] = (f, child)
        current._KIDS[key] = [str(f.parent / f"{name}.json") for name in kids]
        maps = {"maps": [[m.get("comment", ""), list(m["tags"])] for m in raw["maps"] if isinstance(m, dict) and m.get("tags")]} \
            if isinstance(raw.get("maps"), list) else {} # (a constellation's maps that carry tags of their own)
        hit = (mt, {k: raw[k] for k in ("abstract", "tags", "extends") if k in raw} | ({"variants": list(kids)} if kids else {}) | maps)
        current._HEAD[key] = hit
    return hit[1]
