"""Tags and paths selected, and the `state` that names them (rpps._config)"""
from pathlib import Path
import contextlib
from ..errors import ConfigError
from . import current
from .common import KEEP, PATH_CONFIG
from .paths import _check_paths
from .disk import _isfile
from .reading import read_raw
from .. import _strings
_s = _strings.of(__name__)

def selected_paths():
    """The names the blind tools are narrowed to (a tuple: `selecting`'s here, else `select_paths`'), or None for every
    directory"""
    sel = _effective()[1]
    if sel is not None:
        _check_paths(sel)
    return sel

@contextlib.contextmanager
def selecting(paths=KEEP, tags=KEEP):
    """What the blind tools try, for the code within alone (this thread or task): `select_paths` and `select_tags` for
    one finder beside another with its own

        with rp.selecting(paths=["my-hf"]):
            hf = rp.analysis.identify.signals(source)

    None: every directory (or tag) within, whatever is selected outside; left out: as outside. Nested, the inner one
    holds. Threads started within start from the program's own selection"""
    old_tags, old_paths = current._LOCAL.get()
    if tags is not KEEP:
        old_tags = None if tags is None else _tag_tuple(tags) or None
        if old_tags is not None:
            _check_tags(old_tags)
    if paths is not KEEP:
        old_paths = None if paths is None else tuple(dict.fromkeys([paths] if isinstance(paths, str) else paths)) or None
        if old_paths is not None:
            _check_paths(old_paths)
    token = current._LOCAL.set((old_tags, old_paths))
    try:
        yield
    finally:
        current._LOCAL.reset(token)

def _effective():
    """(tags, paths) as selected here"""
    tags_, paths = current._LOCAL.get()
    return (current._SELECTED if tags_ is KEEP else tags_), (current._BLIND if paths is KEEP else paths)

def _tag_tuple(tags):
    return tuple(dict.fromkeys(str(t).strip().lower() for t in ([tags] if isinstance(tags, str) else tags)))

def select_tags(tags=None):
    """What the blind tools try (identify, survey, solve, the catalogue: `ls(..., blind=True)`): only the definitions
    carrying one of `tags` (["dvb-s2", "lte"]), plus the untagged generic ones (a CRC-32, a K=7 code). None: every one
    ($RPPS_SELECT_TAGS, comma separated, at start). A definition loads by name whichever tags are selected"""
    sel = None if tags is None else _tag_tuple(tags)
    if sel is not None:
        _check_tags(sel)
    current._SELECTED, current._CHECKED = sel or None, True

def selected_tags():
    """The tags the blind tools are narrowed to (a tuple: `selecting`'s here, else `select_tags`'), or None for every one"""
    if current._LOCAL.get()[0] is KEEP and current._SELECTED is not None and not current._CHECKED:
        select_tags(current._SELECTED)
    return _effective()[0]

def tag_children():
    """{tag: [the tags that are `in` it]}: a tag declares the umbrellas it belongs to (`"in": ["wifi"]`), several at will.
    ConfigError: an umbrella that is no tag, or a tag in itself"""
    known = tags()
    kids: dict = {}
    for t, v in known.items():
        parents = v.get("in", [])
        if not isinstance(parents, list):
            raise ConfigError(_s.tags_json_in_is_a_list(t=t))
        for parent in parents:
            if parent not in known:
                raise ConfigError(_s.tags_json_is_in_which_is(t=t, parent=parent))
            kids.setdefault(parent, []).append(t)
    for t in known: # (a tag within itself, through others)
        stack, seen = list(kids.get(t, [])), set()
        while stack:
            k = stack.pop()
            if k == t:
                raise ConfigError(_s.tags_json_is_in_itself(t=t))
            if k not in seen:
                seen.add(k)
                stack.extend(kids.get(k, []))
    return kids

def expand_tags(sel):
    """`sel` and every tag in them, as far down as it goes: an umbrella (`wifi`) stands for all its members"""
    kids = tag_children()
    out, stack = set(), list(sel)
    while stack:
        t = stack.pop()
        if t not in out:
            out.add(t)
            stack.extend(kids.get(t, []))
    return out

def _check_tags(sel):
    unknown = sorted(set(sel) - set(tags()))
    if unknown:
        raise ConfigError(_s.select_tags_no_tag_rpps_select(unknown=unknown, sorted_tags=sorted(tags())))

def restore(saved):
    """Search as a `state()` taken in another process does (a spawned worker starts from the environment alone)"""
    extra, current._SHIPPED, current._SELECTED, current._BLIND, names = saved
    current._EXTRA[:] = extra
    current._NAMES.update(names)
    current._CHECKED = False

def state():
    """What the definitions found and tried depend on: the directories, the shipped switch, the selected tags and paths,
    the directories' names (a cache key)"""
    return (tuple(current._EXTRA), current._SHIPPED, *_effective(),
            tuple((str(p), current._NAMES[str(p)]) for p in current._EXTRA if str(p) in current._NAMES))

def tags():
    """{tag: {"comment", "ref", "in"}} of every config layer's tags.json (user layers win). The shipped one is read even with
    `use_shipped(False)`: it names tags, it holds no definitions"""
    out: dict = {}
    for root in (PATH_CONFIG, *reversed(current._EXTRA)):
        f = Path(root) / "tags.json"
        if _isfile(f):
            out.update(read_raw(f).get("tags", {}))
    return dict(sorted(out.items()))
