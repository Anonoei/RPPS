"""Constants and the small helpers every other part uses (rpps._config)"""
from pathlib import Path
import difflib
import functools
import re
import sys

BYTE_ORDER = ">" if sys.byteorder == "big" else "<"
# Definitions (mod/coding/scram/encap/chain) ship with the package. A directory in $RPPS_CONFIG, or
# one added with `add_config_path`, is searched first, so a project can add or override definitions.
# In a checkout that's config/ next to src/; an installed package carries a copy next to its modules (setup.py puts it there)
# $RPPS_CONFIG_SHIPPED=0 (`use_shipped(False)`) leaves the shipped ones out: only the user's directories are searched.
# $RPPS_SELECT_TAGS=dvb-s2,lte (`select_tags`) narrows what searches try (`ls(..., blind=True)`) to those tags.
# Each directory has a name ($RPPS_CONFIG="my-hf=/cfg/hf", else its folder's; the shipped one "builtin"):
# $RPPS_CONFIG_CACHE=1 (`config_cache`) reads each definition once and looks at the files no more (a changed one is not seen).
# $RPPS_SELECT_PATHS=my-hf (`select_paths`) narrows searches to those directories and what their definitions use.
_HERE = Path(__file__).resolve().parent.parent
PATH_CONFIG = _HERE.parents[1] / "config" if (_HERE.parents[1] / "config").is_dir() else _HERE / "config"
BUILTIN = "builtin" # The shipped directory's name
_NAME = re.compile(r"[A-Za-z0-9_.\-]+")
KEEP = object() # `selecting`: leave this selection as it is

def close(name, have):
    """The names in `have` a misspelt `name` may have meant, closest first: whole, else by their last part"""
    name, have = str(name).lower(), [str(h) for h in have]
    lower = {h.lower(): h for h in have}
    hits = difflib.get_close_matches(name, lower, 3, 0.75)
    if not hits:
        last = name.rsplit("/", 1)[-1]
        tails: dict = {}
        for h in lower:
            tails.setdefault(h.rsplit("/", 1)[-1], []).append(h)
        hits = [h for t in difflib.get_close_matches(last, tails, 3, 0.6) for h in tails[t]][:3]
    return [lower[h] for h in hits]

def suggest(name, have):
    """"; did you mean 'x'?" for a name not among `have`, or "" when none is close"""
    hits = close(name, have)
    return f"; did you mean {' or '.join(repr(h) for h in hits)}?" if hits else ""
LISTED = 20 # Names an error lists in full; past that it names the close ones and how to list them

def hint(domain, ref, have):
    """What an error says after "no definition `ref`": the close names, and all of them or how to list them.
    have: `ls`'s answer ({folder: [names]}), or a list of references"""
    if isinstance(have, dict):
        have = [n if key == domain else f"{key}/{n}" for key, names in have.items() for n in names]
    more = f"; have {have}" if len(have) <= LISTED else f" (python -m rpps ls {domain} lists them)"
    return suggest(ref, have) + more

@functools.lru_cache(maxsize=16384)
def _parts(hit, root):
    """The path of definition file `hit` below its layer `root`, without ".json" (pathlib's relative_to is slow, and a
    load asks for the same files again and again)"""
    return hit.relative_to(root).with_suffix("").parts

def _copy(v):
    """A definition's own copy: its dicts and lists new, the numbers and strings in them shared (what JSON holds, many
    times faster than copy.deepcopy)"""
    if v.__class__ is dict:
        return {k: _copy(x) for k, x in v.items()}
    if v.__class__ is list:
        return [_copy(x) if x.__class__ is dict or x.__class__ is list else x for x in v]
    return v
