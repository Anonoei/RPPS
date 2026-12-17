"""The config paths: which directories are searched, and their names (rpps._config)"""
from pathlib import Path

from .. import _strings
from ..errors import ConfigError
from . import current
from .common import BUILTIN, PATH_CONFIG, suggest
from .current import _check_name

_s = _strings.of(__name__)

SHIPPED_ONLY = ((), True, None, None, ()) # The `state` (for `restore`) that searches the shipped definitions alone

def add_config_path(path, name=None):
    """Search `path` (laid out like the shipped config/) before the packaged definitions. name: what `select_paths` and a
    `save`'s dest call it (default: the folder's name; several directories may share one)"""
    if name is not None:
        current._NAMES[str(Path(path))] = _check_name(name)
    current._EXTRA.insert(0, Path(path))

def remove_config_path(path):
    """Take away what `add_config_path` added (nothing when it was not)"""
    if Path(path) in current._EXTRA:
        current._EXTRA.remove(Path(path))

def path_name(root):
    """The name of a config directory (see `add_config_path`)"""
    root = Path(root)
    return BUILTIN if root == PATH_CONFIG else current._NAMES.get(str(root), root.resolve().name)

def config_paths():
    """[(name, directory)] of the config directories searched, highest priority first"""
    return [(path_name(r), r) for r in roots()]

def select_paths(names=None):
    """Narrow what searches try (identify, survey, solve, the catalog, profile even with blind=False:
    `ls(..., blind=True)`) to the definitions
    of the named config directories, plus whatever those definitions use from any other (a profile's codes, tables,
    headers and pulses, and what those use): `select_paths(["my-hf"])`. "builtin" is the shipped directory. None: every
    one again. With `select_tags` too, a definition must pass both ($RPPS_SELECT_PATHS, comma separated, at start).
    Loading by name searches every directory whichever are selected"""
    sel = None if names is None else tuple(dict.fromkeys([names] if isinstance(names, str) else names))
    if sel is not None:
        _check_paths(sel)
    current._BLIND = sel or None

def _check_paths(sel):
    have = [n for n, _ in config_paths()]
    if unknown := [n for n in sel if n not in have]:
        raise ConfigError(_s.select_paths_no_config_path_rpps(unknown=unknown, suggest_unknown_have=suggest(unknown[0], have), list_dict_fromkeys=list(dict.fromkeys(have))))

def use_shipped(on: bool = True):
    """Search the definitions shipped with RPPS (on, the default), or only the directories added with `add_config_path` /
    $RPPS_CONFIG (off; $RPPS_CONFIG_SHIPPED=0 at start). Off, a shipped name is not found and the blind tools try only
    the user's definitions; code that loads a shipped definition by name (the NR grid's codes, a profile's pulses) needs
    the user's directory to hold it"""
    current._SHIPPED = bool(on)

def roots():
    """The config directories searched, highest priority first: the user's, then the shipped one (unless `use_shipped(False)`)"""
    return [*current._EXTRA, *([PATH_CONFIG] if current._SHIPPED else [])]
