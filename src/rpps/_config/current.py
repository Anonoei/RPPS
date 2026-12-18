"""Every piece of mutable state: the config paths and selections in force, and the caches. Others read and rebind it here (rpps._config)"""
import contextvars
import os
import threading
import warnings
from pathlib import Path

from .. import _env, _strings
from ..errors import ConfigError, ConfigWarning
from .common import _NAME, BUILTIN, KEEP

_s = _strings.of(__name__)

_NAMES: dict = {} # str(directory) -> the name it was given (else its folder's)

def _env_paths(text):
    """The directories of $RPPS_CONFIG, each "path" or "name=path" """
    out = []
    for entry in filter(None, text.split(os.pathsep)):
        name, eq, rest = entry.partition("=")
        if eq and rest and _NAME.fullmatch(name):
            _NAMES[str(Path(rest))] = _check_name(name)
            entry = rest
        if not Path(entry).is_dir(): # (a misspelling finds nothing, and with the shipped ones left out says nothing else)
            warnings.warn(_s.rpps_config_is_not_a_folder(entry=entry), ConfigWarning)
        out.append(Path(entry))
    return out

def _check_name(name):
    if not _NAME.fullmatch(str(name)) or str(name) == BUILTIN:
        raise ConfigError(_s.is_not_a_config_path_s(name=name, builtin=BUILTIN))
    return str(name)
_EXTRA: list = _env_paths(_env.get("RPPS_CONFIG", ""))
_SHIPPED = _env.get("RPPS_CONFIG_SHIPPED", "1").strip().lower() not in ("0", "false", "no", "off")
_SELECTED = tuple(t.strip().lower() for t in _env.get("RPPS_SELECT_TAGS", "").split(",") if t.strip()) or None
_CHECKED = False # The selected tags checked against tags() (an environment variable's are checked at first use)
_BLIND = tuple(n.strip() for n in _env.get("RPPS_SELECT_PATHS", "").split(",") if n.strip()) or None
_LOCAL = contextvars.ContextVar("rpps_selection", default=(KEEP, KEEP)) # (tags, paths) of the innermost `selecting`
_DOMAINS: dict = {}
_LS: dict = {} # ls's answers, by its arguments, the config state and the files' fingerprint
_SNAPS: dict = {} # the directories searched -> their `_Snap`
_UNBUILT: set = set() # (directories searched, $RPPS_CACHE_DIR) found to have no built snapshot: not looked for again
_CHECKING = threading.local() # (set while a snapshot is compared with the files: those are read themselves)
_PATHS_USED: dict = {} # (state, the files' fingerprints) -> the files `select_paths` leaves the blind tools
_INDEX = {} # str(directory) -> its definitions by path and by name
_LOCATED: dict = {} # str(resolved file) -> (domain, parts): where `locate` found it, for files below a `path` given to it
_RECORDING = contextvars.ContextVar("rpps_definitions_looked_up", default=None)
_WATCHING = contextvars.ContextVar("rpps_definition_files_looked_up", default=None) # (`watching`)
_SEARCH = contextvars.ContextVar("rpps_search_memo", default=None) # The memo of the search (rpps.code.sharing) running, else None

def search_memo():
    """The memo of the search running (`rpps.code.sharing`), else the process's while `config_cache` is on, else None.
    Within a search the config is taken as it is when first read: a definition changed on disk meanwhile is not looked
    for again, which is what lets a search that loads many profiles find and resolve each definition once"""
    memo = _SEARCH.get()
    if memo is not None or not _FROZEN:
        return memo
    if len(_PROCESS) > _PROCESS_KEPT:
        _PROCESS.clear()
    return _PROCESS
_ENV_CACHE = _env.get("RPPS_CONFIG_CACHE", "0").strip().lower()
_FROZEN = _ENV_CACHE in ("1", "true", "yes", "on", "disk") # `config_cache` is on
if _ENV_CACHE in ("1", "true", "yes", "on"): # (memory only: deprecated, as config_cache(True))
    warnings.warn(_s.config_cache_in_memory_is_not_needed(), DeprecationWarning, stacklevel=2)
_DISK = _ENV_CACHE == "disk" # ... and keeps the config tree in a file of its own (`_snap`): the files are taken as they were when first read, never looked at again
_AUTO = _env.get("RPPS_CONFIG_CACHE") is None # A built snapshot is used without being asked for
_PROCESS: dict = {} # The memo `search_memo` gives outside a search while frozen
_PROCESS_KEPT = 20000 # Entries it holds before it starts over (a header's values choose the arguments of some)
_LAYERS: dict = {} # (kind, the directories) -> `layers`' answer, while frozen
_PRE: dict = {} # str(file) -> (its time, its text): read ahead for `_head` (`_prefetch`)
_RAW: dict = {} # str(file) -> (its time, the JSON in it): `_head` read it, and `read_raw` does not read it again
_VARIANTS: dict = {} # str(file a variant stands for, as `_files` made it) -> (its parent's file, the child it is)
_KIDS: dict = {} # str(parent file) -> the keys of its variants in _VARIANTS
_HEAD: dict = {} # str(file) -> (mtime, the keys `ls` and `tagged` need)
_EXPANDED: dict = {} # str(file) -> (what it depends on: the config state and each file's of its chain mtime, the definition)
_RESOLVED: dict = {} # (file, its params) -> (what it was worked out from, the definition resolved)
DEFINITION_TYPES = {} # (resource, base, type) -> {key: Key}; type "*": every type of that base
STRICT = False        # The tests' switch: a loader or step builder reading a key its declaration lacks is an error
