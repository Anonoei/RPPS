"""Definitions: finding, reading, putting together, loading and writing the JSON files of config/

Each module imports only those listed above it:

    settings    tuning values
    common      Constants and the small helpers every other part uses
    current     Every piece of mutable state: the config paths and selections in force, and the caches. Others read and rebind it here
    paths       The config paths: which directories are searched, and their names
    registry    Domains: the resources there are (config/<domain>/...) and their loaders
    disk        Looking at files: listings, fingerprints, and the config tree kept as one file (`rpps cache`)
    reading     A definition file read, and the variants a parent writes as rows of it
    selection   Tags and paths selected, and the `state` that names them
    files       Where a name is found among the config paths, and what is cached of it
    definitions A definition put together: inheritance (`extends`), values written once (`$use`), branches
    params      Parameters and expressions given when a definition is loaded
    keys        The keys a definition or a step takes, declared and checked
    listing     What there is: `ls`, tags per file, and what selected paths use
    loading     Definitions loaded into objects
    links       What a profile's or a system's link is by design ("link"), and what has which
    write       Definitions written
"""
from ..errors import ConfigError, ConfigWarning
from . import common, current, paths, registry, disk, reading, selection, files, definitions, params, keys, listing, loading, links as _links_module, write
from .common import (BYTE_ORDER, _HERE, PATH_CONFIG, BUILTIN, _NAME, KEEP, close, 
    suggest, LISTED, hint, _copy)
from .current import (_env_paths, _check_name, search_memo, _ENV_CACHE, _PROCESS_KEPT)
from .paths import (SHIPPED_ONLY, add_config_path, remove_config_path, path_name, config_paths, select_paths, 
    _check_paths, use_shipped, roots)
from .registry import (Domain, register_domain, _LAZY_DOMAINS, _ensure, domains, EXAMPLE)
from .disk import (SNAPSHOT_FORMAT, _Snap, cache_dir, _snapshot_file, _read_tree, 
    snapshot, snapshot_status, clear_snapshots, roots_all, _load_snapshot, _save_snapshot, 
    _snap, _auto, _isdir, _isfile, _subdirs, _pmap, _scan_dir, 
    _walk, _entry_mtime, _fingerprint, recording, is_recording)
from .reading import (read_raw, _prefetch, _snap_file, _json, _variant, _exists, variants, 
    _head)
from .selection import (selected_paths, selecting, _effective, _tag_tuple, select_tags, 
    selected_tags, _check_tags, restore, state, tags, tag_children, expand_tags)
from .files import (layers, find_file, find_config, _roots, _files, _resolved, _real, 
    _index, _lookup, _parts, config_cache, frozen, _drop, shared, locate, find)
from .definitions import (read, table_rows, _CHOSEN_KEYS, chosen_branches, _branched, _written_out, 
    _NOT_INHERITED, place, base_of, file_base, _parent, merge, STEP_KINDS, step_id, patch_steps, 
    _deep, join_comments, _stamp, expand, _current, stamp, watching, seen, unchanged, _expand, spliced, _splice, 
    _use, _filled)
from .params import (declared, examples, resolve, _from_table, _choice, _TYPES, typed, 
    chosen, _uses_params, _subst, _FUNCS, evaluate, _Refused, _refuse, _BINS, _UNARY, 
    _CMPS, _GLOBALS, _compile)
from .keys import (Keys, unused, warn_unused, DEFINITION_KEYS, load_obj, _BadValue, 
    _bad_definition, TYPES, Key, _is, declare_definition, definition_keys, 
    validate_keys)
from .listing import (ls, _ls, _NOT_REFS, _in_selected_paths, _selected_used, _named, 
    in_path, file_tags, map_tags)
from .loading import (tagged, _RESOLVED_KEPT, resolve_file, load, load_ref, load_given)
from .links import (links, check_link, link_of, linked)
from .write import (new, _FIRST, WIDTH, format_json, _has_bundles, comment_lines, _format_comment, 
    save, _plain, _destination, file_obj, LOG_CODING, LOG_CODING_TYPES, LOG_SCRAM, LOG_MOD, 
    LOG_MOD_CONST)
