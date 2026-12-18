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
from . import common, current, definitions, disk, files, keys, listing, loading, params, paths, reading, registry, selection, write
from . import links as _links_module
from .common import _HERE, _NAME, BUILTIN, BYTE_ORDER, KEEP, LISTED, PATH_CONFIG, _copy, close, hint, suggest
from .current import _ENV_CACHE, _PROCESS_KEPT, _check_name, _env_paths, search_memo
from .definitions import (
    _CHOSEN_KEYS,
    _NOT_INHERITED,
    STEP_KINDS,
    _branched,
    _current,
    _deep,
    _expand,
    _filled,
    _parent,
    _splice,
    _stamp,
    _use,
    _written_out,
    base_of,
    chosen_branches,
    expand,
    file_base,
    join_comments,
    merge,
    patch_steps,
    place,
    read,
    seen,
    spliced,
    stamp,
    step_id,
    table_rows,
    unchanged,
    watching,
)
from .disk import (
    SNAPSHOT_FORMAT,
    _auto,
    _entry_mtime,
    _fingerprint,
    _isdir,
    _isfile,
    _load_snapshot,
    _pmap,
    _read_tree,
    _save_snapshot,
    _scan_dir,
    _Snap,
    _snap,
    _snapshot_file,
    _subdirs,
    _walk,
    cache_dir,
    clear_snapshots,
    is_recording,
    recording,
    roots_all,
    snapshot,
    snapshot_status,
)
from .files import (
    _drop,
    _files,
    _index,
    _lookup,
    _parts,
    _real,
    _resolved,
    _roots,
    config_cache,
    find,
    find_config,
    find_file,
    frozen,
    layers,
    locate,
    shared,
)
from .keys import (
    DEFINITION_KEYS,
    TYPES,
    Key,
    Keys,
    _bad_definition,
    _BadValue,
    _is,
    declare_definition,
    definition_keys,
    load_obj,
    unused,
    validate_keys,
    warn_unused,
)
from .links import check_link, link_of, link_properties, linked, links
from .listing import _NOT_REFS, _in_selected_paths, _ls, _named, _selected_used, file_tags, in_path, ls, map_tags
from .loading import _RESOLVED_KEPT, load, load_given, load_ref, resolve_file, tagged
from .params import (
    _BINS,
    _CMPS,
    _FUNCS,
    _GLOBALS,
    _TYPES,
    _UNARY,
    _choice,
    _compile,
    _from_table,
    _refuse,
    _Refused,
    _subst,
    _uses_params,
    chosen,
    declared,
    evaluate,
    examples,
    resolve,
    typed,
)
from .paths import (
    SHIPPED_ONLY,
    _check_paths,
    add_config_path,
    config_paths,
    path_name,
    remove_config_path,
    roots,
    select_paths,
    use_shipped,
)
from .reading import _exists, _head, _json, _prefetch, _snap_file, _variant, read_raw, variants
from .registry import _LAZY_DOMAINS, EXAMPLE, Domain, _ensure, domains, register_domain
from .selection import (
    _check_tags,
    _effective,
    _tag_tuple,
    expand_tags,
    restore,
    select_tags,
    selected_paths,
    selected_tags,
    selecting,
    state,
    tag_children,
    tags,
)
from .write import (
    _FIRST,
    LOG_CODING,
    LOG_CODING_TYPES,
    LOG_MOD,
    LOG_MOD_CONST,
    LOG_SCRAM,
    WIDTH,
    _destination,
    _format_comment,
    _has_bundles,
    _plain,
    comment_lines,
    file_obj,
    format_json,
    new,
    save,
)
