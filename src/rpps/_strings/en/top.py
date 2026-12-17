"""Strings of rpps's top-level modules (rpps._strings)"""

# ---- _accel.py

rpps_gpu_none_or_wgpu = "RPPS_GPU={want!r}: none or wgpu"
no_gpu_adapter = "no GPU adapter"
rpps_gpu_no_usable_gpu = "RPPS_GPU={want}: no usable GPU ({type_e_name}: {e})"

# ---- _definitions_doc.py

no_declared_definitions_have = "no declared definitions {resource!r}{config_suggest_resource} (have {join_names})"
no_type_have = "{resource}: no type {type!r}{config_suggest_type} (have {join_sorted_t})"
no_type = "{resource}: no type {type!r}"
give_the_folder_too_one_of = "{resource}: give the folder too, one of {join_title_k}"

# ---- _memory.py

rpps_max_memory_is_bytes_or = "RPPS_MAX_MEMORY is bytes, or with K, M, G (\"4G\"), not {env_get_rpps_max_memory!r}"
needs_gib_gib = "{what} needs {size:.1f} GiB, {have:.1f} GiB {of}: {hint}"

# ---- _pysdrlib.py

rpps_needs_pysdrlib_which_is_not = "rpps needs pysdrlib >= {need}, which is not installed: pip install -U pysdrlib"
rpps_needs_pysdrlib_this_is_pip = (
    "rpps needs pysdrlib >= {need}, this is {getattr_lib_version} ({lib_file}): pip install -U pysdrlib"
)
rpps_native_did_not_load_rpps = "rpps._native did not load ({e}); rpps uses its Python loops"
rpps_native_is_stale_rebuild_it = "rpps._native is stale ({why}): rebuild it with `python -m rpps build`"
