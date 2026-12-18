"""Strings of the _config package (rpps._strings)"""

# ---- _config/current.py

is_not_a_config_path_s = (
    "{name!r} is not a config path's name (letters, digits, _ - .; {builtin!r} is the shipped one's)"
)

# ---- _config/definitions.py

a_definition_that_is_needed_is = (
    "a definition that is needed is in none of the config paths (rpps.config_paths); the shipped ones are left out "
    "by use_shipped(False) or $RPPS_CONFIG_SHIPPED=0"
)
abstract_a_parent_for_other_definitions = (
    "{path}: abstract (a parent for other definitions to extend), load one of its children"
)
its_name_is_a_param_s = "{where}: its name is a param's name (letters, digits, _)"
is_taken_by_a_param_or = "{where}: {name!r} is taken by a param or another branch"
takes_not = "{where}: takes {list_chosen_keys}, not {extra}"
needs_branches = "{where}: needs \"branches\": {{name: [steps]}}"
the_branch_names_hold_a_quote = "{where}: the branch names {bad} hold a quote"
its_default_is_not_one_of = "{where}: its default {default!r} is not one of the branches {list_chains}"
no_resource_have = "{domain}/{join_parts}: no resource {domain!r}, have {domains}"
a_definition_is_in_one_of = "{domain}/{join_parts}: a {domain} definition is in one of the folders {sorted_d_loaders}"
not_in_a_config_folder_rp = "{path}: not in a config folder (rp.add_config_path), so the folder can't say what it is"
extends_but_the_file_is_not = (
    "{path}: extends {ref!r}, but the file is not in a config folder, so there is nowhere to look"
)
extends_in_another_resource_a_definition = (
    "{domain}/{join_parts}: extends {ref!r} in another resource; a definition extends one of its own kind"
)
extends_which_is_not_a_definition = "{domain}/{join_parts}: extends {ref!r}, which is not a {domain} definition"
steps_takes_a_list_of_steps = "steps: {v_key!r} takes a list of steps, not {v!r}"
steps_takes_a_dict_merged_into = "steps: {v_key!r} takes a dict (merged into the step) or null (taken out), not {v!r}"
a_comment_is_a_string_or = "{where}: a comment is a string or a list of strings, not {x!r}"
base_is_the_folder_the_file = (
    "{path}: \"base\" is the folder the file is in ({base!r}), take the key out (python -m rpps fmt <config dir> "
    "does)"
)
extends_loops = "extends loops: {join_str_p}"
use_takes_names_or_use_name = "{where}: \"$use\" takes names, or {{\"$use\": name, \"$with\": {{...}}}}, not {n!r}"
use_is_not_under_define = "{where}: \"$use\" {n!r} is not under \"define\" ({sorted_defs})"
define_uses_itself = "{where}: \"define\" uses itself: {join_using_n}"
use_only_objects_merge_with_each = (
    "{where}: \"$use\" {v_use!r}: only objects merge, with each other or with other keys"
)

# ---- _config/files.py

is_ambiguous_use_one_of = "{domain}/{ref} is ambiguous, use one of {sorted_f_relative_to}"

# ---- _config/keys.py

a_step_builder_reads_the_key = "a step builder reads the key {k!r}, which its declaration lacks (rpps.profile.steps)"
no_loader_for_base_in_have = "No {domain} loader for base {obj_get_base!r} in {name}, have {sorted_d_loaders}"
key_no_type_have = "key {v!r}: no type {bad!r} (have {sorted_types})"

# ---- _config/links.py

link_is_not = "{where}: \"link\" is {{field: value}}, not {link!r}"
link_pairs_is_a_list_of = "{where}: link \"pairs\" is a list of profile names, not {v!r}"
link_has_no_field_has = "{where}: link has no field {field!r} (has {join_known_pairs})"
link_is_one_or_more_of = "{where}: link {field} is one or more of {join_known_field}, not {v!r}"
not_found = "{domain}/{name}: not found"
no_link_field_have = "no link field {field!r} (have {join_known_pairs})"
no_link_have = "no link {field} {bad!r} (have {join_known_field})"

# ---- _config/loading.py

no_tag_have = "No tag {unknown!r}, have {sorted_tags}"
loading_not_found = "{domain}/{name}: not found{hint_domain_name}"
loading_no_resource_have = "{ref}: no resource {domain!r}, have {domains}"
name_a_definition_below_have = "{ref}: name a definition below {domain}/, have {ls_domain}"

# ---- _config/params.py

unknown_parameter_s_it_takes = "{name}: unknown parameter(s) {unknown}; it takes {sorted_decl_or}{near}"
parameter_s_needed_e_g_load = "{name}: parameter(s) {missing} needed, e.g. load(..., {missing_2}=...)"
derive_is_a_parameter_s_name = "{name}: derive {k!r} is a parameter's name"
param_no_table = "{name}: param {k}: no table {spec_table!r}"
param_table_needs_one_key_column = "{name}: param {k}: table {spec_table!r} needs one key column"
column_no_table = "column(): no table {table!r}"
row_no_table = "row(): no table {table!r}"
row_table_has_no_row = "row(): table {table!r} has no row {v_key!r}"
is_not = "{name}: {k}={v!r} is not {an_if_t} {t}"
is_below_its_minimum = "{name}: {k}={v!r} is below its minimum {spec_min}"
is_above_its_maximum = "{name}: {k}={v!r} is above its maximum {spec_max}"
is_not_one_of_its_choices = "{name}: {k}={values_k!r} is not one of its choices {list_choices}"
is_not_a_parameter_or_a = "{name}: {v_param!r} is not a parameter or a choice's field ({sorted_values})"
can_t_parse = "{name}: can't parse {expr!r}: {e_msg}"
is_not_allowed_in_a_definition = "{name}: {expr!r}: {e} is not allowed in a definition expression"
uses_which_is_not = "{name}: {expr!r} uses {k!r}, which is not {what} ({sorted_values})"

# ---- _config/paths.py

select_paths_no_config_path_rpps = (
    "select_paths: no config path {unknown} ($RPPS_SELECT_PATHS or rp.select_paths){suggest_unknown_have}; have "
    "{list_dict_fromkeys}"
)

# ---- _config/reading.py

a_definition_is_a_json_object = "{path}: a definition is a JSON object"
variants_takes = "{f}: \"variants\" takes {{\"columns\": [\"name\", ...], \"rows\": [[...], ...]}}"
variants_is_not_a_column_a = "{f}: variants: {c!r} is not a column a variant can set"
variants_the_row_does_not_have = "{f}: variants: the row {row!r} does not have the {len_cols} values of {cols}"
variants_is_not_a_name_lowercase = "{f}: variants: {row!r} is not a name (lowercase letters, digits, _ - .)"
variants_twice = "{f}: variants: {name!r} twice"
variants_goes_inside_which_another_column = "{f}: variants: {c!r} goes inside {h!r}, which another column sets"
reading_a_definition_is_a_json_object = "{f}: a definition is a JSON object"
the_variant_is_also_a_file = "{f}: the variant {name!r} is also a file, {vf}"

# ---- _config/selection.py

tags_json_in_is_a_list = "tags.json {t!r}: \"in\" is a list of tags"
tags_json_is_in_which_is = "tags.json {t!r} is in {parent!r}, which is no tag"
tags_json_is_in_itself = "tags.json: {t!r} is in itself"
select_tags_no_tag_rpps_select = (
    "select_tags: no tag {unknown} ($RPPS_SELECT_TAGS or rp.select_tags), have {sorted_tags}"
)

# ---- _config/write.py

is_not_a_definition_name_use = (
    "{ref!r} is not a definition name: use lowercase letters, digits, _ - . in folders and name"
)
save_no_destination_pass_dest_config = (
    "save: no destination; pass dest=<config dir> or add one with rp.add_config_path(dir)"
)
exists_overwrite_true_replaces_it = "{file} exists (overwrite=True replaces it)"
a_definition_is_resource_name = "{ref!r}: a definition is <resource>/<name>"
a_template_starts_a_profile_not = "{ref}: a template starts a profile, not a {domain} definition"
no_template = "no template {template!r}{hint_profile_tname}"
would_be_its_own_parent_give = "{ref} would be its own parent: give it another name"
no_definition = "no {domain} definition {extends!r}{hint_domain_parent}"
say_which_kind_with_type = "{ref}: say which kind with --type: {join_named}"
no_type_have = "{ref}: no type {type!r}{suggest_type_named} (have {join_named})"
save_names_several_config_directories_give = (
    "save: {dest!r} names several config directories ({join_map_str}): give the path"
)
a_definition_does_not_go_in = (
    "a {obj_base!r} definition does not go in {domain}/{join_parts}, whose folder says {base!r}"
)
rpps_config_is_not_a_folder = "$RPPS_CONFIG: {entry} is not a folder: there are no definitions to read in it"
not_used_misspelled_or_not_a = "{where}: {join_repr_k} not used (misspelled, or not a setting of what it names){near}"
param_not_a_setting_of_a = (
    "{name}: param {k}: {join_map_repr} not a setting of a param ({join_param_keys}){join_suggest_s}"
)
steps_no_step_to_patch = "steps: no step {sid!r} to patch (have {have})"
steps_more_than_one_step_to_patch = "steps: more than one step {sid!r} to patch (have {have}; give them \"id\"s)"
config_cache_in_memory_is_not_needed = (
    "config_cache(True) in memory only is not needed: a search looks at the config's files once, and the rest is cheap. "
    "Use config_cache(True, disk=True) (or `python -m rpps cache`) for slow storage; the memory-only mode goes in the release after this one")
