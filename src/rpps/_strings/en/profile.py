"""Strings of the profile package (rpps._strings)"""

# ---- profile/_chart.py

no_definition_a_profile_s_name = (
    "{ref}: no definition (a profile's name, or <resource>/<name>: resource one of {config_domains})"
)
no_params_it_takes = "{full}: no params {unknown} (it takes {sorted_declared_or})"

# ---- profile/_check.py

no_such_file = "{ref}: no such file"
no_definition = "{ref}: no definition{config_hint_domain}"
abstract_parent_checked = "abstract (a parent for other definitions to extend): only that it reads is checked; check one of its children to load it"
not_in_a_config_directory_dir = (
    "{path}: not in a config directory (<dir>/<resource>/.../{path_name}, resource one of {config_domains}), so "
    "the folder can't say what it is"
)
loopback_data_is_random_not = "loopback data is random, {join_data}, not {kind!r}"
air_takes_not = "air takes {sorted_air}, not {unknown}"

# ---- profile/_compare.py

comparison_symbols_no_profile_with_an = "Comparison.symbols: no profile with an OFDM step was given"
compare_has_no_ofdm_step_that = "compare: {profile} has no OFDM step that says how long a frame is: give frame"
compare_are_a_profile_s_parameters = "compare: {sorted_params} are a profile's parameters, and no profile was given"
compare_has_no_samples = "compare: {the_transmission_if} has no samples"

# ---- profile/_compose.py

takes_id_and_args_not = "{where}: takes \"id\" and \"args\", not {extra}"
profiles_include_each_other = "{where}: profiles include each other: {join_loading_ref}"
no_such_profile = "{where}: no such profile{config_hint_profile}"
it_has_sync_defaults_which_would = (
    "{where}: it has sync \"defaults\", which would not reach its steps: put them on the steps"
)
its_keys_go_inside_framed_not = "{where}: its keys go inside \"framed\", not beside it: {extra}"
no_key_it_takes = "{where}: no key {extra!r}{config_suggest_extra} (it takes {sorted_framed})"
needs = "{where}: needs {k!r}"
the_word_is_either_word_or = "{where}: the word is either \"word\" or \"symbols\""
has_labels_0_to_not = "{where}: {spec_constellation} has labels 0 to {bps}, not {bad}"
the_word_is_given_inline_0x = "{where}: the word is given inline (0x or 0b digits), not by a definition's name"
the_word_does_not_fit_in = "{where}: the word {word} does not fit in {bits} bits"
a_frame_of_symbols_is_bits = (
    "{where}: a frame of {length} symbols is {length_bps} bits, no longer than its word ({bits})"
)
a_symbol_of_is_one_bit = (
    "{where}: a symbol of {spec_constellation} is one bit, so the word cannot start part way into one"
)

# ---- profile/_trace.py

expected_bits_0_and_1_or = "expected bits: 0 and 1, or 0x... hexadecimal, not {value!r}"
profile_nothing_was_transmitted = "profile {name}: nothing was transmitted"
trace_give_samples_x_and_fs = "trace: give samples (x and Fs) or loopback=True"
trace_the_sample_rate_fs = "trace: the sample rate Fs"
profile_step_its_steps = "profile {name}: {no_if_not} step {until!r} (its steps: {join_names})"
trace_set_is_step_id_key = "trace set: {target!r} is step_id.key"
trace_set_step = "trace set: {no_if_not} step {sid!r}"

# ---- profile/batch.py

batch_a_frame_of_items_is = "batch: a frame of {n} items is too long to number"
batch_does_more_than_move_items = "batch: {join_str_op} does more than move items (its class says BATCH = {moves!r})"
batch_items_are_not_frames_of = "batch: {len_data} items are not {count} frames of one length"
batch_the_frames_differ_it_takes = "batch: the frames' {each} differ; it takes them all together"
batch_frames_that_are_not_whole = "batch: {each_f}: frames that are not whole codewords of {block}"

# ---- profile/branch.py

take_is_a_list_of_start = (
    "{where}: take is a list of [start, end] ranges, or {{\"ranges\": [...], \"unit\": items, \"every\": items}}"
)
a_range_is_start_end_end = "{where}: a range is [start, end] (end null: to the frame's end), not {r!r}"
range_is_empty_or_negative = "{where}: range {r} is empty or negative"
unit_whole_groups_of_at_least = "{where}: unit {unit}: whole groups of at least one item"
ranges_within_every_items_end_there = "{where}: ranges within every {every} items end there, not {ranges}"
unit_is_a_whole_number_of = "{where}: \"unit\" is a whole number of the trunk's items a frame item, not {unit!r}"
take_of_a_unit_scales_fixed = "{where}: take of {b!r}: a \"unit\" scales fixed ranges, not those a step says"
name_for_the_one_counted_then = (
    "{where}: {{name: {{\"step\", \"rx\", \"tx\", \"mod\"}} for the one counted, then name: expression for those "
    "worked out from it}}, not {spec!r}"
)
the_first_is_the_one_counted = (
    "{where}: the first is the one counted ({{\"step\", \"rx\", \"tx\"}}), the rest expressions over it, not "
    "{list_spec}"
)
takes_step_whose_fields_count_it = (
    "{where}: {name!r} takes \"step\" (whose fields count it on receive), \"rx\" (its value from them), \"tx\" "
    "(from k, the frames sent), \"mod\" and \"values\", not {c!r}"
)
a_signaled_take_is_and_takes = (
    "{where}: a signaled take is {{\"step\": <step id>, \"ranges\": [...]}} and takes {sorted_take_keys}; got "
    "{sorted_spec}"
)
a_signaled_take_needs_a_step = "{where}: a signaled take needs a step"
is_a_list_of_start_end = "{where}: {v_key} is a list of [start, end] or {{\"range\": [start, end], \"count\": n}}"
a_repeated_range_is_not = "{where}: a repeated range is {{\"range\": [start, end], \"count\": n}}, not {r!r}"
a_range_s_bounds_and_count = "{where}: a range's bounds and count are whole numbers or {{\"calc\": ...}}, not {v!r}"
is_not_a_whole_number = "{v!r} is not a whole number"
ranges_in_of = "{n} ranges in {what} of {size}"
range_of_of = "range [{first}, {end}] of {what} of {size}"
take_ranges_overlap = "take ranges {ranges} overlap"
frames_of_a_fixed_frame_length = "{name}: frames of a fixed `frame` length, or started by a control, not both"
frame_lengths_are_published_by_a = (
    "{name}: frame lengths are published by a branch step with `frame`, or frames a control starts"
)
take_and_select_read_parts_of = (
    "{name}: `take` and `select` read parts of frames: the branch step needs `frame`, or a control that drives its "
    "`frame`"
)
take_select_name_branch_not_one = "{name}: take / select name branch {b!r}, not one of {list_chains}"
take_of_ranges_within_a_frame = "{name}: take of {b!r}: ranges within a frame of {frame}"
select_of_is_with_start_an = (
    "{name}: select of {b!r} is {{\"step\": <step id>, \"when\": <expression of its fields>}}, with \"start\": an "
    "expression the first frame read must satisfy, \"fresh\": true for a branch's step read in this frame only, "
    "\"delay\": frames, \"latch\": true to read every frame from the first that holds, \"missing\", \"values\" and "
    "\"and\": another rule"
)
of_the_branch_step_has_no = "{name}: {what} of {b!r}: the branch step {sid!r} has no \"counters\""
of_delay_is_a_number_of = "{name}: {what} of {b!r}: \"delay\" is a number of frames, 0 or more, not {delay!r}"
of_fresh_is_for_a_branch = (
    "{name}: {what} of {b!r}: \"fresh\" is for a branch's step ({sid!r} is the trunk's, whose fields hold from "
    "where they are published)"
)
of_a_step_of_the_trunk = "{name}: {what} of {b!r}: {sid!r}: {why}: a step of the trunk, or of a branch before {b!r}"
fields_are_for_transmitting = "{name}: fields are for transmitting"

# ---- profile/branch_tx.py

the_branch_step_s_tx_takes = "{name}: the branch step's \"tx\" takes {sorted_tx_keys}, not {sorted_set_tx}"
points_is_a_0_s_item = "{name}: \"points\" is [a 0's item, a 1's], not {spec_points!r}"
tx_fields_names_no_step = "{name}: \"tx\" \"fields\" names no step {bad}"
tx_receive_only_names_no_branch = "{name}: \"tx\" \"receive_only\" names no branch {bad}"
a_branch_transmitter_takes_a_periodic = "{name}: a branch transmitter takes a periodic plan, not {plan!r}"
the_plan_names_branches_not_of = "{name}: the plan names branches {bad}, not of {list_chains}"
frames_counts_the_frames_of_a = (
    "{name}: frames= counts the frames of a plan (\"tx\": {{\"plan\"}}, or tx(plan=)) or of the branch step's "
    "\"counters\""
)
a_branch_s_data_is_a = "{name}: a branch's data is a list, drawn on as its frames want it, not {data_b!r}"
the_plan_takes_and_a_list = "{name}: the plan takes {list_named} (and a list for a branch {list_chains}), not {bad}"
frame_carries_give_them_by_name = "{name}: frame {k} carries {missing}: give them by name"
frames_fields_for = "{name}: {len_frames} frames, fields for {len_each}"
a_frame_is_of_the_branches = "{name}: a frame is {{branch: bits}} of the branches {list_chains}"
fields_are_step_id_no_step = "{name}: fields are {{step id: {{field: value}}}}: no step {bad}"
fields_go_with_their_frames_data = "{name}: fields go with their frames' data ({{}} for a frame of headers alone)"
idle_names_branches_not_of = "{name}: \"idle\" names branches {bad}, not of {list_chains}"
packets_go_to_a_branch_say = "{name}: packets go to a branch {sorted_fills}: say which"
no_branch = "{name}: no branch {branch!r} ({list_chains})"
no_idle_it_does_not_say = "{name}: no \"idle\": it does not say what it sends with no data, so it can't go on"
a_transmitter_that_never_stops_has = (
    "{name}: a transmitter that never stops has frames of a plan or of counters (their fields are their number's); "
    "this one's are given"
)
tx_fields_lists_of_and = "{name}: \"tx\" \"fields\" {sid}: lists of {len_each} and {len_v}"
branch_only_receives_tx_receive_only = "{name}: branch {name_2!r} only receives (\"tx\" \"receive_only\")"
frame_bits_for_branch_which_its = (
    "{name}: frame {k}: bits for branch {name_2!r}, which its fields don't select ({r_when_for})"
)
a_message_for_a_header_of = "{name}: a message for a header {kind!r} of {st_id_for}"
branch_only_its_first_header_is = (
    "{name}: branch {name_2!r}: only its first header ({first!r}) is sent several times a frame, not {bad}"
)
branch_payloads_for_headers = "{name}: branch {name_2!r}: {len_blocks} payloads for {len_many} headers"
step_takes_no_as_a_frame = "{name}: step {st_id!r} takes no {bad} as a frame's field"
a_signaled_take_needs_the_frame = "{name}: a signaled take needs the frame's length: \"tx\": {{\"frame\": ...}}"
frame_branch = "{name}: frame {k}: branch {name_2!r}: {why}"
branch_a_take_with_every_needs = "{name}: branch {name_2!r}: a take with \"every\" needs the frame's length"
frame_of_items_is_short_of = "{name}: frame {k} of {length} items is short of branch {name_2!r}'s ranges"
branch_one_open_range_a_branch = "{name}: branch {name_2!r}: one open range a branch, or \"tx\" \"frame\""
frame_branches_each_give_whole_frames = (
    "{name}: frame {k}: branches {whole} each give whole frames: \"tx\" \"combine\": \"overlay\" lays one over "
    "another"
)
tx_combine_add_sums_whole_frames = "{name}: \"tx\" \"combine\" \"add\" sums whole frames: branches {cut} have a take"
s_not = (
    "{where}: {{\"range\": [a, b] or \"after\": branch, one of \"sequence\", \"word\" (with \"bits\"), "
    "\"scramble\", \"balance\" and \"map\" (with \"symbols\"), \"if\"}}, not {spec!r}"
)
add_lays_a_map_s_cells = "{where}: \"add\" lays a \"map\"'s cells over those of the regions before it"
after_names_a_branch_of_not = "{where}: \"after\" names a branch of {list_chains}, not {out_after!r}"
ports_is_of_a_map_its = "{where}: \"ports\" is of a \"map\": its cells on each transmit port"
names_a_step_with_a_word = "{where}: {{\"step\": id}} names a step with a \"word\" or \"words\", not {spec_sequence!r}"
map_fills_a_range_of_one = "{where}: map {spec_map!r} fills a \"range\" of one of its frames, {a_map_with}"
balance_is_with_a_range = (
    "{where}: \"balance\" is {{\"over\": [a, b], \"values\": [...], \"total\": t}} with a \"range\""
)
balance_values_gives_each_word_of = (
    "{where}: \"balance\": \"values\" gives each word of the range's {width} bits one of 0..{width_2}, and "
    "\"over\" is whole words of them"
)
word_needs_bits = "{where}: word {w!r} needs \"bits\""
range_holds_items_its_word = "{where}: range {list_at} holds {at_at} items, its word {len_held}"
items_to_fill_from = "{where}: {n} items to fill from {len_held}"
known_the_frame_holds_symbols_give = (
    "{name}: \"known\": the frame holds symbols: give the branch step \"points\" (what a 0 and a 1 are sent as), "
    "or a sequence of symbols"
)
rate_the_items_a_second_of = "{name}: rate= the items a second of a frame (the trunk's first transmit step's input)"
s_not = "{where}: {{\"on\": [[a, b], ...], \"ramp\": items, \"if\": expression}}, not {spec!r}"
on_holds_first_end_ranges_of = "{where}: \"on\" holds [first, end] ranges of a frame's items, not {spec_on!r}"
ramp_is_items_not = "{where}: \"ramp\" is items, not {ramp}"
tx_keyed_can_t_say_its = "{name}: \"tx\" \"keyed\": {op} can't say its items a symbol"

# ---- profile/burst.py

one_fields_at_and_freq_a = "{name}: one fields, at and freq a burst (or one for all)"
a_burst_is_a_data_block = "{name}: a burst is a Data block (rp.Data(bits, Fs=..., sps=...)), not {type_data_name}"
burst_rate_the_items_a_second_of = "{name}: rate= the items a second of a burst's frame (its branch step's)"

# ---- profile/catalogue.py

requires_has_no_takes = "{name}: requires has no {sorted_unknown} (takes {list_keys_other})"
requires_input_not_one_of = "{name}: requires input {req_input!r}, not one of {list_inputs}"
requires_band_is_low_high_in = "{name}: requires band is [[low, high], ...] in Hz, not {band!r}"
requires_channels_is_carrier_in_hz = "{name}: requires channels is [carrier, ...] in Hz, not {at!r}"
its_rate_is_set_not = "{name}: its rate is set ({e}), not {baud:g}"
profile_not_found = "profile/{name}: not found{config_hint_profile}"
profile_no_params_has = "profile/{name}: no params {sorted_unknown} (has {sorted_decl})"
profile_requires_from_cf_sets_not = (
    "profile/{name}: requires from_cf sets {sorted_stray}, not params (has {sorted_decl})"
)
param_from_picks_one_of_its = "{where}: param {k}: \"from\" picks one of its \"choices\", and it has none"
param_from_the_choices_give_no = (
    "{where}: param {k}: \"from\": the choices {bad} give no number to compare a measured {what} with (a "
    "\"{what}\" field)"
)

# ---- profile/changes.py

a_restart_rebuilt_operators_for = "{st_id}: a restart rebuilt {len_ops} operators for {len_mine}"

# ---- profile/compiled.py

profile_a_batch_of_1_frame = "profile {profile_name}: a batch of 1 frame or more"
profile_rx_batch_takes_a_tracker = (
    "profile {name}: rx(batch=) takes a tracker, OFDM and a channel estimate ahead of the branches"
)
profile_rx_batch_takes_frames_of = (
    "profile {name}: rx(batch=) takes frames of the tracker's, `take` of one range of each by the {cell_id!r} "
    "step's fields and `select` by fields"
)
profile_rx_batch_in_branch_step = (
    "profile {name}: rx(batch=): in branch {b_name!r} step {sid!r} drives later steps by what it reads (only a "
    "step like `FrameOrder`, by how much it is given, can)"
)
profile_rx_batch_gives_items_for = "profile {name}: rx(batch=): {b_name} gives {lengths_i} items for frames of {size}"

# ---- profile/continuous.py

continuoustx_the_encoder_is_made_with = "ContinuousTx: the Encoder is made with continuous=True"

# ---- profile/control.py

table_key_is_not_a_column = "table {name}: key {missing} is not a column of {columns}"
table_row_has_values_for_columns = "table {name}: row {r} has {len_r} values for {len_columns} columns"
table_needs = "table {name}: needs '{k}'"
controls_needs_drive_step_id = "{where}: controls[{header!r}] needs 'drive': {{step id: {{parameter: source}}}}"
controls_at_is_frame_not = "{where}: controls[{header!r}] 'at' is \"frame\", not {obj_at!r}"
controls_delay_not_given_by_fields = "controls[{header!r}]: delay {delay} not given by fields {fields}"
controls_frame_not_given_by_fields = "controls[{header!r}]: frame {frame} not given by fields {fields}"
controls_step_ids = "{where}: controls {what} {sid!r}: {no_such_step} (step ids: {sorted_by_id})"
controls_drives_which_cannot_take_it = (
    "{where}: controls[{header!r}] drives {sid}.{p}, which {st_category}:{st_kind} cannot take (it takes "
    "{sorted_st_controls}{also})"
)
controls_drive_but_its_definition_takes = (
    "{where}: controls drive {sid}.{p}, but its definition takes {sorted_have_or}"
)

# ---- profile/decoder.py

profile_no_message_kinds_gives = "profile {name}: no message kinds {sorted_kinds_set} (gives {desc_kinds})"
needs_of_channel_samples_at_hold = (
    "{name} needs {units_format_bw} of channel; samples at {units_format_fs} hold {units_format_fs_2}"
)
leaves_the_symbol_rate_open_give = "{name} leaves the symbol rate open: give it (baud)"
demod_unknown_keys = "demod: unknown keys {unknown}"
samples_one_channel_a_1_d = "samples: one channel, a 1-D array"

# ---- profile/detect.py

is_not_a_param_with_choices = "{where}: {p!r} is not a param with \"choices\""
try_is_of_params_not_among = "{where}: \"try\" is {{param: [values]}} of params not among \"params\", not {tries!r}"
accept_a_message_kind_an_estimate = "{where} accept: a \"message\" kind, an estimate (\"est\"), or both"
accept_est_is_step_id_key = (
    "{where} accept: \"est\" is \"<step id>.<key>\" of stream.est (or a list: any of them), with its \"min\""
)
learn_are_not_params_of_the = "{where} learn: {bad} are not params of the profile"
until_no_such_step = "{where}: until {until!r}: no such step"
no_message_kinds_the_profile_gives = "{where}: no message kinds {bad} (the profile gives {sorted_kinds})"
profile_detect_needs_a_profile_loaded = (
    "profile {profile_name}: \"detect\" needs a profile loaded by name (rp.profile.load)"
)
a_window_of_at_least_one = "{name}: a window of at least one sample"

# ---- profile/encoder.py

encoder_give_the_data_rate = "Encoder: give the data rate"
ends_in_branches_whose_frames_come = "{profile_name} ends in branches, whose frames come out as they fill: no gap"
has_no_burst_step_hop_and = "{profile_name} has no burst step: hop and rate_out place bursts"
continuous_transmit = "{profile_name}: continuous transmit: {why}"
continuous_transmit_has_no_gap_what = (
    "{profile_name}: continuous transmit has no gap: what fills it is the profile's idle"
)
its_bursts_have_the_branches_send = (
    "{profile_name}: its bursts have the branches {sorted_run_chains}: send with profile.tx()"
)
encoder_fm_needs_a_rate = "{profile_name}: its audio is sent over FM, which needs {need} or more and the transmitter makes {fs}: raise its sps, or center=0 for the bare tones"
fill_is_for_encoder_continuous_true = "{profile_name}: fill() is for Encoder(..., continuous=True)"
fill_seconds_or_units_one_of = "fill: seconds or units, one of them"
continuous_transmit_is_one_stream_no = "{profile_name}: continuous transmit is one stream: no single frames"
sends_no_link_header_no_fields = "{profile_name} sends no link header: no fields to set"
ends_in_branches_its_headers_can = "{profile_name} ends in branches: its headers can't be forced"
encoder_kind_is_not_a_branch = "Encoder {profile_name}: kind {kind!r} is not a branch's: send with profile.tx()"
encoder_which_kind_s_packets_kind = "Encoder {p_name}: which kind's packets? kind= one of {sorted_kinds}"
encoder_no_message_kind_gives = "Encoder {p_name}: no message kind {kind!r} (gives {sorted_kinds})"
encoder_kind_is_not_captured_capture = "Encoder {p_name}: kind {kind!r} is not captured (\"capture\": false)"
encoder_an_included_fcs_is_sent = "Encoder {profile_name}: an included FCS is sent last"
encoder_kind_has_no_header_step = "Encoder {profile_name}: kind {kind!r} has no header step to read a header with"
encoder_the_packet_s_header_fails = "Encoder {profile_name}: the packet's header fails its CRC"
encoder_a_packet_of_parts_can = (
    "Encoder {profile_name}: a packet of parts {rule_include} can't be split back to its payload"
)

# ---- profile/fuzz.py

all_of_bits_is_too_many = "{where}: \"all\" of {bits} bits is too many (give a range, or \"edges\")"
a_sweep_is_all_edges_lo = "{where}: a sweep is \"all\", \"edges\", \"lo..hi\" or \"a,b,c\", not {spec!r}"
no_whole_number_field = "{where}: no whole-number field {name!r} ({sorted_fields})"

# ---- profile/group.py

a_group_needs_a_gpu = "a Group needs a GPU"
a_backlog_with_the_index_of = "a backlog: with the index of its first sample"

# ---- profile/idle.py

idle_gives_its_filler_as_one = "{name}: \"idle\" gives its filler as one of {list_content}, not {given_or_none}"
idle_unit_takes_bits_head_and = "{name}: \"idle\" \"unit\" takes bits, head and fill (needs bits), not {sorted_u}"
idle_payload_is_hexadecimal_0x1fff_not = "{name}: \"idle\" \"payload\" is hexadecimal (\"0x1FFF\"), not {text!r}"
idle_payload_is_whole_bytes_an = (
    "{name}: \"idle\" \"payload\" is whole bytes (an even number of hexadecimal digits), not {text!r}"
)
a_branch_profile_s_idle_is = (
    "{name}: a branch profile's \"idle\" is {{\"branches\": {{branch: feed}}}}, one feed for each branch that "
    "draws items, not {sorted_spec}"
)
idle_branch_takes_not = "{name}: \"idle\" branch {b!r} takes {sorted_branch_keys}, not {sorted_set_feed!r}"
idle_takes_not = "{name}: \"idle\" takes {sorted_keys}, not {sorted_set_spec}"
idle_warm_and_tail_are = "{name}: \"idle\" warm and tail are 0 or more units, frame 1 or more"
give_data_or_flush_true = "{name}: give data, or flush=True"
data_is_a_data_block_rp = "{name}: data is a Data block (rp.Data(bytes, Fs=..., sps=1)), not {type_data_name}"
the_data_ends_part_way_through = (
    "{name}: the data ends part way through a unit ({given} bits, units of {len_unit}): a continuous transmitter's "
    "data is whole units"
)
packets_go_through_the_call_a = (
    "{name}: packets go through the call (a unit stream's data is whole units): queue() is for a branch "
    "transmitter's frames"
)
idle_units_go_on_a_stream = (
    "{name}: idle units go on a stream that has started (send its first data first, or give `rate`)"
)
a_flag_idle_is_not = "{name}: a flag \"idle\" is {{\"fill\": \"flag\", \"at\": the frame step}}, not {spec}"
the_frame_definition_does_its_own = (
    "{name}: the frame definition does its own NRZI, which the filler can't go through: use a {{\"code\": "
    "\"line\", \"name\": \"nrzi\"}} step"
)
the_first_idle_flags_of_a = "{name}: the first idle flags of a transmission need `rate`"
a_carrier_idle_is_not = "{name}: a carrier \"idle\" is {{\"carrier\": true}}, not {spec}"
the_carrier_idle_s_level_is = (
    "{name}: the carrier idle's level is found by sending {settings_continuous_probe_bits} bits through the chain, "
    "which refused them: {e}"
)
packets_go_through_the_call_queue = "{name}: packets go through the call: queue() is for a branch transmitter's frames"
the_first_idle_carrier_of_a = "{name}: the first idle carrier of a transmission needs `rate`"

# ---- profile/parallel.py

parallel_starts_at_step_ids = "{where}: parallel starts at {marker!r}: {no_such_step} (step ids: {ids})"
parallel_from_but_publishes_fields_and = (
    "{where}: parallel from {marker!r}, but {header!r} publishes fields and is inside it: a header sits in the "
    "serial front, the region takes the fields it resolved"
)
drives_which_builds_the_step_again = (
    "{where}: {header!r} drives {sid}.{loads}, which builds the step again: not allowed in a parallel region"
)
drives_after_the_fact_a_late = (
    "{where}: {header!r} drives {sid!r} after the fact (a late change, which the serial runner re-runs): not "
    "allowed in a parallel region"
)
step_is_in_the_parallel_region = (
    "{where}: step {st_id!r} ({st_category}:{st_kind}) is in the parallel region from {marker!r} but is not frame "
    "scoped: {join_why}"
)

# ---- profile/pipeline.py

rx_workers_1_process_of_branches = "rx(workers=): 1 process of branches or more"
rx_workers_groups_of_the_branches = (
    "rx(workers=): groups of the branches, each once and in order {list_order}, not {groups}"
)
profile_rx_workers_takes_a_receiver = (
    "profile {profile_name}: rx(workers=) takes a receiver with steps and then branches"
)
the_process_of_ended_exit_code = (
    "{value!r}: the process of {g} ended (exit code {p_exitcode}; -9: killed, as when memory runs out)"
)
is_closed = "{value!r} is closed"
pipeline_fields_are_for_transmitting = "{rx_name}: fields are for transmitting"

# ---- profile/profile.py

profile_no_steps = "profile {name}: no steps"
profile_a_parallel_region_and_branches = "profile {name}: a parallel region and branches together are not supported"
profile_controls_params_load_a_burst = (
    "profile {name}: controls[{header!r}] \"params\" load a burst's own steps: only a burst or search step's entry "
    "has them"
)
profile_controls_gives_which_are_not = (
    "profile {name}: controls[{header!r}] gives {bad}, which are not params of the profile ({sorted_params})"
)
profile_detect_and_a_parallel_region = "profile {name}: \"detect\" and a parallel region together are not supported"
profile_controls_params_need_a_profile = (
    "profile {name}: controls \"params\" need a profile loaded by name (rp.profile.load)"
)
profile_capture_rules_for_kinds_it = (
    "profile {name}: capture rules for kinds it doesn't give: {sorted_unknown} (gives {sorted_kinds})"
)
profile_one_branch_step_the_last = "profile {name}: one branch step, the last (it ends the chain)"
needs_branches = "{where}: needs 'branches': {{name: [steps]}}"
transmit_only_is_a_list_of = "{where}: \"transmit_only\" is a list of its branches, not {bad_if_isinstance!r}"
order_is_not_the_branches_read = "{where}: order {order} is not the branches read {sorted_read}"
step_ids_are_in_several_branches = "{where}: step ids {dup} are in several branches (a control names one step)"
no_step_after_it_maps_symbols = "{where}: no step after it maps symbols to bits, to make its symbols with"
profile_no_step_after_it_maps_symbols = "{where}: no step after it maps symbols to bits, to make its waveform with"
profile_profile_no_message_kinds_gives = "profile {name}: no message kinds {sorted_unknown} (gives {sorted_have})"
profile_rx_batch_does_not_go = (
    "profile {name}: rx(batch=) does not go with parallel, progress, workers or a searching \"detect\""
)
profile_rx_workers_does_not_go = (
    "profile {name}: rx(workers=) does not go with parallel, progress or a \"detect\" that searches"
)
profile_detect_with_a_parallel_region = (
    "profile {name}: \"detect\" with a parallel region is not supported (give {detect_params} to run without it)"
)
profile_has_no_parallel_region_no = (
    "profile {name}: has no parallel region (no \"parallel\" in its definition) and no burst step"
)
profile_a_burst_step_and_a = "profile {name}: a burst step and a parallel region together are not supported"
profile_no_step_left_to_receive = "profile {name}: no step left to receive{if_kinds_is} with"
one_burst_step = "{where}: one burst step"
profile_branches_and_a_parallel_region = "profile {name}: branches and a parallel region together are not supported"
profile_a_burst_step_inside_a = "profile {name}: a burst step inside a branch is not supported"
profile_control_in_branch_drives_in = (
    "profile {name}: control {e_header!r} in branch {frm!r} drives {sid!r} in {to!r}, which runs before it (order "
    "{list_nested})"
)
profile_controls_at_frame_is_a = (
    "profile {name}: controls {early}: \"at\": \"frame\" is a header's in a branch, of a branch step with `frame` "
    "or frames a control starts"
)
profile_the_branch_step_s_controls = (
    "profile {name}: the branch step's controls drive steps inside its branches, not {beyond}"
)
profile_receives_only = "profile {name}: receives only: {why}"
profile_a_plan_is_for_a = "profile {name}: a plan is for a transmitter that ends in branches"
profile_idle_at_is_no_step = "profile {name}: \"idle\" \"at\" {at!r} is no step ({st_id_for})"
profile_controls_drives_across_idle_at = "profile {name}: controls[{e_header!r}] drives across \"idle\" \"at\" {at!r}"
profile_idle_fill_sends_a_framing = (
    "profile {name}: \"idle\" \"fill\" {idle_fill!r} sends a framing's flags: \"at\" is the frame step, with steps "
    "before it in the chain (found {len_frames} frame steps from it on)"
)
profile_one_burst_step = "profile {name}: one burst step"

# ---- profile/receive.py

gpu_true_false_or_require_not = "gpu: True, False or \"require\", not {gpu!r}"
signal_is_being_received_remove_it = "signal {v_key} is being received: remove it first"
signal_can_t_be_received_on = "signal {v_key} can't be received on a GPU: {plan}"
signal_memory_holds_no_more_than = (
    "signal {v_key}: memory holds no more than the {len_signals} received; remove one, or see RPPS_MAX_MEMORY"
)

# ---- profile/reply.py

reply_rules_not_json = "reply rules {rules}: not JSON: {e}"
reply_rules_are_state_rules_not = "reply rules are {{\"state\": {{...}}, \"rules\": [...]}}, not keys {sorted_rules}"
at_counts_from_the_message_s = "{where}: \"at\" counts from the message's time, and this message has none"
no_profile_to_send_with_give = (
    "{where}: no profile to send with: give the Responder an Encoder, or the rule a \"profile\""
)
ends_in_branches_its_check_can = "{where}: {enc_profile_name} ends in branches: its check can't be spoiled"
a_payload_is_hex_echo_or = "{where}: a payload is hex, \"echo\" or {{\"expr\": ...}}, not {p!r}"

# ---- profile/runner.py

several_controls_could_frame_the_transmit = (
    "{name}: several controls could frame the transmit side: {e_header_for} (one of several says its \"frame\": "
    "items, or \"call\")"
)
controls_frame_step_is_no_step = (
    "{name}: controls[{e_header!r}] frame_step {e_frame_step!r} is no step ({sorted_step_slots})"
)
controls_both_frame_step_on_transmit = "{name}: controls {h_for_h} both frame step {slots_at_step!r} on transmit"
step_cuts_messages_inside_the_re = "{name}: step {sid!r} cuts messages inside the re-run span"
several_controls_frame_the_transmit_side = (
    "{name}: several controls frame the transmit side: fields are {{header: fields}} of {sorted_framers}, not "
    "{fields}"
)
given_fields_but_no_header_s = "{name}: given fields {fields}, but no header's controls take them on transmit"

# ---- profile/search.py

try_an_each_value_is_a = "try: an each value is a list or {{\"range\": [first, end, step]}}, not {v}"
try_needs_hypotheses_each_or_hypotheses = "try: needs hypotheses (\"each\" or \"hypotheses\")"
no_hypothesis_value_have = "{where}: no hypothesis value {name!r} (have {sorted_hyp})"
try_accept_is_checked_a_frame = (
    "try {name}: accept is \"checked\" (a frame whose check passes: the default) or \"unfailed\" (one that was not "
    "failed, for a chain with no check of its own after a code's), not {accept!r}"
)
try_a_frame_of_1_item = "try {name}: a frame of 1 item or more"
search_try_a_frame_of_1_item = "try {name}: a frame of 1 item or more, not {frame}"

# ---- profile/steps/_core.py

core_needs = "{where}: needs '{v_key}'"
no_step_category_have = "no step category {category!r} (have {sorted_registry})"
step_is_registered_already = "{category} step {kind!r} is registered already"
method_is_registered_already = "{kind} method {method!r} is registered already"
no_method_have = "{kind}: no method {method!r}{config_suggest_method} (have {join_sorted_table})"
class_step_is_not_a_class = (
    "{cat} class step: {path!r} is not a {base_name} class (a module path, e.g. {rpps_signal_dcblock})"
)
class_step_does_not_name_it = "{cat} class step: {path} does {own}, not {cat}: name it in a {str_own_lower} step"
class_step_is_a_stage_not = (
    "{cat} class step: {path} is a Stage, not a Pipe that encodes and decodes: name it in a signal, sync or wave "
    "step"
)
is_not_a_word = "{where}: {name!r} is not a word"
the_word_needs_bits_its_length = "{where}: the word {w!r} needs `bits`, its length (or write it as 0x or 0b digits)"
tune_is_the_step_s_tuning = "{cat} {kind}: \"tune\" is the step's tuning settings, {{name: value}}, not {inside!r}"
a_profile_step_names_one_category = (
    "a profile step names one category of {sorted_registry}, got {dict_dict_items}{near}"
)
step_no_kind_have = "{cat} step: no kind {kind!r}{config_suggest_kind} (have {join_sorted_registry})"

# ---- profile/steps/_cpm.py

wave_cpm_needs_sps_the_step = "wave cpm: needs 'sps' (the step's or the profile's): the transmitter's samples a symbol"
wave_cpm_receive_laurent_reads_a = (
    "wave cpm: \"receive\": \"laurent\" reads a binary modulation of one index, not {mod_name}"
)

# ---- profile/steps/_describe.py

no_have = "no {what} {name!r}{config_suggest_name} (have {join_sorted_have})"

# ---- profile/steps/_search.py

sequence_is_not_a_pattern = "{where}: sequence {name!r} is not a pattern"
indices_is = "{where}: indices is {{parameter: [values]}}"
searches_samples_not = "{where}: searches samples, not {rep}"
follows_samples_not = "{where}: follows samples, not {rep}"
pilot_is_not = (
    "{where}: pilot is {{\"sequence\", \"args\", \"sps\", \"overlay\", \"turn\", \"mode\", \"level_db\"}}, not "
    "{spec!r}"
)

# ---- profile/steps/_signal.py

signal_shift_freq_hz_or_cycles = "signal shift: `freq` [Hz] or `cycles` (turns a sample), one of the two"
signal_resample_without_a_filter_taps = (
    "signal resample: without a filter (taps 0) samples are only left out: `up` is 1"
)
signal_resample_first_is_for_keeping = "signal resample: `first` is for keeping samples without a filter (taps 0)"

# ---- profile/steps/_spatial.py

needs_ports_or_the_map_s = "{where}: needs \"ports\" (or the map's argument \"ports\")"

# ---- profile/steps/_sync.py

equalize_ls = "equalize ls: {e}"
equalize_lms_sequence_has_no_symbols = "equalize lms: sequence {t!r} has no symbols to train on"
equalize_lms_the_training_layout_s = "equalize lms: the training layout's frame does not start with known symbols"
sync_burst_cuts_samples_not = "sync burst: cuts samples, not {rep}"
sync_burst_hop_is_a_list = "sync burst: hop is a list of carrier offsets [Hz]"
sync_burst = "sync burst: {e}"
sync_preamble_a_map_s_symbols = "sync preamble: a `map`'s symbols or a word, one of the two"
sync_preamble_needs_a_word_a = "sync preamble: needs a `word`, a `map`, or a `repeat`"
sync_preamble_attach_sends_its_waveform = (
    "sync preamble: attach sends its waveform, made from a `word` (a repeat alone has none)"
)
what_to_write_is_not_known = (
    "{where}: what to write is not known from this step's `markers` or `check`; give it, [{{\"word\": \"0x...\", "
    "\"at\": bit}}]"
)
sync_find_period_the_word_is = (
    "sync find_period: the word {pattern_word!r} is {len_w_bits} bits, not whole units of {u}"
)
sync_beacon_the_definition_has_no = "sync beacon: the definition {beacon_name} has no \"confirm\" to read the steps by"
sync_beacon_takes_samples_not = "sync beacon: takes samples, not {rep}"
sync_startstop = "sync startstop: {e}"
sync_timing_runs = "sync timing runs: {e}"
agc_mu_is_the_loop_s = (
    "agc: `mu` is the loop's rate; the AGC is block estimation: give `window` (seconds), or name the loop "
    "(\"method\": \"loop\")"
)
parts_are_headers_and_sequences_of = "{where}: `parts` are headers and sequences of symbols, not words of bits"
is_neither_a_word_nor_complex = "{where}: {given!r} is neither a word nor complex symbols"
one_preamble_word_or_named_alternatives = (
    "{where}: one preamble (`word`) or named alternatives (`words`, `zc`), not both"
)
unaligned_is_the_bits_a_symbol = "{where}: `unaligned` is the bits a symbol, 2 or more, not {b!r}"
unaligned_is_for_words_of_bits = (
    "{where}: `unaligned` is for words of bits that hold a whole symbol wherever they start"
)
sync_find_word_cpm_modulates_words = (
    "sync find_word: `cpm` modulates words of bits longer than the {trim} symbols trimmed off each end"
)
sync_find_word_cpm_modulates_a = "sync find_word: `cpm` modulates a word (`word`, `words`)"
sync_find_word_a_layout_gives = (
    "sync find_word: a `layout` gives the preamble itself, not with a header, word or sequence"
)
sync_find_word_a_layout_s = (
    "sync find_word: a layout's \"template\" is \"preamble\" or \"frame\" (which takes a \"scramble\")"
)
sync_find_word_the_layout_s = "sync find_word: the layout's frame does not start with known symbols"
sync_find_word_a_header_or = "sync find_word: a `header`, or a word (`word`, `words`, `zc`), one of the two"
sync_inversion_a_header_or_the = "sync inversion: a `header` or the `word` of complex symbols, one of the two"
sync_inversion_is_a_word_of = "sync inversion: {m_word!r} is a word of bits; it needs complex symbols"
sync_find_word_has_no_preamble = "sync find_word: {m_get_header} has no preamble word"
sync_find_word_for_a_word = (
    "sync find_word: {join_bad} {is_if_len} for a word among {symbols_if_bits}, and the step is given "
    "{bits_if_bits}"
)

# ---- profile/steps/_transform.py

wave_shape_no_pulse_in_config = "wave shape: no pulse {name!r} in config/pulse"
wave_fm_squelch_is_true_or = (
    "wave fm: \"squelch\" is true or {{cutoff, threshold_db, hysteresis_db, span}}, not {given!r}"
)
wave_fm_squelch_takes_cutoff_threshold = (
    "wave fm: \"squelch\" takes cutoff, threshold_db, hysteresis_db and span, not {bad}"
)
wave_shape_a_pulse_config_pulse = (
    "wave shape: a \"pulse\" (config/pulse) or a \"filter\" (a filter definition's taps at the samples a symbol: a "
    "standard's baseband filter), one of the two"
)
code_insert_has_no_symbols_a = "code insert: {spec_sequence!r} has no symbols (a bit word is inserted among bits)"
code_scramble_seed_component_is_an = "code scramble {ref}: `seed_component` is an additive scrambler's"
code_scramble_recover_is_an_additive = "code scramble {ref}: `recover` is an additive scrambler's"
code_scramble_clear_is_an_additive = (
    "code scramble {ref}: `clear` is an additive scrambler's, without `frame` or `period`"
)
code_scramble_this_scrambler_takes_no = "code scramble {ref}: this scrambler takes no {bad}"
code_take_drop_is_for_symbols = "code take: `drop` is for symbols; among bits give `first` and `count`"
code_insert_needs_a_word_lead = (
    "code insert {spec_get_id!r}: needs a `word`, `lead` or `tail`, or the `length` of the word the soft bits are "
    "part of"
)
link_header_length_is_a_framed = "link header {name}: `length` is a framed header's frame length"

# ---- profile/steps/_try.py

needs_steps_the_chain_each_hypothesis = "{where}: needs \"steps\", the chain each hypothesis is read by"
needs_frame_the_items_of_a = "{where}: needs \"frame\", the items of a frame"
its_steps_have_no_receive_side = "{where}: its steps have no receive side"
tx_is_the_number_of_a = "{where}: \"tx\" is the number of a hypothesis, 0 to {len_hyps}, not {at}"
profile_it_transmits_data_by_branch = (
    "profile {name}: it transmits data by branch or plan: a payload of your own has no one place to go"
)
the_end_left_items = "{name}: the end left {last} items no frame of {still} more took"
a_burst_passed_over = "{name}: a burst passed over: {error}"
takes_and_needs_not = "{where}: takes {keys} and needs {need}, not {obj!r}"
takes_not = "{where}: takes {keys}, not {obj!r}"
not_a_tuning_setting_those_are = "{cat} {kind}: {k!r} is not a tuning setting of it{suggestion} (those are {have})"
not_a_tuning_setting_it_has_none = "{cat} {kind}: {k!r} is not a tuning setting of it{suggestion} (it has none)"
idle_frames_no_filler = (
    "{name}: {frames} idle frames and none came out whole: branches {lacking} want items and \"idle\" gives them "
    "no filler"
)
idle_frames_are_the_branches_placed = (
    "{name}: {frames} idle frames and none came out whole: are the branches {branches} in the frames the plan or "
    "counters place?"
)
step_kind_was_renamed = (
    "{cat} {kind} was renamed: it is `{new}` now (the CHANGELOG's Breaking section has every renamed step)"
)
step_key_was_renamed = (
    "profile {name}: step {sid!r} ({cat} {kind}): {k!r} was renamed: it is {now:choices} now. Next: rename it in "
    "{where}"
)
