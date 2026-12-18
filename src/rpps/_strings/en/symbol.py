"""Strings of the symbol package (rpps._strings)"""

# ---- symbol/cells.py

symbol_interleave_arguments_are_a_definition = (
    "symbol Interleave: arguments are a definition's, given by its reference"
)
symbol_interleave_an_interleaver_definition_not = "symbol Interleave: an interleaver definition, not {code}"
take_units_to_of_of_cells = "Take: units {first} to {first_count} of {every}, of {unit} cells"
frameorder_map_has_no_parameter_to = (
    "FrameOrder: map {map_name} has no parameter {absent} to say (has {sorted_map_params})"
)
frameorder_map_has_no_frames = "FrameOrder: map {map_name} has no frames"
qdelay_a_block_of_symbols = "QDelay: a block of {length} symbols"

# ---- symbol/constellation.py

a_constellation_needs_a_power_of = "A constellation needs a power of two points (2, 4, 8...), got {len_pts}"
control_params_are_the_definition_s = "control: params are the definition's, so they come with a name"
a_map_of_points_holds_each = "A map of {order} points holds each of 0..{order_2} once, got {asarray_m_arr}"
maps_match_have = "{len_hits} maps match {mapping!r}, have {m_comment_for}"
a_constellation_has_points_or_rings = "{name}: a constellation has 'points' or 'rings' (one of them)"

# ---- symbol/despread.py

samples_is_not_a_whole_number = (
    "{len_x} samples is not a whole number of {code_length} chip periods at {sps} samples/chip"
)
index_the_code_has_sequences = "index {index}: the code has {code_count} sequences"
despread_needs_samples_per_chip = "Despread needs samples per chip >= 1, got {sps}: pass sps="

# ---- symbol/differential.py

differential_lag_is_a_number_of = "Differential: lag is a number of symbols, 1 or more, not {lag!r}"

# ---- symbol/frame.py

header_code_rows_for_field_bits = "header {name}: {g_shape} code rows for {k} field bits"
header_turn_needs_a_one_bit = "header {name}: turn needs a one-bit field of {names}, not {turn_get_field!r}"
header_needs = "header {name}: needs '{k}'"
phasescramble_a_sequence_or_phases_one = "PhaseScramble({name}): a sequence, or phases, one of the two"
phasescramble_a_layout_s_known_symbols = (
    "PhaseScramble({name}): a layout's known symbols take `known_step`; give both or neither"
)
phasescramble_turns_by_a_sequence_not = "PhaseScramble({name}): turns by a sequence, not by phases"
phasescramble_made_without_a_layout = "PhaseScramble({name}): made without a layout"
symbol_marker_the_frame_length_after = (
    "symbol Marker: the frame length after the marker is positive (or None: frames by control)"
)
symbol_marker_its_symbols_a_word = "symbol Marker: its symbols, a word, or a Zadoff-Chu length and root"
symbol_puncture_some_not_all_of = "symbol Puncture: some, not all, of every {every} positions"

# ---- symbol/keying.py

noise_is_none_estimate_or_a = "noise is None, \"estimate\" or a variance above 0, not {noise!r}"
a_set_of_waveforms_is_not = "A set of {s_count} waveforms is not a power of two"
is_one_waveform_it_carries_bits = (
    "{s_name} is one waveform: it carries bits on its phase only (`phase`), else use Spread"
)
pair_needs_real_waveforms_of_an = "pair needs real waveforms of an even number of chips"
pair_puts_the_chips_on_two = "pair puts the chips on two rails: there is no phase to carry bits"
a_noise_estimate_needs_waveforms_of = "a noise estimate needs waveforms of 2 or more samples"

# ---- symbol/layers.py

layers_and_group_are_positive_the = (
    "{name}: layers and group are positive; the pattern names each layer 0..{layers}-1 equally often"
)
layers_needs_layers = "layers {name}: needs 'layers'"
encodes_one_stream_of_symbols_not = "{value} encodes one stream of symbols, not {x_shape}"
decodes_a_block_n_not = "{value} decodes a block (n, {m_layers}), not {x_shape}"

# ---- symbol/layout.py

layout_run_one_value_needs_its = "layout run: one value needs its length, n"
layout_run_values_for_a_run = "layout run: {v_shape} values for a run of {n}"
layout_run_it_holds_at_least = "layout run: it holds at least one symbol, at a position >= 0"
layout_run_count_repeats_a_run = "layout run: `count` repeats a run `every` symbols: give `every`"
layout_run_repeats_apart_leave_no = "layout run: repeats {every} apart leave no data between runs of {len_v}"
layout_runs_or_frames_a_list = "layout: `runs`, or `frames` (a list of run lists), one of the two"
layout_frames_holds_at_least_one = "layout: `frames` holds at least one frame"
layout_scramble_is_a_list_of = "layout: `scramble` is a list of phasors"
layout_say_how_many_data_symbols = "layout {name}: say how many data symbols a frame has (data)"
layout_runs_overlap_at_symbol = "layout {name}: runs overlap at symbol {at}"
layout_a_run_ends_at_symbol = "layout {name}: a run ends at symbol {end} of a frame of {total} ({data} of them data)"
runs_is_a_list = "{where}: `runs` is a list"
needs_runs_or_frames_one_of = "{where}: needs `runs` or `frames`, one of the two"
scramble_is = "{where}: `scramble` is {{\"phases\": [...], \"order\": M}}"
a_value_is_a_number_or = "{where}: a value is a number or [real, imaginary], not {v!r}"
a_run_is = "{where}: a run is {{\"at\": position, ...}}"
one_of_or_the_layout_s = "{where}: one of {sources} (or the layout's `value`), not {src}"
one_value_needs_the_run_s = "{where}: one value needs the run's length, `n`"
phases_need_their_order_m_of = "{where}: `phases` need their `order` (M of M-PSK)"
values_for_a_run_of = "{where}: {len_v} values for a run of {n}"
is_complex_symbols_which_take_no = "{where}: {spec_sequence!r} is complex symbols, which take no constellation"
has_no_length_give_the_run = "{where}: {spec_sequence!r} has no length: give the run's, `n`"
sequence_gives_neither_symbols_nor_bits = "{where}: sequence {spec_sequence!r} gives neither symbols nor bits"

# ---- symbol/multilevel.py

multilevel_level_unknown_keys = "multilevel level {n}: unknown keys {unknown}"
multilevel_level_bits_the_label_bits = (
    "multilevel level {n}: \"bits\", the label bits it fills (0..{bps}, 0 sent first)"
)
multilevel_level_needs_a_code_a = "multilevel level {n}: needs a \"code\" (a block code)"
multilevel_level_a_block_code_not = (
    "multilevel level {n}: a block code, not {code} (a terminated convolutional code is one: type \"uep\")"
)
multilevel_level_a_frame_holds_bits = "multilevel level {n}: a frame holds {coded} bits, not whole codewords of {n_2}"
multilevel_level_its_interleaver_is_a = (
    "multilevel level {n}: its interleaver is a block one whose block divides {coded}"
)
multilevel_a_constellation_not = "multilevel: a constellation, not {constellation}"
multilevel_a_frame_of_symbols = "multilevel: a frame of {cells} symbols"
multilevel_the_levels_fill_each_of = "multilevel: the levels fill each of the {bps} label bits once, not {filled}"
multilevel_order_lists_each_level_once = "multilevel: order lists each level once"
multilevel_unknown_keys = "multilevel {name}: unknown keys {unknown}"
multilevel_needs = "multilevel {name}: needs {k!r}"

# ---- symbol/ofdm.py

no_symbol_of_the_map_carries = "{value}: no symbol of the map carries data"
differential_cells_take_no_channel_estimates = "{value}: differential cells take no channel estimates"
weights_and_channel_estimates_together = "{value}: weights and channel estimates together"

# ---- symbol/precode.py

dftspread_size_is_the_data_symbols = "DFTSpread: size is the data symbols a block, 1 or more"
takes_no_channel_estimates_equalize_or = "{value}: takes no channel estimates: equalize or combine first"
one_weight_a_symbol = "{value}: one weight a symbol"

# ---- symbol/resource.py

a_number_a_list_or_not = "{where}: a number, a list or {{\"from\": a, \"to\": b, \"step\": s}}, not {spec!r}"
an_fft_size_and_a_prefix = "{name}: an FFT size and a prefix of 0 or more"
the_carriers_don_t_fit_an = "{name}: the carriers don't fit an FFT of {n_fft}"
a_cover_for_a_symbol_whose = "{name}: a cover for a symbol whose prefix is not its own (covers go with cps)"
frame_frames_and_period_are_at = "{name}: frame, frames and period are at least 1"
more_prefixes_than_the_frame_has = "{name}: more prefixes than the frame has symbols"
gap_is_a_number_of_samples = "{name}: gap is a number of samples or {{\"preamble\": name, \"values\": {{...}}}}"
a_gap_of_0_or_more = "{name}: a gap of 0 or more samples, before each frame (\"frame\")"
a_turn_and_differential_cells_together = "{name}: a turn and differential cells together"
cells_raw_says_which_carriers = "{name} cells {j}: \"raw\" says which `carriers`"
no_frames_a_burst_s_layout = "{name}: no frames (a burst's layout)"
covers_or_null = "{name} covers {j}: {{\"block\": samples, \"signs\": [..]}} or null"
covers_signs_of_samples_are_not = (
    "{name} covers {j}: {len_signs} signs of {block} samples are not the symbol's {n_fft_cp_of_j}"
)
cells_hold_no_known_value = "{where}: {g_role} cells hold no known value"
cells_need_a_value_one_of = "{where}: {g_role} cells need a value: one of {value_keys}"
rank_is_the_order_of_data = "{where}: rank is the order of data cells, not of {g_role} cells"
frame_rank_is_the_order_of = "{where}: frame_rank is the order of data cells, not of {g_role} cells"
copy_cells_are_reserved_ones_that = "{where}: \"copy\" cells are reserved ones that hold no value of their own"
copy_names_carriers_that_aren_t = "{where}: copy {g_copy} names carriers that aren't active"
symbol_a_pilot_cell_with_the = "{name} symbol {l}: a pilot cell with the value 0"
carriers_are_not_active = "{where}: carriers {k_found_tolist} are not active"
units_is_not = "{where}: units is {{\"by\": expression, \"except\": [maps], \"keep\": expression}}, not {spec!r}"
units_except_which_has_another_frame = "{where}: units except {other_name!r}, which has another frame structure"
combine_conditions_over_carriers_with_and = "{where}: {expr!r}: combine conditions over carriers with & and | ({e})"
gives_values_not_one_for_each = "{where}: {expr!r} gives {x_shape} values, not one for each carrier"
one_of_not = "{where}: one of {value_keys}, not {src}"
resource_phases_need_their_order_m_of = "{where}: phases need their `order` (M of M-PSK)"
for_carriers = "{where}: {len_x} {src} for {n} carriers"
word_is_header_name_fields_not = "{where}: word is {{\"header\": name, \"fields\": {{...}}}}, not {spec!r}"
header_has_no_field = "{where}: header {spec_header!r} has no field {unknown}"
a_word_of_bits_needs_a = "{where}: a word of {len_bits} bits needs a frame of {len_bits_2} symbols or more"
a_sequence_needs_the_index_of = "{where}: a sequence needs the `index` of each cell's item"
index_goes_below = "{where}: index {g_index!r} goes below 0"
bits_a_cell_pick_one_of = "{where}: {n} bits a cell pick one of {n_2} values, `map` has {len_values}"
its_symbols_carry_data_cells_each = "{name}: its symbols carry {sorted_counts} data cells each, not one number"
ofdm_needs = "ofdm {name}: needs '{k}'"

# ---- symbol/serial.py

no_modulation_not_a_definition_and = (
    "No modulation {name!r}: not a definition ({ls}) and not a name like 16QAM, 8PSK, 16APSK, 4ASK"
)
needs_an_order_like = "{name!r} needs an order, like 16{kind}"
constellation_no_definition = "constellation/{ref}: no definition{hint}{config_hint_constellation}"

# ---- symbol/shapes.py

qam_needs_m_2_k_with = "QAM needs M = 2**k with k >= 2, got {m}"
apsk_needs_a_power_of_two = "APSK needs a power of two points, got {m}"

# ---- symbol/spacetime.py

the_matrix_is_rows_slots_of = "{name}: the matrix is rows (slots) of one entry per port"
the_symbols_are_s0_s1_without = "{name}: the symbols are s0, s1, ... without gaps, not {sorted_symbols}"
a_symbol_is_in_one_entry = "{name}: a symbol is in one entry of a slot at most (the design is not orthogonal)"
a_port_sends_nothing = "{name}: a port sends nothing"
can_t_read_the_entry_terms = "{name}: can't read the entry {text!r} (terms like \"-s1*\", \"0.5js0\", or \"0\")"
the_design_is_not_orthogonal = "{name}: the design is not orthogonal"
spacetime_needs_matrix = "spacetime {name}: needs 'matrix'"
the_channel_is_n_receive_ports = "{value}: the channel is (n, {y_shape} receive, {c_p} ports), not {h_shape}"

# ---- symbol/spatial.py

spatialdemap_combinations_more_than_use_rp = (
    "SpatialDemap: {m}^{l} combinations, more than {limit}: use rp.sync.SpatialEqualizer"
)
the_channel_is_n_receive_layers = "{value}: the channel is (n, {y_shape} receive, {l} layers), not {h_shape}"

# ---- symbol/spread.py

spread_takes_one_sequence_is_a = (
    "Spread takes one sequence; {code_name} is a set of {code_count}, which rp.symbol.Keying takes"
)

# ---- symbol/turn.py

turn_degrees_are_one_number_or = "Turn: degrees are one number or a list of them, not {degrees!r}"
