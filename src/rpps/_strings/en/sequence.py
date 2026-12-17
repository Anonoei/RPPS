"""Strings of the sequence package (rpps._strings)"""

# ---- sequence/__init__.py

sequence_no_type_have_recurrence_word = (
    "sequence {name}: no type {t!r} (have recurrence, word, zc, pattern, repeated, {join_codes_sets})"
)

# ---- sequence/code.py

chips_must_be_rows_of = "chips must be rows of +1/-1"
chip_string_only_0_and = "chip string {s!r}: only 0 and 1"
a_chips_code_needs_chips_or = "{name}: a chips code needs 'chips' or 'bits'"
sequences_of_different_lengths = "{name}: sequences of different lengths"
is_not_in_the_table_have = "{name}: {v_key!r} is not in the table, have {sorted_table_key}"
stage_out_of_range_for_a = "{name}: stage out of range for a {c_l}-stage register"
ovsf_the_spreading_factor_is_a = "ovsf: the spreading factor is a power of two, not {sf}"
ovsf_code_numbers_0_at_spreading = "ovsf: code numbers 0..{sf} at spreading factor {sf_2}, not {k}"
legendre_is_not_an_odd_prime = "legendre: {prime} is not an odd prime"
weil_insertion_index_is_not_in = "weil: insertion index {p} is not in 1..{len_code}"

# ---- sequence/compose.py

sequence_a_compose_sequence_needs = "sequence {name}: a compose sequence needs {k!r}"
sequence_the_expression_gives_bits_each = "sequence {name}: the expression gives {n} bits, each 0 or 1"
sequence_the_expression_gives_not_symbols = "sequence {name}: the expression gives {symbols_shape}, not {n} symbols"

# ---- sequence/pattern.py

a_pattern_needs_a_segment = "{name}: a pattern needs a segment"
a_segment_is_at_0_or = "{name}: a segment is at 0 or later, has samples with energy and a weight above 0"
data_spans_lie_in_the_frame = "{name}: data spans lie in the frame's {length} samples"
a_period_is_a_sample_or = "{name}: a period is a sample or more"
present_is_a_share_above = "{name}: present is a share, above 0 and at most 1"
guard_takes_time_freq_and_ratio = "{name}: guard takes time, freq and ratio"
a_frame_carries_samples_of_data = "{name}: a frame carries {data_length} samples of data, not {len_data}"
sequence_a_pattern_needs = "sequence {name}: a pattern needs {e_args!r}"
sequence = "sequence {name}: {e}"
a_segment_is_one_of_tones = "a segment is one of tones, chirp, sequence or waveform, not {kinds}"
chirp_is_1_up_or = "chirp is 1 (up) or -1 (down)"
sequence_is_a_recurrence_chips_says = (
    "sequence {spec_sequence!r} is a recurrence: \"chips\" says how many of its bits are the code"
)
sequence_has_no_samples_a_code = (
    "sequence {spec_sequence!r} has no samples (a code, a set, a word, a recurrence or symbols)"
)
a_time_multiplexed_subcarrier_is_cycles = (
    "a time-multiplexed subcarrier is cycles, alt, period and at, not {sorted_sub}"
)
a_subcarrier_of_cycles_a_chip = (
    "a subcarrier of {cycles_max:g} cycles a chip takes {cycles_max_2:g} samples a chip or more, not sps {sps}"
)
unit_is_a_sample_or_more = "unit is a sample or more"
a_segment_takes_no = "a segment takes no {sorted_unknown}"

# ---- sequence/recurrence.py

seed_bits_for_a_bit_sequence = "{len_b} seed bits for a {l}-bit sequence"
seed_is_wider_than_bits = "seed {v:#x} is wider than {l} bits"
read_positions_in_0_not = "read: positions in 0..{l}, not {read}"
register_galois_or_recurrence = "register {obj_register!r}: 'galois' or 'recurrence'"
recurrence_taps_must_lie_in = "recurrence taps {taps} must lie in 0..{l}"
a_group_is_0_or_more = "{name}: a group is 0 or more outputs"
a_component_s_advance_is = "{name}: a component's \"advance\" is 0 or more"
a_sequence_needs_at_least_one = "{name}: a sequence needs at least one component"
a_seed_is_not_negative = "{name}: a seed is not negative"
outputs_set_one_component_s_register = "{name}: outputs set one component's register, not {len_components} XOR'd"
bits_for_a_register_of = "{name}: {len_bits} bits for a register of {c_l}"

# ---- sequence/repeated.py

the_symbol_of_samples_from_does = "{name}: the symbol of {n} samples from {main} does not fit {length}"
copy_runs_past_the_preamble_or = "{name}: copy {c} runs past the preamble or the symbol"
copies_and_carriers_each_used_once = "{name}: copies, and carriers each used once"
field_words_of_one_length = "{name}: field {f_name}: words of one length"
field_at_runs_past_the_carriers = "{name}: field {f_name} at {a} runs past the {l} carriers"
the_fields_fill_every_carrier_once = "{name}: the fields fill every carrier once"
sequence_a_repeated_preamble_needs = "sequence {name}: a repeated preamble needs {missing}"
no_field = "{name}: no field {unknown}"
is_0_not = "{name}: {name_2} is 0..{len_words}, not {v}"

# ---- sequence/waveforms.py

a_waveform_set_is_count_length = "a waveform set is (count, length), both 1 or more"
waveforms_must_be_finite = "waveforms must be finite"
a_waveform_of_no_energy_cannot = "a waveform of no energy cannot be told from silence"
is_not_a_whole_number_of = "{x_shape} is not a whole number of periods of {n}"
this_set_has_no_fft_backend = "{name}: this set has no FFT backend (tones and cyclic sets do)"
map_is_natural_gray_or_a = "map is natural, gray or a list of values, not {map!r}"
a_gray_map_needs_a_power = "a Gray map needs a power of two waveforms, not {count}"
a_map_of_waveforms_holds_each = "a map of {count} waveforms holds each of 0..{count_2} once"
tones_count_and_length_1_or = "tones: count and length 1 or more, spacing above 0"
tones_tones_cycles_apart_do_not = (
    "tones: {count} tones {spacing} cycles apart do not fit {length} samples (they alias)"
)
cyclic_a_1_d_base_and = "cyclic: a 1-D base and a step of 1 or more"
cyclic_shifts_of_in_samples_repeat = "cyclic: {count} shifts of {step} in {n} samples repeat"
walsh_the_length_is_a_power = "walsh: the length is a power of two, not {n}"
walsh_1_rows_not = "walsh: 1..{n} rows, not {count}"
phased_chips_is_length_variables_with = (
    "phased: chips is (length, variables), with a list of phase values for each variable"
)
phased_offsets_one_a_chip = "phased: {len_a} offsets, one a chip"
waveforms_of_different_lengths = "waveforms of different lengths"
shifted_is_chirp_a_list_of = "shifted is chirp, a list of samples or {{\"sequence\": name}}, not {base!r}"
length_but_the_base_has_samples = "length {obj_length} but the base has {len_base} samples"
sequence_a_set_needs = "sequence {name}: a {obj_type} set needs {e_args!r}"

# ---- sequence/word.py

a_word_given_as_a_number = "a word given as a number needs its width, `bits`"
word_is_wider_than_bits = "word {v:#x} is wider than {n} bits"
word_needs_word_and_bits_when = "word {name}: needs 'word' (and 'bits' when it is a number)"

# ---- sequence/zc.py

zadoff_chu_root_of_length_the = "Zadoff-Chu root {u} of length {n}: the root must be in 1..N-1 and coprime to N"
sequence_a_zc_sequence_needs = "sequence {name}: a zc sequence needs {k!r}"
